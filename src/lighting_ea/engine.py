from dataclasses import dataclass, field
import math
import time
import numpy as np

from .evaluator import LightingEvaluator
from .operators import (
    PopulationInitializer,
    compute_population_diversity,
    compute_zone_preferred_types,
    deb_tournament_selection,
    mutate,
    rank_selection,
    repair_feasibility,
    spatial_crossover_2d,
    tournament_selection,
    uniform_crossover_2d,
)
from .schemas import (
    Chromosome,
    EAParams,
    EvalResult,
    FixtureCatalog,
    HallConfig,
    PhotometryModel,
)


@dataclass
class OperatorStats:
    crossover_calls: int = 0
    crossover_applied: int = 0
    mutation_calls: int = 0
    repair_calls: int = 0
    repair_triggered: int = 0
    repair_fixtures_removed: int = 0
    offspring_evaluated: int = 0
    offspring_feasible: int = 0
    offspring_improved_vs_best_parent: int = 0
    offspring_improved_vs_mean_parent: int = 0
    offspring_worsened_vs_mean_parent: int = 0
    sum_delta_vs_mean_parent: float = 0.0
    restarts_triggered: int = 0

    @property
    def offspring_feasible_rate(self) -> float:
        return self.offspring_feasible / max(self.offspring_evaluated, 1)

    @property
    def improved_vs_best_parent_rate(self) -> float:
        return self.offspring_improved_vs_best_parent / max(self.offspring_evaluated, 1)

    @property
    def improved_vs_mean_parent_rate(self) -> float:
        return self.offspring_improved_vs_mean_parent / max(self.offspring_evaluated, 1)

    @property
    def worsened_vs_mean_parent_rate(self) -> float:
        return self.offspring_worsened_vs_mean_parent / max(self.offspring_evaluated, 1)

    @property
    def mean_delta_vs_mean_parent(self) -> float:
        return self.sum_delta_vs_mean_parent / max(self.offspring_evaluated, 1)


@dataclass(frozen=True)
class TimingBreakdown:
    total_sec: float
    init_sec: float
    evaluation_sec: float
    selection_sec: float
    crossover_sec: float
    mutation_sec: float
    repair_sec: float
    diagnostics_sec: float
    estimated_memory_kb: float


@dataclass
class RunHistory:
    best_fitness: list[float] = field(default_factory=list)
    mean_fitness: list[float] = field(default_factory=list)
    worst_fitness: list[float] = field(default_factory=list)
    best_feasible_objective: list[float] = field(default_factory=list)
    feasible_ratio: list[float] = field(default_factory=list)
    best_c_inv: list[float] = field(default_factory=list)
    best_c_energ: list[float] = field(default_factory=list)
    best_c_nier: list[float] = field(default_factory=list)
    unique_count: list[int] = field(default_factory=list)
    duplicate_count: list[int] = field(default_factory=list)
    diversity_hamming: list[float] = field(default_factory=list)
    mutation_prob: list[float] = field(default_factory=list)
    sigma: list[float] = field(default_factory=list)
    penalty_scale: list[float] = field(default_factory=list)
    restart_generations: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class RunResult:
    best_chromosome: Chromosome
    best_eval: EvalResult
    history: RunHistory
    generations_run: int
    stopped_early: bool
    initial_best_chromosome: Chromosome
    initial_best_eval: EvalResult
    operator_stats: OperatorStats
    timings: TimingBreakdown


class EvolutionaryEngine:
    def __init__(
        self,
        hall: HallConfig,
        catalog: FixtureCatalog,
        photometry: PhotometryModel,
        params: EAParams,
    ) -> None:
        self.hall = hall
        self.catalog = catalog
        self.photometry = photometry
        self.params = params
        self.rng = np.random.default_rng(params.seed)
        self.evaluator = LightingEvaluator(hall, catalog, photometry, params)
        self.initializer = PopulationInitializer(hall, catalog, photometry, params, self.rng)
        self._zone_preferred_types = compute_zone_preferred_types(photometry, catalog)

    def _estimate_memory_kb(self, population: list[Chromosome]) -> float:
        total_bytes = 0
        for a_t in self.photometry.a_by_type:
            total_bytes += a_t.data.nbytes + a_t.indices.nbytes + a_t.indptr.nbytes
        for a_csc in self.evaluator.a_csc_by_type:
            total_bytes += a_csc.data.nbytes + a_csc.indices.nbytes + a_csc.indptr.nbytes
        total_bytes += (
            self.photometry.coords_p.nbytes
            + self.photometry.coords_i.nbytes
            + self.photometry.e_min.nbytes * 7
        )
        for chrom in population:
            total_bytes += chrom.t_grid.nbytes + chrom.u_grid.nbytes
        # Optical field arrays stored per EvalResult in active population
        total_bytes += len(population) * 4 * self.photometry.num_i * 8
        return total_bytes / 1024.0

    def _select_parent(self, results: list[EvalResult]) -> int:
        method = self.params.selection_method
        if method == "tournament":
            return tournament_selection(results, self.params.tournament_k, self.rng)
        if method == "deb_tournament":
            return deb_tournament_selection(results, self.params.tournament_k, self.rng)
        if method == "rank":
            return rank_selection(results, self.rng)
        raise ValueError(f"Nieznana metoda selekcji: {method!r}")

    def _crossover(
        self, parent_a: Chromosome, parent_b: Chromosome
    ) -> tuple[Chromosome, Chromosome]:
        method = self.params.crossover_method
        if method == "spatial_2d":
            return spatial_crossover_2d(
                parent_a, parent_b, self.catalog, self.params.blx_alpha, self.rng
            )
        if method == "uniform":
            return uniform_crossover_2d(
                parent_a, parent_b, self.catalog, self.params.blx_alpha, self.rng
            )
        raise ValueError(f"Nieznana metoda krzyzowania: {method!r}")

    def _rank_population(self, results: list[EvalResult]) -> list[int]:
        if self.params.selection_method == "deb_tournament":
            return sorted(
                range(len(results)),
                key=lambda i: (
                    0 if results[i].constraints.is_feasible else 1,
                    results[i].objective
                    if results[i].constraints.is_feasible
                    else LightingEvaluator.total_violation(results[i].constraints),
                    results[i].fitness,
                ),
            )
        return [int(i) for i in np.argsort([r.fitness for r in results])]

    def _record_generation(
        self,
        history: RunHistory,
        population: list[Chromosome],
        results: list[EvalResult],
        generation: int,
        p_m: float,
        sigma: float,
    ) -> None:
        fitnesses = [r.fitness for r in results]
        best_idx = int(np.argmin(fitnesses))
        feasible_results = [r for r in results if r.constraints.is_feasible]

        history.best_fitness.append(float(fitnesses[best_idx]))
        history.mean_fitness.append(float(np.mean(fitnesses)))
        history.worst_fitness.append(float(np.max(fitnesses)))
        history.feasible_ratio.append(len(feasible_results) / len(results))

        if feasible_results:
            best_feas = min(feasible_results, key=lambda r: r.objective)
            history.best_feasible_objective.append(best_feas.objective)
            ref = best_feas
        else:
            history.best_feasible_objective.append(math.nan)
            ref = results[best_idx]

        history.best_c_inv.append(ref.c_inv)
        history.best_c_energ.append(ref.c_energ)
        history.best_c_nier.append(ref.c_nier)

        unique_cnt, dup_cnt, hamming = compute_population_diversity(
            population, self.catalog.num_types
        )
        history.unique_count.append(unique_cnt)
        history.duplicate_count.append(dup_cnt)
        history.diversity_hamming.append(hamming)
        history.mutation_prob.append(p_m)
        history.sigma.append(sigma)
        history.penalty_scale.append(self.evaluator.penalty_scale(generation))

    def _adaptive_sigma(self, generation: int) -> float:
        progress = min(max(generation, 0), self.params.max_generations) / max(
            self.params.max_generations, 1
        )
        return self.params.sigma_init + (self.params.sigma_min - self.params.sigma_init) * progress

    def _adaptive_mutation_prob(self, stagnation: int) -> float:
        base_p_m = (
            self.params.mutation_prob
            if self.params.mutation_prob is not None
            else 1.0 / max(self.photometry.num_p, 1)
        )
        if stagnation > self.params.stagnation_boost_epochs:
            return min(0.5, base_p_m * self.params.mutation_boost_factor)
        return base_p_m

    def run(self) -> RunResult:
        t_total_start = time.perf_counter()
        t_init = 0.0
        t_eval = 0.0
        t_sel = 0.0
        t_cross = 0.0
        t_mut = 0.0
        t_rep = 0.0
        t_diag = 0.0

        stats = OperatorStats()

        t0 = time.perf_counter()
        population = self.initializer.generate()
        t_init += time.perf_counter() - t0

        t0 = time.perf_counter()
        results = [self.evaluator.evaluate(ind, generation=0) for ind in population]
        t_eval += time.perf_counter() - t0

        history = RunHistory()
        t0 = time.perf_counter()
        self._record_generation(
            history,
            population,
            results,
            generation=0,
            p_m=self._adaptive_mutation_prob(0),
            sigma=self._adaptive_sigma(0),
        )
        t_diag += time.perf_counter() - t0

        best_idx = int(np.argmin([r.fitness for r in results]))
        best_overall_chrom = population[best_idx].copy()
        best_overall_eval = results[best_idx]

        feasible_pairs = [
            (ind, res) for ind, res in zip(population, results) if res.constraints.is_feasible
        ]
        if feasible_pairs:
            bf_chrom, bf_eval = min(feasible_pairs, key=lambda pair: pair[1].objective)
            best_feasible_chrom: Chromosome | None = bf_chrom.copy()
            best_feasible_eval: EvalResult | None = bf_eval
            initial_best_chrom = bf_chrom.copy()
            initial_best_eval = bf_eval
        else:
            best_feasible_chrom = None
            best_feasible_eval = None
            initial_best_chrom = best_overall_chrom.copy()
            initial_best_eval = best_overall_eval

        n_pop = self.params.population_size
        n_elites = max(1, int(self.params.elitism_ratio * n_pop))
        stagnation = 0
        generations_run = 0
        stopped_early = False

        for g in range(1, self.params.max_generations + 1):
            generations_run = g

            # Re-score existing population under the new penalty scale so selection and elitism stay consistent.
            t0 = time.perf_counter()
            results = [self.evaluator.rescore(res, g) for res in results]
            best_overall_eval = self.evaluator.rescore(best_overall_eval, g)
            t_eval += time.perf_counter() - t0

            order = self._rank_population(results)
            next_population = [population[idx].copy() for idx in order[:n_elites]]
            next_results = [results[idx] for idx in order[:n_elites]]
            # Preserve best feasible incumbent in elitism so feasible breakthroughs are never lost
            if best_feasible_chrom is not None and best_feasible_eval is not None:
                if not any(r.constraints.is_feasible for r in next_results):
                    next_population[-1] = best_feasible_chrom.copy()
                    next_results[-1] = best_feasible_eval

            sigma = self._adaptive_sigma(g)
            p_m = self._adaptive_mutation_prob(stagnation)

            offspring: list[Chromosome] = []
            parent_ref_fits: list[tuple[float, float]] = []

            while len(next_population) + len(offspring) < n_pop:
                t0 = time.perf_counter()
                idx_a = self._select_parent(results)
                idx_b = self._select_parent(results)
                t_sel += time.perf_counter() - t0

                fit_a = results[idx_a].fitness
                fit_b = results[idx_b].fitness
                best_parent_fit = min(fit_a, fit_b)
                mean_parent_fit = 0.5 * (fit_a + fit_b)

                stats.crossover_calls += 1
                t0 = time.perf_counter()
                if self.rng.random() < self.params.crossover_prob:
                    stats.crossover_applied += 1
                    child_1, child_2 = self._crossover(population[idx_a], population[idx_b])
                else:
                    child_1 = population[idx_a].copy()
                    child_2 = population[idx_b].copy()
                t_cross += time.perf_counter() - t0

                for child in (child_1, child_2):
                    if len(next_population) + len(offspring) >= n_pop:
                        break
                    t0 = time.perf_counter()
                    child = mutate(
                        child,
                        self.catalog,
                        self.photometry,
                        p_m,
                        sigma,
                        self.rng,
                        zone_preferred_types=self._zone_preferred_types,
                    )
                    t_mut += time.perf_counter() - t0
                    stats.mutation_calls += 1

                    if self.params.use_repair:
                        before_cnt = child.active_count
                        t0 = time.perf_counter()
                        child = repair_feasibility(child, self.evaluator, self.rng)
                        t_rep += time.perf_counter() - t0
                        after_cnt = child.active_count
                        stats.repair_calls += 1
                        if after_cnt < before_cnt:
                            stats.repair_triggered += 1
                            stats.repair_fixtures_removed += before_cnt - after_cnt

                    offspring.append(child)
                    parent_ref_fits.append((best_parent_fit, mean_parent_fit))

            t0 = time.perf_counter()
            offspring_results = [self.evaluator.evaluate(ind, generation=g) for ind in offspring]
            t_eval += time.perf_counter() - t0

            for res, (best_p_fit, mean_p_fit) in zip(offspring_results, parent_ref_fits):
                stats.offspring_evaluated += 1
                if res.constraints.is_feasible:
                    stats.offspring_feasible += 1
                delta = res.fitness - mean_p_fit
                stats.sum_delta_vs_mean_parent += delta
                if res.fitness < best_p_fit - 1e-9:
                    stats.offspring_improved_vs_best_parent += 1
                if res.fitness < mean_p_fit - 1e-9:
                    stats.offspring_improved_vs_mean_parent += 1
                elif res.fitness > mean_p_fit + 1e-9:
                    stats.offspring_worsened_vs_mean_parent += 1

            population = next_population + offspring
            results = next_results + offspring_results

            curr_best_idx = int(np.argmin([r.fitness for r in results]))
            curr_best_eval = results[curr_best_idx]
            curr_feasible_pairs = [
                (ind, res) for ind, res in zip(population, results) if res.constraints.is_feasible
            ]

            improved = False
            if curr_feasible_pairs:
                cand_chrom, cand_eval = min(curr_feasible_pairs, key=lambda pair: pair[1].objective)
                if (
                    best_feasible_eval is None
                    or cand_eval.objective < best_feasible_eval.objective - self.params.improvement_tol
                ):
                    best_feasible_chrom = cand_chrom.copy()
                    best_feasible_eval = cand_eval
                    improved = True
                elif cand_eval.objective < best_feasible_eval.objective:
                    best_feasible_chrom = cand_chrom.copy()
                    best_feasible_eval = cand_eval

            if curr_best_eval.fitness < best_overall_eval.fitness - self.params.improvement_tol:
                best_overall_chrom = population[curr_best_idx].copy()
                best_overall_eval = curr_best_eval
                if best_feasible_eval is None:
                    improved = True
            elif curr_best_eval.fitness < best_overall_eval.fitness:
                best_overall_chrom = population[curr_best_idx].copy()
                best_overall_eval = curr_best_eval

            stagnation = 0 if improved else stagnation + 1

            # Optional partial population restart upon prolonged stagnation
            if (
                self.params.restart_stagnation is not None
                and self.params.restart_stagnation > 0
                and stagnation > 0
                and stagnation % self.params.restart_stagnation == 0
                and stagnation < self.params.stagnation_limit
            ):
                order_restart = self._rank_population(results)
                n_replace = max(1, min(n_pop - n_elites, int(round(n_pop * self.params.restart_fraction))))
                keep_indices = order_restart[: n_pop - n_replace]
                kept_pop = [population[idx] for idx in keep_indices]
                kept_res = [results[idx] for idx in keep_indices]

                t0 = time.perf_counter()
                n_heur_new = int(round(n_replace * self.params.heuristic_ratio))
                n_rand_new = n_replace - n_heur_new
                fresh_pop = [self.initializer.create_random_individual() for _ in range(n_rand_new)]
                fresh_pop.extend(
                    self.initializer.create_heuristic_individual() for _ in range(n_heur_new)
                )
                t_init += time.perf_counter() - t0

                t0 = time.perf_counter()
                fresh_res = [self.evaluator.evaluate(ind, generation=g) for ind in fresh_pop]
                t_eval += time.perf_counter() - t0

                population = kept_pop + fresh_pop
                results = kept_res + fresh_res
                stats.restarts_triggered += 1
                history.restart_generations.append(g)

            t0 = time.perf_counter()
            self._record_generation(
                history,
                population,
                results,
                generation=g,
                p_m=p_m,
                sigma=sigma,
            )
            t_diag += time.perf_counter() - t0

            if stagnation >= self.params.stagnation_limit:
                stopped_early = True
                break

        if best_feasible_chrom is not None and best_feasible_eval is not None:
            final_chrom = best_feasible_chrom
            final_eval = best_feasible_eval
        else:
            final_chrom = best_overall_chrom
            final_eval = best_overall_eval

        total_sec = time.perf_counter() - t_total_start
        timings = TimingBreakdown(
            total_sec=total_sec,
            init_sec=t_init,
            evaluation_sec=t_eval,
            selection_sec=t_sel,
            crossover_sec=t_cross,
            mutation_sec=t_mut,
            repair_sec=t_rep,
            diagnostics_sec=t_diag,
            estimated_memory_kb=self._estimate_memory_kb(population),
        )

        return RunResult(
            best_chromosome=final_chrom,
            best_eval=final_eval,
            history=history,
            generations_run=generations_run,
            stopped_early=stopped_early,
            initial_best_chromosome=initial_best_chrom,
            initial_best_eval=initial_best_eval,
            operator_stats=stats,
            timings=timings,
        )
