from dataclasses import dataclass, field
import math
import threading
import time
from typing import Callable
import numpy as np

from .evaluator import LightingEvaluator
from .operators import (
    PopulationInitializer,
    compute_zone_preferred_types,
    crossover,
    mutate,
    repair_feasibility_with_stats,
    select_parent,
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
class RunHistory:
    best_fitness: list[float] = field(default_factory=list)
    mean_fitness: list[float] = field(default_factory=list)
    worst_fitness: list[float] = field(default_factory=list)
    best_feasible_objective: list[float] = field(default_factory=list)
    feasible_ratio: list[float] = field(default_factory=list)
    best_c_inv: list[float] = field(default_factory=list)
    best_c_energ: list[float] = field(default_factory=list)
    best_c_nier: list[float] = field(default_factory=list)
    diversity: list[float] = field(default_factory=list)
    unique_ratio: list[float] = field(default_factory=list)
    sigma_history: list[float] = field(default_factory=list)
    p_m_history: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class OperatorStats:
    evaluations_count: int
    selection_calls: int
    selection_time_s: float
    crossover_calls: int
    crossover_time_s: float
    offspring_total: int
    offspring_better_than_parents_avg: int
    offspring_better_than_best_parent: int
    offspring_worse_than_parents_avg: int
    offspring_feasible_count: int
    mutation_calls: int
    mutation_time_s: float
    mutation_op_counts: tuple[int, int, int, int]
    repair_calls: int
    repair_triggered: int
    repair_fixtures_removed: int
    repair_time_s: float
    evaluation_time_s: float
    total_time_s: float
    peak_memory_kb: float
    first_feasible_gen: int | None
    improvement_epochs: int
    mutation_boost_epochs: int
    restart_epochs: tuple[int, ...]


@dataclass(frozen=True)
class RunResult:
    best_chromosome: Chromosome
    best_eval: EvalResult
    initial_best_chromosome: Chromosome
    initial_best_eval: EvalResult
    final_best_chromosome: Chromosome
    final_best_eval: EvalResult
    history: RunHistory
    stats: OperatorStats
    generations_run: int
    stopped_early: bool


def _compute_population_diversity(population: list[Chromosome]) -> tuple[float, float]:
    n = len(population)
    if n <= 1:
        return 0.0, 1.0

    t_mat = np.array([ind.t_grid.ravel() for ind in population], dtype=np.int32)
    n_p = t_mat.shape[1]
    denom = float(n * (n - 1))
    diff_sum = 0.0
    for j in range(n_p):
        _, counts = np.unique(t_mat[:, j], return_counts=True)
        same_pairs = float(np.sum(counts * (counts - 1)))
        diff_sum += 1.0 - same_pairs / denom
    diversity = diff_sum / max(n_p, 1)

    signatures = {
        (ind.t_grid.tobytes(), np.round(ind.u_grid, 2).tobytes())
        for ind in population
    }
    unique_ratio = len(signatures) / n
    return diversity, unique_ratio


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

    def _record_generation(
        self,
        history: RunHistory,
        population: list[Chromosome],
        results: list[EvalResult],
        sigma: float,
        p_m: float,
    ) -> None:
        fitnesses = [r.fitness for r in results]
        best_idx = int(np.argmin(fitnesses))
        feasible_results = [r for r in results if r.constraints.is_feasible]
        diversity, unique_ratio = _compute_population_diversity(population)

        history.best_fitness.append(float(fitnesses[best_idx]))
        history.mean_fitness.append(float(np.mean(fitnesses)))
        history.worst_fitness.append(float(np.max(fitnesses)))
        history.feasible_ratio.append(len(feasible_results) / len(results))
        history.diversity.append(diversity)
        history.unique_ratio.append(unique_ratio)
        history.sigma_history.append(sigma)
        history.p_m_history.append(p_m)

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

    def _adaptive_sigma(self, generation: int) -> float:
        if not self.params.use_adaptive_sigma:
            return self.params.sigma_init
        progress = min(max(generation, 0), self.params.max_generations) / max(self.params.max_generations, 1)
        return self.params.sigma_init + (self.params.sigma_min - self.params.sigma_init) * progress

    def _adaptive_mutation_prob(self, stagnation: int) -> tuple[float, bool]:
        base_p_m = (
            self.params.mutation_prob
            if self.params.mutation_prob is not None
            else 1.0 / max(self.photometry.num_p, 1)
        )
        if self.params.use_adaptive_mutation and stagnation > self.params.stagnation_boost_epochs:
            return min(0.5, base_p_m * self.params.mutation_boost_factor), True
        return base_p_m, False

    def run(
        self,
        progress_callback: Callable[[int, int, EvalResult, RunHistory], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> RunResult:
        t_total_start = time.perf_counter()

        eval_count = 0
        eval_time = 0.0
        sel_calls = 0
        sel_time = 0.0
        cross_calls = 0
        cross_time = 0.0
        offspring_total = 0
        offspring_better_avg = 0
        offspring_better_best = 0
        offspring_worse_avg = 0
        offspring_feasible = 0
        mut_calls = 0
        mut_time = 0.0
        mut_op_counts = [0, 0, 0, 0]
        rep_calls = 0
        rep_triggered = 0
        rep_removed = 0
        rep_time = 0.0
        improvement_epochs = 0
        mutation_boost_epochs = 0
        restart_epochs: list[int] = []

        population = self.initializer.generate()
        t0 = time.perf_counter()
        results = [self.evaluator.evaluate(ind, generation=0) for ind in population]
        eval_time += time.perf_counter() - t0
        eval_count += len(results)

        init_sigma = self._adaptive_sigma(0)
        init_p_m, _ = self._adaptive_mutation_prob(0)
        history = RunHistory()
        self._record_generation(history, population, results, init_sigma, init_p_m)

        best_idx = int(np.argmin([r.fitness for r in results]))
        initial_best_chrom = population[best_idx].copy()
        initial_best_eval = results[best_idx]
        best_overall_chrom = initial_best_chrom.copy()
        best_overall_eval = initial_best_eval

        feasible_pairs = [
            (ind, res) for ind, res in zip(population, results) if res.constraints.is_feasible
        ]
        if feasible_pairs:
            bf_chrom, bf_eval = min(feasible_pairs, key=lambda pair: pair[1].objective)
            best_feasible_chrom: Chromosome | None = bf_chrom.copy()
            best_feasible_eval: EvalResult | None = bf_eval
            first_feasible_gen: int | None = 0
        else:
            best_feasible_chrom = None
            best_feasible_eval = None
            first_feasible_gen = None

        n_pop = self.params.population_size
        n_elites = max(1, int(self.params.elitism_ratio * n_pop))
        stagnation = 0
        since_restart = 0
        generations_run = 0
        stopped_early = False

        if progress_callback is not None:
            progress_callback(0, self.params.max_generations, best_feasible_eval or best_overall_eval, history)

        for g in range(1, self.params.max_generations + 1):
            if stop_event is not None and stop_event.is_set():
                stopped_early = True
                break
            generations_run = g

            # Re-score existing population under the new penalty scale so selection and elitism stay consistent.
            results = [self.evaluator.rescore(res, g) for res in results]
            best_overall_eval = self.evaluator.rescore(best_overall_eval, g)

            order = np.argsort([r.fitness for r in results])
            next_population = [population[int(idx)].copy() for idx in order[:n_elites]]
            next_results = [results[int(idx)] for idx in order[:n_elites]]

            sigma = self._adaptive_sigma(g)
            p_m, boosted = self._adaptive_mutation_prob(stagnation)
            if boosted:
                mutation_boost_epochs += 1

            offspring: list[Chromosome] = []
            parent_fit_pairs: list[tuple[float, float]] = []

            while len(next_population) + len(offspring) < n_pop:
                ts = time.perf_counter()
                idx_a = select_parent(results, self.params.selection_method, self.params.tournament_k, self.rng)
                idx_b = select_parent(results, self.params.selection_method, self.params.tournament_k, self.rng)
                sel_time += time.perf_counter() - ts
                sel_calls += 2

                fit_a = results[idx_a].fitness
                fit_b = results[idx_b].fitness

                if self.rng.random() < self.params.crossover_prob:
                    tc = time.perf_counter()
                    child_1, child_2 = crossover(
                        population[idx_a],
                        population[idx_b],
                        self.catalog,
                        self.params.crossover_method,
                        self.params.blx_alpha,
                        self.rng,
                    )
                    cross_time += time.perf_counter() - tc
                    cross_calls += 1
                else:
                    child_1 = population[idx_a].copy()
                    child_2 = population[idx_b].copy()

                for child in (child_1, child_2):
                    if len(next_population) + len(offspring) >= n_pop:
                        break
                    tm = time.perf_counter()
                    child = mutate(
                        child,
                        self.catalog,
                        self.photometry,
                        p_m,
                        sigma,
                        self.rng,
                        zone_preferred_types=self._zone_preferred_types,
                        op_weights=self.params.mutation_weights,
                        op_counts=mut_op_counts,
                    )
                    mut_time += time.perf_counter() - tm
                    mut_calls += 1

                    if self.params.use_repair:
                        tr = time.perf_counter()
                        child, removed_n = repair_feasibility_with_stats(child, self.evaluator, self.rng)
                        rep_time += time.perf_counter() - tr
                        rep_calls += 1
                        if removed_n > 0:
                            rep_triggered += 1
                            rep_removed += removed_n

                    offspring.append(child)
                    parent_fit_pairs.append((fit_a, fit_b))

            te = time.perf_counter()
            offspring_results = [self.evaluator.evaluate(ind, generation=g) for ind in offspring]
            eval_time += time.perf_counter() - te
            eval_count += len(offspring_results)

            for child_res, (fa, fb) in zip(offspring_results, parent_fit_pairs):
                offspring_total += 1
                p_avg = 0.5 * (fa + fb)
                p_best = min(fa, fb)
                if child_res.fitness < p_avg:
                    offspring_better_avg += 1
                elif child_res.fitness > p_avg:
                    offspring_worse_avg += 1
                if child_res.fitness < p_best:
                    offspring_better_best += 1
                if child_res.constraints.is_feasible:
                    offspring_feasible += 1

            population = next_population + offspring
            results = next_results + offspring_results

            curr_best_idx = int(np.argmin([r.fitness for r in results]))
            curr_best_eval = results[curr_best_idx]
            curr_feasible_pairs = [
                (ind, res) for ind, res in zip(population, results) if res.constraints.is_feasible
            ]

            improved = False
            if curr_feasible_pairs:
                if first_feasible_gen is None:
                    first_feasible_gen = g
                cand_chrom, cand_eval = min(curr_feasible_pairs, key=lambda pair: pair[1].objective)
                if best_feasible_eval is None or cand_eval.objective < best_feasible_eval.objective - self.params.improvement_tol:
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

            if improved:
                improvement_epochs += 1
                stagnation = 0
                since_restart = 0
            else:
                stagnation += 1
                since_restart += 1

            if (
                self.params.restart_stagnation is not None
                and self.params.restart_stagnation > 0
                and since_restart >= self.params.restart_stagnation
                and stagnation < self.params.stagnation_limit
            ):
                keep_n = max(n_elites, min(n_pop - 1, int(round(self.params.restart_keep_ratio * n_pop))))
                restart_order = np.argsort([r.fitness for r in results])
                kept_pop = [population[int(idx)].copy() for idx in restart_order[:keep_n]]
                kept_res = [results[int(idx)] for idx in restart_order[:keep_n]]
                fresh_pop = self.initializer.generate(count=n_pop - keep_n)
                tr_e = time.perf_counter()
                fresh_res = [self.evaluator.evaluate(ind, generation=g) for ind in fresh_pop]
                eval_time += time.perf_counter() - tr_e
                eval_count += len(fresh_res)
                population = kept_pop + fresh_pop
                results = kept_res + fresh_res
                since_restart = 0
                restart_epochs.append(g)

            self._record_generation(history, population, results, sigma, p_m)

            if progress_callback is not None:
                progress_callback(g, self.params.max_generations, best_feasible_eval or best_overall_eval, history)

            if stagnation >= self.params.stagnation_limit:
                stopped_early = True
                break

        total_time = time.perf_counter() - t_total_start
        sparse_bytes = sum(a.data.nbytes + a.indices.nbytes + a.indptr.nbytes for a in self.photometry.a_by_type)
        dense_bytes = self.evaluator._a_tpi.nbytes if self.evaluator._a_tpi is not None else 0
        pop_bytes = sum(ind.t_grid.nbytes + ind.u_grid.nbytes for ind in population)
        eval_bytes = sum(r.e_i.nbytes + r.e_worst.nbytes + r.cri_i.nbytes + r.cct_i.nbytes for r in results)
        peak_memory_kb = (sparse_bytes + dense_bytes + pop_bytes + eval_bytes) / 1024.0

        final_best_idx = int(np.argmin([r.fitness for r in results]))
        final_best_chrom = population[final_best_idx].copy()
        final_best_eval = results[final_best_idx]

        if best_feasible_chrom is not None and best_feasible_eval is not None:
            final_chrom = best_feasible_chrom
            final_eval = best_feasible_eval
        else:
            final_chrom = best_overall_chrom
            final_eval = best_overall_eval

        stats = OperatorStats(
            evaluations_count=eval_count,
            selection_calls=sel_calls,
            selection_time_s=sel_time,
            crossover_calls=cross_calls,
            crossover_time_s=cross_time,
            offspring_total=offspring_total,
            offspring_better_than_parents_avg=offspring_better_avg,
            offspring_better_than_best_parent=offspring_better_best,
            offspring_worse_than_parents_avg=offspring_worse_avg,
            offspring_feasible_count=offspring_feasible,
            mutation_calls=mut_calls,
            mutation_time_s=mut_time,
            mutation_op_counts=(mut_op_counts[0], mut_op_counts[1], mut_op_counts[2], mut_op_counts[3]),
            repair_calls=rep_calls,
            repair_triggered=rep_triggered,
            repair_fixtures_removed=rep_removed,
            repair_time_s=rep_time,
            evaluation_time_s=eval_time,
            total_time_s=total_time,
            peak_memory_kb=peak_memory_kb,
            first_feasible_gen=first_feasible_gen,
            improvement_epochs=improvement_epochs,
            mutation_boost_epochs=mutation_boost_epochs,
            restart_epochs=tuple(restart_epochs),
        )

        return RunResult(
            best_chromosome=final_chrom,
            best_eval=final_eval,
            initial_best_chromosome=initial_best_chrom,
            initial_best_eval=initial_best_eval,
            final_best_chromosome=final_best_chrom,
            final_best_eval=final_best_eval,
            history=history,
            stats=stats,
            generations_run=generations_run,
            stopped_early=stopped_early,
        )
