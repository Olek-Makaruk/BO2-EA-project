from dataclasses import dataclass, field
import math
import numpy as np

from .evaluator import LightingEvaluator
from .operators import (
    PopulationInitializer,
    compute_zone_preferred_types,
    mutate,
    repair_feasibility,
    spatial_crossover_2d,
    tournament_selection,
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
    best_feasible_objective: list[float] = field(default_factory=list)
    feasible_ratio: list[float] = field(default_factory=list)
    best_c_inv: list[float] = field(default_factory=list)
    best_c_energ: list[float] = field(default_factory=list)
    best_c_nier: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class RunResult:
    best_chromosome: Chromosome
    best_eval: EvalResult
    history: RunHistory
    generations_run: int
    stopped_early: bool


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

    def _record_generation(self, history: RunHistory, results: list[EvalResult]) -> None:
        fitnesses = [r.fitness for r in results]
        best_idx = int(np.argmin(fitnesses))
        feasible_results = [r for r in results if r.constraints.is_feasible]

        history.best_fitness.append(float(fitnesses[best_idx]))
        history.mean_fitness.append(float(np.mean(fitnesses)))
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

    def _adaptive_sigma(self, generation: int) -> float:
        progress = min(max(generation, 0), self.params.max_generations) / max(self.params.max_generations, 1)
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
        population = self.initializer.generate()
        results = [self.evaluator.evaluate(ind, generation=0) for ind in population]

        history = RunHistory()
        self._record_generation(history, results)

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
        else:
            best_feasible_chrom = None
            best_feasible_eval = None

        n_pop = self.params.population_size
        n_elites = max(1, int(self.params.elitism_ratio * n_pop))
        stagnation = 0
        generations_run = 0
        stopped_early = False

        for g in range(1, self.params.max_generations + 1):
            generations_run = g

            # Re-score existing population under the new penalty scale so selection and elitism stay consistent.
            results = [self.evaluator.rescore(res, g) for res in results]
            best_overall_eval = self.evaluator.rescore(best_overall_eval, g)

            order = np.argsort([r.fitness for r in results])
            next_population = [population[int(idx)].copy() for idx in order[:n_elites]]
            next_results = [results[int(idx)] for idx in order[:n_elites]]

            sigma = self._adaptive_sigma(g)
            p_m = self._adaptive_mutation_prob(stagnation)

            offspring: list[Chromosome] = []
            while len(next_population) + len(offspring) < n_pop:
                idx_a = tournament_selection(results, self.params.tournament_k, self.rng)
                idx_b = tournament_selection(results, self.params.tournament_k, self.rng)

                if self.rng.random() < self.params.crossover_prob:
                    child_1, child_2 = spatial_crossover_2d(
                        population[idx_a],
                        population[idx_b],
                        self.catalog,
                        self.params.blx_alpha,
                        self.rng,
                    )
                else:
                    child_1 = population[idx_a].copy()
                    child_2 = population[idx_b].copy()

                for child in (child_1, child_2):
                    if len(next_population) + len(offspring) >= n_pop:
                        break
                    child = mutate(
                        child,
                        self.catalog,
                        self.photometry,
                        p_m,
                        sigma,
                        self.rng,
                        zone_preferred_types=self._zone_preferred_types,
                    )
                    child = repair_feasibility(child, self.evaluator, self.rng)
                    offspring.append(child)

            offspring_results = [self.evaluator.evaluate(ind, generation=g) for ind in offspring]
            population = next_population + offspring
            results = next_results + offspring_results

            self._record_generation(history, results)

            curr_best_idx = int(np.argmin([r.fitness for r in results]))
            curr_best_eval = results[curr_best_idx]
            curr_feasible_pairs = [
                (ind, res) for ind, res in zip(population, results) if res.constraints.is_feasible
            ]

            improved = False
            if curr_feasible_pairs:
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

            stagnation = 0 if improved else stagnation + 1
            if stagnation >= self.params.stagnation_limit:
                stopped_early = True
                break

        if best_feasible_chrom is not None and best_feasible_eval is not None:
            final_chrom = best_feasible_chrom
            final_eval = best_feasible_eval
        else:
            final_chrom = best_overall_chrom
            final_eval = best_overall_eval

        return RunResult(
            best_chromosome=final_chrom,
            best_eval=final_eval,
            history=history,
            generations_run=generations_run,
            stopped_early=stopped_early,
        )
