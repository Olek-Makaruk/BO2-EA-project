from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lighting_ea import (
    EvolutionaryEngine,
    LightingEvaluator,
    build_photometry_model,
    create_default_instance,
    create_infeasible_malicious_instance,
    create_small_exact_instance,
    create_weight_scenario,
    get_named_instance,
    load_instance_json,
    save_instance_json,
    save_result_json,
    solve_small_exact,
)
from lighting_ea.viz import (
    plot_convergence,
    plot_hall_heatmaps,
    plot_initial_vs_final,
    plot_operator_and_timing_stats,
    plot_population_diagnostics,
)


def test_reproducibility_with_fixed_seed() -> None:
    hall, catalog, params = create_small_exact_instance()
    pm = build_photometry_model(hall, catalog)
    p = replace(params, population_size=30, max_generations=25, seed=99)

    r1 = EvolutionaryEngine(hall, catalog, pm, p).run()
    r2 = EvolutionaryEngine(hall, catalog, pm, p).run()

    assert np.array_equal(r1.best_chromosome.t_grid, r2.best_chromosome.t_grid)
    assert np.allclose(r1.best_chromosome.u_grid, r2.best_chromosome.u_grid)
    assert np.isclose(r1.best_eval.fitness, r2.best_eval.fitness)
    assert r1.history.best_fitness == r2.history.best_fitness


def test_small_instance_ea_vs_exact_global_optimum() -> None:
    hall, catalog, params = create_small_exact_instance()
    pm = build_photometry_model(hall, catalog)

    exact_chrom, exact_eval, checked = solve_small_exact(hall, catalog, pm, params)
    assert checked > 0
    assert exact_chrom is not None
    assert exact_eval is not None
    assert exact_eval.constraints.is_feasible

    ea_res = EvolutionaryEngine(hall, catalog, pm, replace(params, seed=44)).run()
    assert ea_res.best_eval.constraints.is_feasible
    # Rozwiazanie AE nie moze byc istotnie lepsze od globalnego optimum dokladnego
    assert ea_res.best_eval.objective >= exact_eval.objective - 1.0
    # Lecz powinno byc bardzo blisko optimum (< 10% luki)
    rel_gap = (ea_res.best_eval.objective - exact_eval.objective) / exact_eval.objective
    assert rel_gap < 0.10


def test_malicious_infeasible_instance_fails_gracefully() -> None:
    hall, catalog, params = create_infeasible_malicious_instance()
    pm = build_photometry_model(hall, catalog)
    p = replace(params, population_size=30, max_generations=20, stagnation_limit=15, seed=42)

    res = EvolutionaryEngine(hall, catalog, pm, p).run()
    assert not res.best_eval.constraints.is_feasible
    assert res.best_eval.constraints.cri_violated_points > 0
    assert np.isfinite(res.best_eval.fitness)
    assert np.isfinite(res.best_eval.objective)
    assert not np.any(np.isnan(res.best_eval.e_i))
    assert not np.any(np.isnan(res.best_eval.cri_i))


def test_algorithm_variants_and_restart_smoke() -> None:
    hall, catalog, params = create_small_exact_instance()
    pm = build_photometry_model(hall, catalog)

    variants = [
        replace(params, population_size=24, max_generations=25, selection_method="deb_tournament"),
        replace(params, population_size=24, max_generations=25, selection_method="rank"),
        replace(params, population_size=24, max_generations=25, crossover_method="uniform"),
        replace(params, population_size=24, max_generations=25, use_repair=False),
        replace(
            params,
            population_size=24,
            max_generations=40,
            stagnation_limit=40,
            restart_stagnation=8,
            restart_fraction=0.5,
        ),
    ]
    for v in variants:
        res = EvolutionaryEngine(hall, catalog, pm, v).run()
        assert res.generations_run > 0
        assert len(res.history.best_fitness) == res.generations_run + 1
        assert len(res.history.diversity_hamming) == res.generations_run + 1
        assert res.operator_stats.offspring_evaluated > 0
        assert res.timings.total_sec > 0.0


def test_json_io_and_visualization_smoke(tmp_path: Path) -> None:
    hall, catalog, params = create_small_exact_instance()
    cfg_path = tmp_path / "instance.json"
    save_instance_json(cfg_path, hall, catalog, params)

    hall2, catalog2, params2 = load_instance_json(cfg_path)
    pm1 = build_photometry_model(hall, catalog)
    pm2 = build_photometry_model(hall2, catalog2)
    assert np.allclose(pm1.a_by_type[0].toarray(), pm2.a_by_type[0].toarray())

    p_short = replace(params2, population_size=24, max_generations=15, seed=7)
    res = EvolutionaryEngine(hall2, catalog2, pm2, p_short).run()

    res_path = tmp_path / "result.json"
    save_result_json(res_path, res, hall2, catalog2, pm2, p_short)
    parsed = json.loads(res_path.read_text(encoding="utf-8"))
    assert "final_best" in parsed
    assert "operator_stats" in parsed
    assert "timings" in parsed

    # Weryfikacja generacji wszystkich wykresow
    figs = [
        plot_convergence(res, hall2, tmp_path / "conv.png"),
        plot_population_diagnostics(res, tmp_path / "diag.png"),
        plot_hall_heatmaps(res.best_chromosome, res.best_eval, hall2, catalog2, pm2, tmp_path / "heat.png"),
        plot_initial_vs_final(res, hall2, catalog2, pm2, tmp_path / "init_fin.png"),
        plot_operator_and_timing_stats(res, tmp_path / "ops.png"),
    ]
    for f in figs:
        assert f.exists() and f.stat().st_size > 5000


def test_all_named_instances_and_weight_scenarios_build_valid_models() -> None:
    expected_sizes = {
        "small_exact": (6, 24),
        "medium": (40, 160),
        "default": (60, 240),
        "large": (120, 480),
        "tight": (60, 240),
        "infeasible": (60, 240),
    }
    for name, (exp_p, exp_i) in expected_sizes.items():
        hall, catalog, _ = get_named_instance(name)
        pm = build_photometry_model(hall, catalog)
        assert pm.num_p == exp_p
        assert pm.num_i == exp_i

    h_econ, _, _ = create_weight_scenario("economic")
    h_bal, _, _ = create_weight_scenario("balanced")
    h_qual, _, _ = create_weight_scenario("quality")
    assert h_econ.gamma < h_bal.gamma < h_qual.gamma

