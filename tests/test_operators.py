from dataclasses import replace
from pathlib import Path
import numpy as np

from lighting_ea import (
    PRESET_NAMES,
    Chromosome,
    EvolutionaryEngine,
    LightingEvaluator,
    PopulationInitializer,
    build_photometry_model,
    create_default_instance,
    crossover,
    generate_test_instance,
    load_instance,
    mutate,
    repair_feasibility,
    save_instance,
    select_parent,
    spatial_crossover_2d,
)
from lighting_ea.viz import plot_convergence, plot_heatmaps, plot_operator_stats


def test_repair_feasibility_overloaded_chromosome() -> None:
    hall, catalog, params = create_default_instance(extended_catalog=True)
    phot = build_photometry_model(hall, catalog)
    rng = np.random.default_rng(202)
    ev = LightingEvaluator(hall, catalog, phot, params)

    most_expensive = int(np.argmax(catalog.c_t[1:])) + 1
    overloaded = Chromosome(
        t_grid=np.full(phot.grid_shape_p, most_expensive, dtype=np.uint8),
        u_grid=np.ones(phot.grid_shape_p, dtype=np.float32),
    )
    repaired = repair_feasibility(overloaded, ev, rng)
    res = ev.evaluate(repaired, generation=0)

    assert res.constraints.budget_ok is True
    assert res.constraints.count_ok is True
    assert res.constraints.dimming_ok is True


def test_all_selection_and_crossover_variants() -> None:
    hall, catalog, params = create_default_instance(extended_catalog=True)
    phot = build_photometry_model(hall, catalog)
    rng = np.random.default_rng(303)
    ev = LightingEvaluator(hall, catalog, phot, params)
    pop = PopulationInitializer(hall, catalog, phot, params, rng).generate(count=20)
    results = [ev.evaluate(ind, 0) for ind in pop]

    for method in ("tournament", "roulette", "rank"):
        idx = select_parent(results, method, k=3, rng=rng)
        assert 0 <= idx < len(pop)

    for cm in ("spatial_2d", "uniform", "two_point"):
        c1, c2 = crossover(pop[0], pop[1], catalog, cm, blx_alpha=0.25, rng=rng)
        assert c1.t_grid.shape == phot.grid_shape_p
        assert c2.t_grid.shape == phot.grid_shape_p
        assert ev.evaluate(c1, 0).constraints.dimming_ok
        assert ev.evaluate(c2, 0).constraints.dimming_ok


def test_spatial_crossover_blx_consistency() -> None:
    hall, catalog, _ = create_default_instance(extended_catalog=False)
    phot = build_photometry_model(hall, catalog)
    rng = np.random.default_rng(404)
    p1 = Chromosome(np.full(phot.grid_shape_p, 2, dtype=np.uint8), np.full(phot.grid_shape_p, 0.4, dtype=np.float32))
    p2 = Chromosome(np.full(phot.grid_shape_p, 2, dtype=np.uint8), np.full(phot.grid_shape_p, 0.8, dtype=np.float32))
    c1, c2 = spatial_crossover_2d(p1, p2, catalog, blx_alpha=0.25, rng=rng)

    assert np.all(c1.u_grid >= catalog.u_min_t[2] - 1e-6)
    assert np.all(c1.u_grid <= 1.0 + 1e-6)
    assert np.all(c2.u_grid >= catalog.u_min_t[2] - 1e-6)
    assert np.all(c2.u_grid <= 1.0 + 1e-6)


def test_mutate_each_operator_individually() -> None:
    hall, catalog, params = create_default_instance(extended_catalog=True)
    phot = build_photometry_model(hall, catalog)
    rng = np.random.default_rng(505)
    ev = LightingEvaluator(hall, catalog, phot, params)
    base = PopulationInitializer(hall, catalog, phot, params, rng).create_heuristic_individual()

    for op_idx in range(4):
        weights = [0.0, 0.0, 0.0, 0.0]
        weights[op_idx] = 1.0
        counts = [0, 0, 0, 0]
        mutated = mutate(
            base,
            catalog,
            phot,
            p_m=0.1,
            sigma=0.1,
            rng=rng,
            op_weights=tuple(weights),
            op_counts=counts,
        )
        assert counts[op_idx] > 0
        assert sum(counts) == counts[op_idx]
        assert ev.evaluate(mutated, 0).constraints.dimming_ok

    unchanged = mutate(base, catalog, phot, p_m=0.0, sigma=0.1, rng=rng)
    assert np.array_equal(base.t_grid, unchanged.t_grid)
    assert np.allclose(base.u_grid, unchanged.u_grid)


def test_engine_integration_and_json_roundtrip(tmp_path: Path) -> None:
    hall, catalog, params = generate_test_instance("small", extended_catalog=True)
    params = replace(
        params,
        population_size=24,
        max_generations=20,
        restart_stagnation=8,
        seed=77,
    )

    json_file = tmp_path / "instance.json"
    save_instance(json_file, hall, catalog, params)
    hall2, catalog2, params2 = load_instance(json_file)
    assert hall2.length == hall.length
    assert catalog2.num_types == catalog.num_types
    assert params2.seed == params.seed

    phot = build_photometry_model(hall2, catalog2)
    res = EvolutionaryEngine(hall2, catalog2, phot, params2).run()

    assert len(res.history.best_fitness) == res.generations_run + 1
    assert len(res.history.diversity) == res.generations_run + 1
    assert res.stats.evaluations_count >= params2.population_size
    assert res.best_eval.fitness <= res.initial_best_eval.fitness + 1e-6 or res.best_eval.constraints.is_feasible

    fig1 = plot_convergence(res, save_path=tmp_path / "conv.png")
    fig2 = plot_heatmaps(res.best_chromosome, res.best_eval, hall2, catalog2, phot, save_path=tmp_path / "heat.png")
    fig3 = plot_operator_stats(res, save_path=tmp_path / "ops.png")
    assert fig1 is not None and (tmp_path / "conv.png").exists()
    assert fig2 is not None and (tmp_path / "heat.png").exists()
    assert fig3 is not None and (tmp_path / "ops.png").exists()


def test_all_presets_build_photometry() -> None:
    for preset in PRESET_NAMES:
        hall, catalog, _ = generate_test_instance(preset, extended_catalog=True)
        phot = build_photometry_model(hall, catalog)
        assert phot.num_p > 0
        assert phot.num_i > 0
        assert len(phot.a_by_type) == catalog.num_types
