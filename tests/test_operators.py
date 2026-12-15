from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lighting_ea import (
    Chromosome,
    LightingEvaluator,
    PopulationInitializer,
    build_photometry_model,
    compute_population_diversity,
    create_default_instance,
    deb_tournament_selection,
    mutate,
    rank_selection,
    repair_feasibility,
    spatial_crossover_2d,
    tournament_selection,
    uniform_crossover_2d,
)


def test_repair_feasibility_enforces_budget_and_p_max_on_overloaded_chromosome() -> None:
    hall, catalog, params = create_default_instance()
    photometry = build_photometry_model(hall, catalog)
    evaluator = LightingEvaluator(hall, catalog, photometry, params)
    rng = np.random.default_rng(101)

    # Skrajnie przeladowany chromosom: wszystkie 60 wezlow z najdrozszym typem 4 (84 000 PLN, 60 opraw)
    overloaded = Chromosome(
        t_grid=np.full(photometry.grid_shape_p, 4, dtype=np.uint8),
        u_grid=np.ones(photometry.grid_shape_p, dtype=np.float32),
    )
    ev_before = evaluator.evaluate(overloaded, generation=0)
    assert not ev_before.constraints.budget_ok
    assert not ev_before.constraints.count_ok

    repaired = repair_feasibility(overloaded, evaluator, rng)
    ev_after = evaluator.evaluate(repaired, generation=0)
    assert ev_after.constraints.budget_ok
    assert ev_after.constraints.count_ok
    assert ev_after.constraints.dimming_ok
    assert repaired.active_count <= hall.p_max
    assert ev_after.c_inv <= hall.budget + 1e-6


def test_repair_leaves_compliant_chromosome_untouched() -> None:
    hall, catalog, params = create_default_instance()
    photometry = build_photometry_model(hall, catalog)
    evaluator = LightingEvaluator(hall, catalog, photometry, params)
    rng = np.random.default_rng(7)

    chrom = Chromosome.empty(photometry.grid_shape_p)
    chrom.t_grid[0, 0] = 1
    chrom.u_grid[0, 0] = 0.6
    repaired = repair_feasibility(chrom, evaluator, rng)
    assert np.array_equal(repaired.t_grid, chrom.t_grid)
    assert np.allclose(repaired.u_grid, chrom.u_grid)


def test_spatial_and_uniform_crossover_preserve_consistency() -> None:
    hall, catalog, params = create_default_instance()
    photometry = build_photometry_model(hall, catalog)
    evaluator = LightingEvaluator(hall, catalog, photometry, params)
    rng = np.random.default_rng(202)
    init = PopulationInitializer(hall, catalog, photometry, params, rng)

    p1 = init.create_random_individual()
    p2 = init.create_heuristic_individual()

    for cross_fn in (spatial_crossover_2d, uniform_crossover_2d):
        c1, c2 = cross_fn(p1, p2, catalog, params.blx_alpha, rng)
        for child in (c1, c2):
            ev = evaluator.evaluate(child, 0)
            assert ev.constraints.dimming_ok
            assert child.t_grid.shape == photometry.grid_shape_p
            assert np.all(child.t_grid <= catalog.num_types)

    # Przypadek zdegenerowany: siatka 1x1 i 1x4
    small_a = Chromosome(np.array([[2]], dtype=np.uint8), np.array([[0.5]], dtype=np.float32))
    small_b = Chromosome(np.array([[2]], dtype=np.uint8), np.array([[0.9]], dtype=np.float32))
    sc1, sc2 = spatial_crossover_2d(small_a, small_b, catalog, 0.25, rng)
    assert catalog.u_min_t[2] <= sc1.u_grid[0, 0] <= 1.0
    assert catalog.u_min_t[2] <= sc2.u_grid[0, 0] <= 1.0


def test_mutation_modes_zero_prob_and_empty_chromosome() -> None:
    hall, catalog, params = create_default_instance()
    photometry = build_photometry_model(hall, catalog)
    evaluator = LightingEvaluator(hall, catalog, photometry, params)
    rng = np.random.default_rng(303)
    init = PopulationInitializer(hall, catalog, photometry, params, rng)

    base = init.create_heuristic_individual()
    same = mutate(base, catalog, photometry, p_m=0.0, sigma=0.1, rng=rng)
    assert np.array_equal(same.t_grid, base.t_grid)
    assert np.allclose(same.u_grid, base.u_grid)

    # Wysokie p_m przechodzi przez wszystkie 4 operatory bez utraty spojnosci
    mutated = mutate(base, catalog, photometry, p_m=0.5, sigma=0.2, rng=rng)
    assert evaluator.evaluate(mutated, 0).constraints.dimming_ok
    assert not (
        np.array_equal(mutated.t_grid, base.t_grid)
        and np.allclose(mutated.u_grid, base.u_grid)
    )

    # Mutacja pustego chromosomu nie rzuca wyjatkow
    empty = Chromosome.empty(photometry.grid_shape_p)
    m_empty = mutate(empty, catalog, photometry, p_m=0.5, sigma=0.1, rng=rng)
    assert evaluator.evaluate(m_empty, 0).constraints.dimming_ok


def test_selection_methods_and_population_diversity() -> None:
    hall, catalog, params = create_default_instance()
    photometry = build_photometry_model(hall, catalog)
    evaluator = LightingEvaluator(hall, catalog, photometry, params)
    rng = np.random.default_rng(404)
    init = PopulationInitializer(hall, catalog, photometry, params, rng)

    pop = init.generate()
    results = [evaluator.evaluate(ind, generation=0) for ind in pop]

    idx_t = tournament_selection(results, k=3, rng=rng)
    idx_d = deb_tournament_selection(results, k=3, rng=rng)
    idx_r = rank_selection(results, rng=rng)
    assert 0 <= idx_t < len(pop)
    assert 0 <= idx_d < len(pop)
    assert 0 <= idx_r < len(pop)

    # Roznorodnosc: klony maja 1 unikalny osobnik i dystans Hamminga = 0
    clones = [pop[0].copy() for _ in range(10)]
    u_cnt, d_cnt, ham = compute_population_diversity(clones, catalog.num_types)
    assert u_cnt == 1
    assert d_cnt == 9
    assert np.isclose(ham, 0.0)

    # Populacja startowa ma wysoka roznorodnosc
    u_cnt2, _, ham2 = compute_population_diversity(pop, catalog.num_types)
    assert u_cnt2 == len(pop)
    assert ham2 > 0.3
