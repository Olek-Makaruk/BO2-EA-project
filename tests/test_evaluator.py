from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lighting_ea import (
    Chromosome,
    EAParams,
    FixtureCatalog,
    HallConfig,
    LightingEvaluator,
    PopulationInitializer,
    ZoneSpec,
    build_photometry_model,
    create_default_instance,
)


def test_lambert_photometry_closed_form_and_radius_cutoff() -> None:
    """Weryfikacja reczna wzoru Lamberta w punkcie bezposrednio pod oprawa oraz odciecia R."""
    zones = (ZoneSpec(0, "Test", 0.0, 20.0, 100.0, 200.0, 50.0, 80.0, 3500.0, 5000.0, 1.0),)
    hall = HallConfig(
        length=20.0,
        width=4.0,
        height=6.0,
        work_plane_height=1.0,  # delta_H = 5.0 m
        radius=6.0,
        step_p=4.0,
        step_i=4.0,  # wspolrzedne P i I pokrywaja sie: x = 2, 6, 10, 14, 18; y = 2
        maintenance_factor=0.80,
        budget=10000.0,
        p_max=5,
        annual_hours=4000.0,
        energy_price=1.0,
        alpha=1.0,
        beta=1.0,
        gamma=0.01,
        zones=zones,
    )
    catalog = FixtureCatalog(
        names=("Brak", "LED Test"),
        c_t=np.array([0.0, 500.0], dtype=np.float32),
        p_t=np.array([0.0, 100.0], dtype=np.float32),
        flux_t=np.array([0.0, 20000.0], dtype=np.float32),
        cri_t=np.array([0.0, 85.0], dtype=np.float32),
        cct_t=np.array([0.0, 4500.0], dtype=np.float32),
        u_min_t=np.array([0.0, 0.2], dtype=np.float32),
        beam_m_t=np.array([0.0, 1.5], dtype=np.float32),
    )
    pm = build_photometry_model(hall, catalog)
    a_dense = pm.a_by_type[0].toarray()

    # Punkt bezposrednio pod oprawa p=0 (d_2D = 0, cos(theta) = 1, delta_H = 5)
    delta_h = 5.0
    m_t = 1.5
    i0 = (m_t + 1.0) * 20000.0 / (2.0 * np.pi)
    expected_direct = 0.80 * i0 / (delta_h ** 2)
    assert np.isclose(a_dense[0, 0], expected_direct, rtol=1e-5)

    # Punkt w odleglosci d_2D = 4.0 m <= R=6.0 m
    d2_sq = 16.0
    dist_3d_sq = d2_sq + delta_h ** 2
    cos_t = delta_h / np.sqrt(dist_3d_sq)
    expected_neighbor = 0.80 * i0 * (cos_t ** (m_t + 1.0)) / dist_3d_sq
    assert np.isclose(a_dense[1, 0], expected_neighbor, rtol=1e-5)

    # Punkt w odleglosci d_2D = 8.0 m > R=6.0 m -> dokladnie 0
    assert a_dense[2, 0] == 0.0
    assert a_dense[3, 0] == 0.0


def test_e_worst_matches_bruteforce_single_failure_scenarios() -> None:
    """Weryfikacja rownowaznosci szybkiego E_worst z pelna petla po wszystkich scenariuszach Q."""
    hall, catalog, params = create_default_instance()
    photometry = build_photometry_model(hall, catalog)
    evaluator = LightingEvaluator(hall, catalog, photometry, params)
    rng = np.random.default_rng(77)
    init = PopulationInitializer(hall, catalog, photometry, params, rng)

    test_chroms = [
        init.create_random_individual(),
        init.create_random_individual(),
        init.create_heuristic_individual(),
    ]

    for chrom in test_chroms:
        e_i, e_worst_fast, _, _ = evaluator.compute_optical_fields(chrom)
        active_coords = np.argwhere(chrom.t_grid > 0)
        assert active_coords.shape[0] > 0

        e_worst_bf = e_i.copy()
        for r, c in active_coords:
            failed = chrom.copy()
            failed.t_grid[int(r), int(c)] = 0
            failed.u_grid[int(r), int(c)] = 0.0
            e_q, _, _, _ = evaluator.compute_optical_fields(failed)
            e_worst_bf = np.minimum(e_worst_bf, e_q)

        assert np.allclose(e_worst_fast, e_worst_bf, atol=1e-5, rtol=1e-5)


def test_empty_chromosome_has_no_nan_or_inf() -> None:
    hall, catalog, params = create_default_instance()
    photometry = build_photometry_model(hall, catalog)
    evaluator = LightingEvaluator(hall, catalog, photometry, params)

    empty = Chromosome.empty(photometry.grid_shape_p)
    res = evaluator.evaluate(empty, generation=0)

    assert not res.constraints.is_feasible
    assert res.constraints.unlit_points == photometry.num_i
    assert res.constraints.e_violated_points == photometry.num_i
    assert res.constraints.cri_violated_points == photometry.num_i
    assert res.constraints.cct_violated_points == photometry.num_i
    assert res.constraints.emergency_violated_points == photometry.num_i
    assert res.constraints.budget_ok
    assert res.constraints.count_ok
    assert res.constraints.dimming_ok
    assert np.all(res.e_i == 0.0)
    assert np.all(res.e_worst == 0.0)
    assert np.all(res.cri_i == 0.0)
    assert np.all(res.cct_i == 0.0)
    assert np.isfinite(res.fitness)
    assert np.isfinite(res.objective)
    assert res.c_inv == 0.0
    assert res.c_energ == 0.0


def test_objective_manual_calculation_and_rescore_consistency() -> None:
    hall, catalog, params = create_default_instance()
    photometry = build_photometry_model(hall, catalog)
    evaluator = LightingEvaluator(hall, catalog, photometry, params)

    chrom = Chromosome.empty(photometry.grid_shape_p)
    chrom.t_grid[0, 0] = 3
    chrom.u_grid[0, 0] = 0.80
    chrom.t_grid[2, 5] = 2
    chrom.u_grid[2, 5] = 0.50

    res0 = evaluator.evaluate(chrom, generation=0)
    expected_c_inv = float(catalog.c_t[3] + catalog.c_t[2])
    expected_c_energ = (
        (hall.annual_hours * hall.energy_price / 1000.0)
        * (float(catalog.p_t[3]) * 0.80 + float(catalog.p_t[2]) * 0.50)
    )
    expected_c_nier = float(np.sum(photometry.w_i * (res0.e_i - photometry.e_ref) ** 2))
    expected_obj = (
        hall.alpha * expected_c_inv
        + hall.beta * expected_c_energ
        + hall.gamma * expected_c_nier
    )

    assert np.isclose(res0.c_inv, expected_c_inv, rtol=1e-6)
    assert np.isclose(res0.c_energ, expected_c_energ, rtol=1e-6)
    assert np.isclose(res0.c_nier, expected_c_nier, rtol=1e-6)
    assert np.isclose(res0.objective, expected_obj, rtol=1e-6)

    # Skala kary i rescore
    assert np.isclose(evaluator.penalty_scale(0), 1.0)
    assert np.isclose(
        evaluator.penalty_scale(params.max_generations),
        (1.0 + params.penalty_growth) ** 2,
    )
    g_mid = params.max_generations // 2
    res_mid_direct = evaluator.evaluate(chrom, generation=g_mid)
    res_mid_rescored = evaluator.rescore(res0, generation=g_mid)
    assert np.isclose(res_mid_direct.fitness, res_mid_rescored.fitness, rtol=1e-12)
    assert np.isclose(res_mid_direct.penalty_total, res_mid_rescored.penalty_total, rtol=1e-12)
    assert res_mid_direct.penalty_total > res0.penalty_total
