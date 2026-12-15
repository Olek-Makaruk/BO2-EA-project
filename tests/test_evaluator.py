import math
import numpy as np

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


def test_e_worst_matches_bruteforce_q() -> None:
    hall, catalog, params = create_default_instance(extended_catalog=True)
    phot = build_photometry_model(hall, catalog)
    rng = np.random.default_rng(101)
    ev = LightingEvaluator(hall, catalog, phot, params)
    init = PopulationInitializer(hall, catalog, phot, params, rng)

    for ind in init.generate(count=8):
        e_i, e_worst_fast, _, _ = ev.compute_optical_fields(ind)
        active_p = np.flatnonzero(ind.t_grid.ravel() > 0)
        e_worst_bf = e_i.copy()
        for p in active_p:
            c_fail = ind.copy()
            c_fail.t_grid.ravel()[p] = 0
            c_fail.u_grid.ravel()[p] = 0.0
            e_q, _, _, _ = ev.compute_optical_fields(c_fail)
            e_worst_bf = np.minimum(e_worst_bf, e_q)
        assert np.allclose(e_worst_fast, e_worst_bf, atol=1e-5)


def test_empty_chromosome_safety() -> None:
    hall, catalog, params = create_default_instance(extended_catalog=False)
    phot = build_photometry_model(hall, catalog)
    ev = LightingEvaluator(hall, catalog, phot, params)

    empty = Chromosome.empty(phot.grid_shape_p)
    res = ev.evaluate(empty, generation=0)

    assert math.isfinite(res.fitness)
    assert math.isfinite(res.objective)
    assert not np.any(np.isnan(res.e_i))
    assert not np.any(np.isnan(res.cri_i))
    assert not np.any(np.isnan(res.cct_i))
    assert res.constraints.is_feasible is False
    assert res.constraints.unlit_points == phot.num_i


def test_hand_calculated_single_fixture_photometry() -> None:
    zone = ZoneSpec(0, "Test", 0.0, 4.0, 100.0, 150.0, 50.0, 80.0, 3500.0, 4500.0, 1.0)
    hall = HallConfig(
        length=4.0,
        width=4.0,
        height=5.0,
        work_plane_height=1.0,
        radius=10.0,
        step_p=4.0,
        step_i=4.0,
        maintenance_factor=0.8,
        budget=5000.0,
        p_max=1,
        annual_hours=1000.0,
        energy_price=1.0,
        alpha=1.0,
        beta=1.0,
        gamma=0.0,
        zones=(zone,),
    )
    catalog = FixtureCatalog(
        names=("Brak", "Single 100W"),
        c_t=np.array([0.0, 500.0], dtype=np.float32),
        p_t=np.array([0.0, 100.0], dtype=np.float32),
        flux_t=np.array([0.0, 20000.0], dtype=np.float32),
        cri_t=np.array([0.0, 85.0], dtype=np.float32),
        cct_t=np.array([0.0, 4000.0], dtype=np.float32),
        u_min_t=np.array([0.0, 0.1], dtype=np.float32),
        beam_m_t=np.array([0.0, 1.0], dtype=np.float32),
    )
    phot = build_photometry_model(hall, catalog)
    ev = LightingEvaluator(hall, catalog, phot, EAParams())
    chrom = Chromosome(t_grid=np.array([[1]], dtype=np.uint8), u_grid=np.array([[0.5]], dtype=np.float32))

    res = ev.evaluate(chrom, generation=0)
    delta_h = 4.0
    i0 = (1.0 + 1.0) * 20000.0 / (2.0 * math.pi)
    expected_e = 0.8 * i0 / (delta_h ** 2) * 0.5
    assert np.isclose(res.e_i[0], expected_e, rtol=1e-4)
    assert np.isclose(res.e_worst[0], 0.0, atol=1e-6)
    assert np.isclose(res.cri_i[0], 85.0, atol=1e-5)
    assert np.isclose(res.cct_i[0], 4000.0, atol=1e-5)
    assert np.isclose(res.c_inv, 500.0)
    assert np.isclose(res.c_energ, 50.0)


def test_rescore_matches_full_evaluate() -> None:
    hall, catalog, params = create_default_instance(extended_catalog=True)
    phot = build_photometry_model(hall, catalog)
    rng = np.random.default_rng(55)
    ev = LightingEvaluator(hall, catalog, phot, params)
    chrom = PopulationInitializer(hall, catalog, phot, params, rng).create_random_individual()

    res_g0 = ev.evaluate(chrom, generation=0)
    res_g250_direct = ev.evaluate(chrom, generation=250)
    res_g250_rescored = ev.rescore(res_g0, generation=250)

    assert np.isclose(res_g250_direct.fitness, res_g250_rescored.fitness, rtol=1e-12)
    assert np.isclose(res_g250_direct.penalty_total, res_g250_rescored.penalty_total, rtol=1e-12)
