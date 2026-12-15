import numpy as np

from lighting_ea import (
    Chromosome,
    HallConfig,
    add_fixture,
    build_photometry_model,
    create_default_instance,
    create_extended_catalog,
    remove_fixture,
)


def test_chromosome_enforce_consistency() -> None:
    _, catalog, _ = create_default_instance(extended_catalog=False)
    chrom = Chromosome(
        t_grid=np.array([[0, 1, 99], [2, 0, 3]], dtype=np.uint8),
        u_grid=np.array([[0.8, 0.01, 1.5], [0.5, 0.9, -0.2]], dtype=np.float32),
    )
    chrom.enforce_consistency(catalog)

    assert np.all(chrom.t_grid <= catalog.num_types)
    assert chrom.u_grid[0, 0] == 0.0
    assert chrom.u_grid[1, 1] == 0.0
    assert np.isclose(chrom.u_grid[0, 1], catalog.u_min_t[1])
    assert np.isclose(chrom.u_grid[0, 2], 1.0)
    assert np.isclose(chrom.u_grid[1, 2], catalog.u_min_t[3])
    assert chrom.active_count == 4


def test_decision_matrices_roundtrip() -> None:
    hall, catalog, _ = create_default_instance(extended_catalog=True)
    phot = build_photometry_model(hall, catalog)
    rng = np.random.default_rng(7)

    t_grid = rng.integers(0, catalog.num_types + 1, size=phot.grid_shape_p, dtype=np.uint8)
    u_grid = rng.uniform(0.0, 1.0, size=phot.grid_shape_p).astype(np.float32)
    chrom = Chromosome(t_grid=t_grid, u_grid=u_grid).enforce_consistency(catalog)

    x_pt, u_pt, z_pt = chrom.to_decision_matrices(catalog.num_types)
    assert np.all(np.sum(x_pt, axis=1) <= 1)
    assert np.all(u_pt <= x_pt + 1e-6)
    assert np.array_equal(z_pt, (u_pt > 0.0).astype(np.uint8))

    reconstructed = Chromosome.from_decision_matrices(x_pt, u_pt, phot.grid_shape_p, catalog)
    assert np.array_equal(chrom.t_grid, reconstructed.t_grid)
    assert np.allclose(chrom.u_grid, reconstructed.u_grid)


def test_extended_catalog_integrity_and_mutations() -> None:
    catalog = create_extended_catalog()
    assert catalog.num_types >= 50
    assert len(catalog.names) == catalog.num_types + 1
    assert np.all(catalog.c_t[1:] > 0)
    assert np.all(catalog.p_t[1:] > 0)
    assert np.all(catalog.flux_t[1:] > 0)
    assert np.all((catalog.cri_t[1:] >= 60) & (catalog.cri_t[1:] <= 100))
    assert np.all((catalog.cct_t[1:] >= 2000) & (catalog.cct_t[1:] <= 8000))
    assert np.all((catalog.u_min_t[1:] >= 0.0) & (catalog.u_min_t[1:] <= 1.0))

    updated = add_fixture(catalog, "Custom Test LED 120W", 700.0, 120.0, 20000.0, 90.0, 4500.0, 0.1, 1.4)
    assert updated.num_types == catalog.num_types + 1
    assert updated.names[-1] == "Custom Test LED 120W"

    restored = remove_fixture(updated, updated.num_types)
    assert restored.num_types == catalog.num_types


def test_custom_2d_zone_grid_assignment() -> None:
    hall, catalog, _ = create_default_instance(extended_catalog=False)
    custom_grid = tuple(
        tuple((r + c) % 3 for c in range(10)) for r in range(6)
    )
    hall_custom = HallConfig(
        length=hall.length,
        width=hall.width,
        height=hall.height,
        work_plane_height=hall.work_plane_height,
        radius=hall.radius,
        step_p=hall.step_p,
        step_i=hall.step_i,
        maintenance_factor=hall.maintenance_factor,
        budget=hall.budget,
        p_max=hall.p_max,
        annual_hours=hall.annual_hours,
        energy_price=hall.energy_price,
        alpha=hall.alpha,
        beta=hall.beta,
        gamma=hall.gamma,
        zones=hall.zones,
        zone_grid_p=custom_grid,
    )
    phot = build_photometry_model(hall_custom, catalog)
    assert np.array_equal(phot.zone_id_p.reshape(phot.grid_shape_p), np.asarray(custom_grid))
    assert set(np.unique(phot.zone_id_i)).issubset({0, 1, 2})
