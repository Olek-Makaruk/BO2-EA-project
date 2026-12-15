from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lighting_ea import Chromosome, build_photometry_model, create_default_instance


def test_empty_chromosome_and_copy_isolation() -> None:
    hall, catalog, _ = create_default_instance()
    photometry = build_photometry_model(hall, catalog)

    empty = Chromosome.empty(photometry.grid_shape_p)
    assert empty.t_grid.shape == photometry.grid_shape_p
    assert empty.u_grid.shape == photometry.grid_shape_p
    assert empty.active_count == 0
    assert np.all(empty.t_grid == 0)
    assert np.all(empty.u_grid == 0.0)

    clone = empty.copy()
    clone.t_grid[0, 0] = 2
    clone.u_grid[0, 0] = 0.8
    assert empty.active_count == 0
    assert clone.active_count == 1


def test_enforce_consistency_clips_types_and_dimming() -> None:
    _, catalog, _ = create_default_instance()
    t_grid = np.array([[0, 1, 3], [4, 9, 2]], dtype=np.uint8)
    u_grid = np.array([[0.75, 0.05, 1.50], [0.10, 0.50, 0.60]], dtype=np.float32)
    chrom = Chromosome(t_grid=t_grid, u_grid=u_grid).enforce_consistency(catalog)

    # Nieaktywny wezel musi miec u = 0
    assert chrom.t_grid[0, 0] == 0
    assert chrom.u_grid[0, 0] == 0.0
    # Typ 9 przyciety do max (4)
    assert chrom.t_grid[1, 1] == catalog.num_types
    # Moce przyciete do [u_min_t, 1.0]
    assert np.isclose(chrom.u_grid[0, 1], catalog.u_min_t[1])
    assert np.isclose(chrom.u_grid[0, 2], 1.0)
    assert np.isclose(chrom.u_grid[1, 0], catalog.u_min_t[4])
    assert np.isclose(chrom.u_grid[1, 2], 0.60)


def test_decision_matrices_roundtrip() -> None:
    hall, catalog, _ = create_default_instance()
    photometry = build_photometry_model(hall, catalog)
    rng = np.random.default_rng(123)

    t_grid = rng.integers(0, catalog.num_types + 1, size=photometry.grid_shape_p, dtype=np.uint8)
    u_grid = rng.uniform(0.0, 1.0, size=photometry.grid_shape_p).astype(np.float32)
    orig = Chromosome(t_grid=t_grid, u_grid=u_grid).enforce_consistency(catalog)

    x_pt, u_pt, z_pt = orig.to_decision_matrices(catalog.num_types)
    assert x_pt.shape == (photometry.num_p, catalog.num_types)
    assert u_pt.shape == (photometry.num_p, catalog.num_types)
    assert z_pt.shape == (photometry.num_p, catalog.num_types)

    # Ograniczenie: najwyzej 1 oprawa na wezel (sum_t x_pt <= 1)
    assert np.all(np.sum(x_pt, axis=1) <= 1)
    # Ograniczenie spojnosci sterowania: u_min * z <= u <= z <= x
    u_mins = catalog.u_min_t[1:][None, :]
    assert np.all(z_pt <= x_pt)
    assert np.all(u_pt <= z_pt + 1e-6)
    assert np.all(u_pt >= u_mins * z_pt - 1e-6)

    reconstructed = Chromosome.from_decision_matrices(
        x_pt, u_pt, photometry.grid_shape_p, catalog
    )
    assert np.array_equal(reconstructed.t_grid, orig.t_grid)
    assert np.allclose(reconstructed.u_grid, orig.u_grid, atol=1e-6)
