import numpy as np
from scipy import sparse

from .schemas import FixtureCatalog, HallConfig, PhotometryModel, ZoneSpec


def _assign_zones(coords: np.ndarray, zones: tuple[ZoneSpec, ...]) -> np.ndarray:
    x = coords[:, 0]
    zone_ids = np.full(coords.shape[0], zones[-1].zone_id, dtype=np.int16)
    for z in reversed(zones):
        mask = (x >= z.x_min) & (x <= z.x_max)
        zone_ids[mask] = z.zone_id
    return zone_ids


def build_photometry_model(hall: HallConfig, catalog: FixtureCatalog) -> PhotometryModel:
    xs_p = np.arange(hall.step_p / 2.0, hall.length, hall.step_p, dtype=np.float32)
    ys_p = np.arange(hall.step_p / 2.0, hall.width, hall.step_p, dtype=np.float32)
    gx_p, gy_p = np.meshgrid(xs_p, ys_p)
    coords_p = np.column_stack([gx_p.ravel(), gy_p.ravel()])
    grid_shape_p = (ys_p.size, xs_p.size)

    xs_i = np.arange(hall.step_i / 2.0, hall.length, hall.step_i, dtype=np.float32)
    ys_i = np.arange(hall.step_i / 2.0, hall.width, hall.step_i, dtype=np.float32)
    gx_i, gy_i = np.meshgrid(xs_i, ys_i)
    coords_i = np.column_stack([gx_i.ravel(), gy_i.ravel()])
    grid_shape_i = (ys_i.size, xs_i.size)

    if hall.zone_grid_p is not None:
        zg = np.asarray(hall.zone_grid_p, dtype=np.int16)
        if zg.shape != grid_shape_p:
            raise ValueError(
                f"Nieprawidlowy ksztalt zone_grid_p: {zg.shape}, oczekiwano {grid_shape_p}."
            )
        zone_id_p = zg.ravel()
        c_idx = np.clip(np.floor(coords_i[:, 0] / hall.step_p).astype(np.int32), 0, grid_shape_p[1] - 1)
        r_idx = np.clip(np.floor(coords_i[:, 1] / hall.step_p).astype(np.int32), 0, grid_shape_p[0] - 1)
        zone_id_i = zg[r_idx, c_idx]
    else:
        zone_id_p = _assign_zones(coords_p, hall.zones)
        zone_id_i = _assign_zones(coords_i, hall.zones)

    n_i = coords_i.shape[0]
    default_z = hall.zones[0]
    e_min = np.full(n_i, default_z.e_min, dtype=np.float32)
    e_ref = np.full(n_i, default_z.e_ref, dtype=np.float32)
    e_aw = np.full(n_i, default_z.e_aw, dtype=np.float32)
    cri_min = np.full(n_i, default_z.cri_min, dtype=np.float32)
    cct_min = np.full(n_i, default_z.cct_min, dtype=np.float32)
    cct_max = np.full(n_i, default_z.cct_max, dtype=np.float32)
    w_i = np.full(n_i, default_z.weight, dtype=np.float32)

    for z in hall.zones:
        m = zone_id_i == z.zone_id
        e_min[m] = z.e_min
        e_ref[m] = z.e_ref
        e_aw[m] = z.e_aw
        cri_min[m] = z.cri_min
        cct_min[m] = z.cct_min
        cct_max[m] = z.cct_max
        w_i[m] = z.weight

    diff = coords_i[:, None, :] - coords_p[None, :, :]
    d2_sq = np.sum(diff ** 2, axis=2)
    d2 = np.sqrt(d2_sq)
    in_range = d2 <= hall.radius

    delta_h = np.float32(hall.height - hall.work_plane_height)
    dist_3d_sq = d2_sq + delta_h ** 2
    cos_theta = delta_h / np.sqrt(dist_3d_sq)

    a_matrices = []
    for t in range(1, catalog.num_types + 1):
        m_t = catalog.beam_m_t[t]
        i0_t = (m_t + 1.0) * catalog.flux_t[t] / (2.0 * np.pi)
        a_dense = np.zeros_like(d2_sq, dtype=np.float32)
        a_dense[in_range] = (
            hall.maintenance_factor
            * i0_t
            * (cos_theta[in_range] ** (m_t + 1.0))
            / dist_3d_sq[in_range]
        )
        a_matrices.append(sparse.csr_matrix(a_dense))

    return PhotometryModel(
        coords_p=coords_p,
        grid_shape_p=grid_shape_p,
        zone_id_p=zone_id_p,
        coords_i=coords_i,
        grid_shape_i=grid_shape_i,
        zone_id_i=zone_id_i,
        e_min=e_min,
        e_ref=e_ref,
        e_aw=e_aw,
        cri_min=cri_min,
        cct_min=cct_min,
        cct_max=cct_max,
        w_i=w_i,
        a_by_type=tuple(a_matrices),
    )
