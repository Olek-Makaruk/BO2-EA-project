from dataclasses import dataclass, field
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class FixtureCatalog:
    names: tuple[str, ...]
    c_t: np.ndarray
    p_t: np.ndarray
    flux_t: np.ndarray
    cri_t: np.ndarray
    cct_t: np.ndarray
    u_min_t: np.ndarray
    beam_m_t: np.ndarray

    @property
    def num_types(self) -> int:
        return len(self.c_t) - 1


@dataclass(frozen=True)
class ZoneSpec:
    zone_id: int
    name: str
    x_min: float
    x_max: float
    e_min: float
    e_ref: float
    e_aw: float
    cri_min: float
    cct_min: float
    cct_max: float
    weight: float


@dataclass(frozen=True)
class HallConfig:
    length: float
    width: float
    height: float
    work_plane_height: float
    radius: float
    step_p: float
    step_i: float
    maintenance_factor: float
    budget: float
    p_max: int
    annual_hours: float
    energy_price: float
    alpha: float
    beta: float
    gamma: float
    zones: tuple[ZoneSpec, ...]


@dataclass(frozen=True)
class EAParams:
    population_size: int = 100
    heuristic_ratio: float = 0.30
    max_generations: int = 500
    stagnation_limit: int = 50
    crossover_prob: float = 0.80
    blx_alpha: float = 0.25
    tournament_k: int = 3
    elitism_ratio: float = 0.05
    lambda_e_0: float = 5e6
    lambda_cri_0: float = 5e6
    lambda_cct_0: float = 5e6
    lambda_q_0: float = 5e6
    lambda_bp_0: float = 5e6
    penalty_growth: float = 4.0
    seed: int = 42
    mutation_prob: float | None = None
    sigma_init: float = 0.15
    sigma_min: float = 0.03
    stagnation_boost_epochs: int = 15
    mutation_boost_factor: float = 2.0
    improvement_tol: float = 1e-3
    selection_method: str = "tournament"
    crossover_method: str = "spatial_2d"
    use_repair: bool = True
    restart_stagnation: int | None = None
    restart_fraction: float = 0.50


@dataclass(frozen=True)
class PhotometryModel:
    coords_p: np.ndarray
    grid_shape_p: tuple[int, int]
    zone_id_p: np.ndarray
    coords_i: np.ndarray
    grid_shape_i: tuple[int, int]
    zone_id_i: np.ndarray
    e_min: np.ndarray
    e_ref: np.ndarray
    e_aw: np.ndarray
    cri_min: np.ndarray
    cct_min: np.ndarray
    cct_max: np.ndarray
    w_i: np.ndarray
    a_by_type: tuple[sparse.csr_matrix, ...]

    @property
    def num_p(self) -> int:
        return self.coords_p.shape[0]

    @property
    def num_i(self) -> int:
        return self.coords_i.shape[0]


@dataclass
class Chromosome:
    t_grid: np.ndarray
    u_grid: np.ndarray

    @classmethod
    def empty(cls, grid_shape: tuple[int, int]) -> "Chromosome":
        return cls(
            t_grid=np.zeros(grid_shape, dtype=np.uint8),
            u_grid=np.zeros(grid_shape, dtype=np.float32),
        )

    def copy(self) -> "Chromosome":
        return Chromosome(
            t_grid=self.t_grid.copy(),
            u_grid=self.u_grid.copy(),
        )

    def enforce_consistency(self, catalog: FixtureCatalog) -> "Chromosome":
        np.clip(self.t_grid, 0, catalog.num_types, out=self.t_grid)
        active = self.t_grid > 0
        self.u_grid[~active] = 0.0
        if np.any(active):
            u_mins = catalog.u_min_t[self.t_grid[active]]
            self.u_grid[active] = np.clip(self.u_grid[active], u_mins, 1.0)
        return self

    def to_decision_matrices(self, num_types: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_flat = self.t_grid.ravel()
        u_flat = self.u_grid.ravel()
        n_p = t_flat.size
        x_pt = np.zeros((n_p, num_types), dtype=np.uint8)
        u_pt = np.zeros((n_p, num_types), dtype=np.float32)
        active_idx = np.flatnonzero(t_flat > 0)
        if active_idx.size > 0:
            cols = t_flat[active_idx] - 1
            x_pt[active_idx, cols] = 1
            u_pt[active_idx, cols] = u_flat[active_idx]
        z_pt = (u_pt > 0.0).astype(np.uint8)
        return x_pt, u_pt, z_pt

    @classmethod
    def from_decision_matrices(
        cls,
        x_pt: np.ndarray,
        u_pt: np.ndarray,
        grid_shape: tuple[int, int],
        catalog: FixtureCatalog,
    ) -> "Chromosome":
        active_rows = np.any(x_pt > 0, axis=1)
        t_flat = np.zeros(x_pt.shape[0], dtype=np.uint8)
        u_flat = np.zeros(x_pt.shape[0], dtype=np.float32)
        if np.any(active_rows):
            chosen_col = np.argmax(x_pt[active_rows], axis=1)
            t_flat[active_rows] = (chosen_col + 1).astype(np.uint8)
            u_flat[active_rows] = u_pt[active_rows, chosen_col].astype(np.float32)
        chrom = cls(
            t_grid=t_flat.reshape(grid_shape),
            u_grid=u_flat.reshape(grid_shape),
        )
        return chrom.enforce_consistency(catalog)

    @property
    def active_count(self) -> int:
        return int(np.count_nonzero(self.t_grid))


@dataclass(frozen=True)
class ConstraintReport:
    is_feasible: bool
    e_ok: bool
    cri_ok: bool
    cct_ok: bool
    emergency_ok: bool
    budget_ok: bool
    count_ok: bool
    dimming_ok: bool
    unlit_points: int
    e_violated_points: int
    cri_violated_points: int
    cct_violated_points: int
    emergency_violated_points: int
    k_e: float
    k_cri: float
    k_cct: float
    k_q: float
    k_bp: float


@dataclass(frozen=True)
class EvalResult:
    fitness: float
    objective: float
    c_inv: float
    c_energ: float
    c_nier: float
    penalty_total: float
    active_count: int
    constraints: ConstraintReport
    e_i: np.ndarray = field(repr=False)
    e_worst: np.ndarray = field(repr=False)
    cri_i: np.ndarray = field(repr=False)
    cct_i: np.ndarray = field(repr=False)


def create_default_instance() -> tuple[HallConfig, FixtureCatalog, EAParams]:
    zones = (
        ZoneSpec(0, "Montaz precyzyjny", 0.0, 16.0, 500.0, 550.0, 200.0, 90.0, 4200.0, 4800.0, 3.0),
        ZoneSpec(1, "Ciagi produkcyjne", 16.0, 32.0, 300.0, 350.0, 120.0, 80.0, 3800.0, 5000.0, 1.5),
        ZoneSpec(2, "Magazyn", 32.0, 40.0, 150.0, 200.0, 60.0, 70.0, 3000.0, 5500.0, 1.0),
    )
    hall = HallConfig(
        length=40.0,
        width=24.0,
        height=6.0,
        work_plane_height=0.8,
        radius=12.0,
        step_p=4.0,
        step_i=2.0,
        maintenance_factor=0.85,
        budget=36000.0,
        p_max=38,
        annual_hours=4000.0,
        energy_price=0.85,
        alpha=1.0,
        beta=3.0,
        gamma=0.02,
        zones=zones,
    )
    catalog = FixtureCatalog(
        names=(
            "Brak",
            "LED Magazyn 100W",
            "LED High-Bay 150W",
            "LED Precision 180W",
            "LED High-Power 240W",
        ),
        c_t=np.array([0.0, 450.0, 750.0, 1100.0, 1400.0], dtype=np.float32),
        p_t=np.array([0.0, 100.0, 150.0, 180.0, 240.0], dtype=np.float32),
        flux_t=np.array([0.0, 16000.0, 26000.0, 32000.0, 42000.0], dtype=np.float32),
        cri_t=np.array([0.0, 75.0, 84.0, 95.0, 88.0], dtype=np.float32),
        cct_t=np.array([0.0, 4000.0, 4500.0, 4500.0, 5000.0], dtype=np.float32),
        u_min_t=np.array([0.0, 0.20, 0.15, 0.10, 0.20], dtype=np.float32),
        beam_m_t=np.array([0.0, 1.2, 1.4, 1.4, 1.8], dtype=np.float32),
    )
    params = EAParams()
    return hall, catalog, params
