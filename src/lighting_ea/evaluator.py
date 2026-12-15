import numpy as np

from .schemas import (
    Chromosome,
    ConstraintReport,
    EAParams,
    EvalResult,
    FixtureCatalog,
    HallConfig,
    PhotometryModel,
)

MAX_DENSE_ELEMENTS = 12_000_000


class LightingEvaluator:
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
        self._energy_factor = (hall.annual_hours * hall.energy_price) / 1000.0

        dense_size = (catalog.num_types + 1) * photometry.num_p * photometry.num_i
        if dense_size <= MAX_DENSE_ELEMENTS:
            a_tpi = np.zeros((catalog.num_types + 1, photometry.num_p, photometry.num_i), dtype=np.float32)
            for t, a_t in enumerate(photometry.a_by_type, start=1):
                a_tpi[t] = a_t.toarray().T
            self._a_tpi: np.ndarray | None = a_tpi
            self._col_sums_tp: np.ndarray | None = np.maximum(a_tpi.sum(axis=2, dtype=np.float64), 1e-9)
        else:
            self._a_tpi = None
            self._col_sums_tp = None

        self._nonempty_rows = tuple(
            np.flatnonzero(np.diff(a_t.indptr) > 0) for a_t in photometry.a_by_type
        )
        self._row_starts = tuple(
            a_t.indptr[rows] for a_t, rows in zip(photometry.a_by_type, self._nonempty_rows)
        )

    def penalty_scale(self, generation: int) -> float:
        progress = min(max(generation, 0), self.params.max_generations) / max(self.params.max_generations, 1)
        return (1.0 + self.params.penalty_growth * progress) ** 2

    def compute_optical_fields(
        self, chromosome: Chromosome
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_flat = chromosome.t_grid.ravel()
        u_flat = chromosome.u_grid.ravel()
        n_i = self.photometry.num_i

        active_p = np.flatnonzero(t_flat > 0)
        if active_p.size == 0:
            zeros = np.zeros(n_i, dtype=np.float64)
            return zeros, zeros.copy(), zeros.copy(), zeros.copy()

        if self._a_tpi is not None:
            active_t = t_flat[active_p]
            active_u = u_flat[active_p].astype(np.float64)
            contrib = self._a_tpi[active_t, active_p].astype(np.float64) * active_u[:, None]
            e_i = contrib.sum(axis=0)
            max_single_contrib = contrib.max(axis=0)
            cri_num = self.catalog.cri_t[active_t].astype(np.float64) @ contrib
            cct_num = self.catalog.cct_t[active_t].astype(np.float64) @ contrib
        else:
            e_i = np.zeros(n_i, dtype=np.float64)
            cri_num = np.zeros(n_i, dtype=np.float64)
            cct_num = np.zeros(n_i, dtype=np.float64)
            max_single_contrib = np.zeros(n_i, dtype=np.float64)

            for t_raw in np.unique(t_flat[active_p]):
                t = int(t_raw)
                u_t = np.where(t_flat == t, u_flat, 0.0).astype(np.float64)
                a_t = self.photometry.a_by_type[t - 1]
                contrib_t = a_t.dot(u_t)
                e_i += contrib_t
                cri_num += contrib_t * float(self.catalog.cri_t[t])
                cct_num += contrib_t * float(self.catalog.cct_t[t])

                rows = self._nonempty_rows[t - 1]
                if rows.size > 0:
                    scaled_data = a_t.data * u_t[a_t.indices]
                    row_max = np.maximum.reduceat(scaled_data, self._row_starts[t - 1])
                    max_single_contrib[rows] = np.maximum(max_single_contrib[rows], row_max)

        lit = e_i > 1e-6
        cri_i = np.zeros(n_i, dtype=np.float64)
        cct_i = np.zeros(n_i, dtype=np.float64)
        cri_i[lit] = cri_num[lit] / e_i[lit]
        cct_i[lit] = cct_num[lit] / e_i[lit]
        e_worst = np.maximum(0.0, e_i - max_single_contrib)

        return e_i, e_worst, cri_i, cct_i

    def compute_objective(
        self, chromosome: Chromosome, e_i: np.ndarray
    ) -> tuple[float, float, float, float]:
        t_flat = chromosome.t_grid.ravel()
        u_flat = chromosome.u_grid.ravel()

        c_inv = float(np.sum(self.catalog.c_t[t_flat]))
        c_energ = float(self._energy_factor * np.sum(self.catalog.p_t[t_flat] * u_flat))
        c_nier = float(np.sum(self.photometry.w_i * ((e_i - self.photometry.e_ref) ** 2)))
        objective = (
            self.hall.alpha * c_inv
            + self.hall.beta * c_energ
            + self.hall.gamma * c_nier
        )
        return objective, c_inv, c_energ, c_nier

    def check_constraints(
        self,
        chromosome: Chromosome,
        e_i: np.ndarray,
        e_worst: np.ndarray,
        cri_i: np.ndarray,
        cct_i: np.ndarray,
        c_inv: float,
    ) -> ConstraintReport:
        t_flat = chromosome.t_grid.ravel()
        u_flat = chromosome.u_grid.ravel()
        active = t_flat > 0
        active_count = int(np.count_nonzero(active))

        dimming_inactive_ok = bool(np.all(u_flat[~active] == 0.0))
        if active_count > 0:
            u_mins = self.catalog.u_min_t[t_flat[active]]
            dimming_active_ok = bool(
                np.all((u_flat[active] >= u_mins - 1e-6) & (u_flat[active] <= 1.0 + 1e-6))
            )
        else:
            dimming_active_ok = True
        dimming_ok = dimming_inactive_ok and dimming_active_ok

        lit = e_i > 1e-6
        unlit_points = int(np.count_nonzero(~lit))

        e_def = np.maximum(0.0, self.photometry.e_min - e_i)
        cri_def = np.maximum(0.0, self.photometry.cri_min - cri_i)
        cct_low = np.maximum(0.0, self.photometry.cct_min - cct_i)
        cct_high = np.maximum(0.0, cct_i - self.photometry.cct_max)
        cct_def = cct_low + cct_high
        q_def = np.maximum(0.0, self.photometry.e_aw - e_worst)

        k_e = float(np.sum((e_def / self.photometry.e_min) ** 2))
        k_cri = float(np.sum((cri_def / 100.0) ** 2))
        k_cct = float(np.sum((cct_def / 1000.0) ** 2))
        k_q = float(np.sum((q_def / self.photometry.e_aw) ** 2))

        budget_excess = max(0.0, c_inv - self.hall.budget) / max(self.hall.budget, 1.0)
        count_excess = max(0.0, active_count - self.hall.p_max) / max(self.hall.p_max, 1)
        k_bp = float(budget_excess ** 2 + count_excess ** 2)

        e_viol = int(np.count_nonzero(e_def > 1e-6))
        cri_viol = int(np.count_nonzero(cri_def > 1e-6))
        cct_viol = int(np.count_nonzero(cct_def > 1e-6))
        q_viol = int(np.count_nonzero(q_def > 1e-6))

        e_ok = e_viol == 0
        cri_ok = cri_viol == 0
        cct_ok = cct_viol == 0
        emergency_ok = q_viol == 0
        budget_ok = c_inv <= self.hall.budget + 1e-6
        count_ok = active_count <= self.hall.p_max

        is_feasible = all((e_ok, cri_ok, cct_ok, emergency_ok, budget_ok, count_ok, dimming_ok))

        return ConstraintReport(
            is_feasible=is_feasible,
            e_ok=e_ok,
            cri_ok=cri_ok,
            cct_ok=cct_ok,
            emergency_ok=emergency_ok,
            budget_ok=budget_ok,
            count_ok=count_ok,
            dimming_ok=dimming_ok,
            unlit_points=unlit_points,
            e_violated_points=e_viol,
            cri_violated_points=cri_viol,
            cct_violated_points=cct_viol,
            emergency_violated_points=q_viol,
            k_e=k_e,
            k_cri=k_cri,
            k_cct=k_cct,
            k_q=k_q,
            k_bp=k_bp,
        )

    def _raw_penalty(self, constraints: ConstraintReport) -> float:
        return (
            self.params.lambda_e_0 * constraints.k_e
            + self.params.lambda_cri_0 * constraints.k_cri
            + self.params.lambda_cct_0 * constraints.k_cct
            + self.params.lambda_q_0 * constraints.k_q
            + self.params.lambda_bp_0 * constraints.k_bp
        )

    def rescore(self, result: EvalResult, generation: int) -> EvalResult:
        penalty_total = self.penalty_scale(generation) * self._raw_penalty(result.constraints)
        return EvalResult(
            fitness=result.objective + penalty_total,
            objective=result.objective,
            c_inv=result.c_inv,
            c_energ=result.c_energ,
            c_nier=result.c_nier,
            penalty_total=penalty_total,
            active_count=result.active_count,
            constraints=result.constraints,
            e_i=result.e_i,
            e_worst=result.e_worst,
            cri_i=result.cri_i,
            cct_i=result.cct_i,
        )

    def evaluate(self, chromosome: Chromosome, generation: int = 0) -> EvalResult:
        e_i, e_worst, cri_i, cct_i = self.compute_optical_fields(chromosome)
        objective, c_inv, c_energ, c_nier = self.compute_objective(chromosome, e_i)
        constraints = self.check_constraints(chromosome, e_i, e_worst, cri_i, cct_i, c_inv)

        penalty_total = self.penalty_scale(generation) * self._raw_penalty(constraints)
        fitness = objective + penalty_total

        return EvalResult(
            fitness=fitness,
            objective=objective,
            c_inv=c_inv,
            c_energ=c_energ,
            c_nier=c_nier,
            penalty_total=penalty_total,
            active_count=chromosome.active_count,
            constraints=constraints,
            e_i=e_i,
            e_worst=e_worst,
            cri_i=cri_i,
            cct_i=cct_i,
        )
