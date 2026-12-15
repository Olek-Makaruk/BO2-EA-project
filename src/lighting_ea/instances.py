from dataclasses import asdict, replace
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .engine import RunResult
from .evaluator import LightingEvaluator
from .photometry import build_photometry_model
from .schemas import (
    Chromosome,
    EAParams,
    EvalResult,
    FixtureCatalog,
    HallConfig,
    PhotometryModel,
    ZoneSpec,
    create_default_instance,
)


def create_small_exact_instance() -> tuple[HallConfig, FixtureCatalog, EAParams]:
    """Mala instancja (|P|=6, |I|=24, |T|=2) umozliwiajaca wyznaczenie optimum dokladnego."""
    zones = (
        ZoneSpec(0, "Montaz precyzyjny", 0.0, 6.0, 350.0, 420.0, 110.0, 88.0, 4200.0, 4800.0, 3.0),
        ZoneSpec(1, "Magazyn", 6.0, 12.0, 180.0, 230.0, 60.0, 75.0, 3500.0, 5000.0, 1.0),
    )
    hall = HallConfig(
        length=12.0,
        width=8.0,
        height=5.0,
        work_plane_height=0.8,
        radius=10.0,
        step_p=4.0,
        step_i=2.0,
        maintenance_factor=0.85,
        budget=5000.0,
        p_max=5,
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
            "LED Precision 180W",
        ),
        c_t=np.array([0.0, 450.0, 1100.0], dtype=np.float32),
        p_t=np.array([0.0, 100.0, 180.0], dtype=np.float32),
        flux_t=np.array([0.0, 16000.0, 32000.0], dtype=np.float32),
        cri_t=np.array([0.0, 75.0, 95.0], dtype=np.float32),
        cct_t=np.array([0.0, 4000.0, 4500.0], dtype=np.float32),
        u_min_t=np.array([0.0, 0.20, 0.10], dtype=np.float32),
        beam_m_t=np.array([0.0, 1.2, 1.4], dtype=np.float32),
    )
    params = EAParams(
        population_size=60,
        max_generations=200,
        stagnation_limit=40,
        lambda_e_0=2e6,
        lambda_cri_0=2e6,
        lambda_cct_0=2e6,
        lambda_q_0=2e6,
        lambda_bp_0=2e6,
    )
    return hall, catalog, params


def create_medium_hall_instance() -> tuple[HallConfig, FixtureCatalog, EAParams]:
    """Srednia hala (32x20 m, |P|=40, |I|=160, 3 strefy)."""
    _, catalog, params = create_default_instance()
    zones = (
        ZoneSpec(0, "Montaz precyzyjny", 0.0, 12.0, 500.0, 550.0, 200.0, 90.0, 4200.0, 4800.0, 3.0),
        ZoneSpec(1, "Ciagi produkcyjne", 12.0, 24.0, 300.0, 350.0, 120.0, 80.0, 3800.0, 5000.0, 1.5),
        ZoneSpec(2, "Magazyn", 24.0, 32.0, 150.0, 200.0, 60.0, 70.0, 3000.0, 5500.0, 1.0),
    )
    hall = HallConfig(
        length=32.0,
        width=20.0,
        height=6.0,
        work_plane_height=0.8,
        radius=12.0,
        step_p=4.0,
        step_i=2.0,
        maintenance_factor=0.85,
        budget=28000.0,
        p_max=28,
        annual_hours=4000.0,
        energy_price=0.85,
        alpha=1.0,
        beta=3.0,
        gamma=0.02,
        zones=zones,
    )
    return hall, catalog, params


def create_large_hall_instance() -> tuple[HallConfig, FixtureCatalog, EAParams]:
    """Duza hala produkcyjna (60x32 m, |P|=120, |I|=480, 4 strefy) do badan skalowalnosci."""
    _, catalog, params = create_default_instance()
    zones = (
        ZoneSpec(0, "Montaz precyzyjny", 0.0, 16.0, 500.0, 550.0, 200.0, 90.0, 4200.0, 4800.0, 3.0),
        ZoneSpec(1, "Kontrola jakosci", 16.0, 28.0, 450.0, 500.0, 180.0, 90.0, 4200.0, 4800.0, 2.5),
        ZoneSpec(2, "Ciagi produkcyjne", 28.0, 48.0, 300.0, 350.0, 120.0, 80.0, 3800.0, 5000.0, 1.5),
        ZoneSpec(3, "Magazyn", 48.0, 60.0, 150.0, 200.0, 60.0, 70.0, 3000.0, 5500.0, 1.0),
    )
    hall = HallConfig(
        length=60.0,
        width=32.0,
        height=6.0,
        work_plane_height=0.8,
        radius=12.0,
        step_p=4.0,
        step_i=2.0,
        maintenance_factor=0.85,
        budget=80000.0,
        p_max=78,
        annual_hours=4000.0,
        energy_price=0.85,
        alpha=1.0,
        beta=3.0,
        gamma=0.02,
        zones=zones,
    )
    large_params = replace(
        params,
        lambda_e_0=8e6,
        lambda_cri_0=8e6,
        lambda_cct_0=8e6,
        lambda_q_0=8e6,
        lambda_bp_0=8e6,
    )
    return hall, catalog, large_params


def create_tight_budget_instance() -> tuple[HallConfig, FixtureCatalog, EAParams]:
    """Przypadek brzegowy/ciasny: zaostrzony budzet i limit liczby opraw na hali bazowej."""
    hall, catalog, params = create_default_instance()
    tight_hall = replace(hall, budget=31500.0, p_max=34)
    return tight_hall, catalog, params


def create_infeasible_malicious_instance() -> tuple[HallConfig, FixtureCatalog, EAParams]:
    """Przypadek zlosliwy (sprzeczny): wymagane CRI=98 (> max CRI katalogu = 95) i zbyt niski budzet."""
    hall, catalog, params = create_default_instance()
    bad_zones = (
        replace(hall.zones[0], cri_min=98.0),
        hall.zones[1],
        hall.zones[2],
    )
    bad_hall = replace(hall, budget=10000.0, p_max=10, zones=bad_zones)
    return bad_hall, catalog, params


def create_weight_scenario(
    scenario: str,
) -> tuple[HallConfig, FixtureCatalog, EAParams]:
    hall, catalog, params = create_default_instance()
    if scenario == "economic":
        return replace(hall, alpha=1.0, beta=3.0, gamma=0.01), catalog, params
    if scenario == "balanced":
        return replace(hall, alpha=1.0, beta=3.0, gamma=0.02), catalog, params
    if scenario == "quality":
        return replace(hall, alpha=1.0, beta=1.0, gamma=0.10), catalog, params
    raise ValueError(f"Nieznany scenariusz wag: {scenario!r}")


def get_named_instance(name: str) -> tuple[HallConfig, FixtureCatalog, EAParams]:
    registry = {
        "default": create_default_instance,
        "small_exact": create_small_exact_instance,
        "medium": create_medium_hall_instance,
        "large": create_large_hall_instance,
        "tight": create_tight_budget_instance,
        "infeasible": create_infeasible_malicious_instance,
    }
    if name not in registry:
        raise ValueError(f"Nieznana instancja {name!r}. Dostepne: {sorted(registry)}")
    return registry[name]()


def solve_small_exact(
    hall: HallConfig,
    catalog: FixtureCatalog,
    photometry: PhotometryModel,
    params: EAParams,
) -> tuple[Chromosome | None, EvalResult | None, int]:
    """
    Dokladne przeszukanie kombinatoryczne typow opraw dla malej instancji (|P| <= 8)
    z dokladna wypukla optymalizacja kwadratowa (QP / SLSQP) ciaglego wektora mocy u_p
    dla kazdej potencjalnie dopuszczalnej konfiguracji typow.
    Dla ustalonego wektora typow t wszystkie ograniczenia (E, N-1, zlinearyzowane CRI i CCT)
    sa liniowe wzgledem u_p, a funkcja celu jest wypukla kwadratowo.
    """
    n_p = photometry.num_p
    if n_p > 8:
        raise ValueError("solve_small_exact przeznaczone jest dla malych instancji (|P| <= 8).")

    evaluator = LightingEvaluator(hall, catalog, photometry, params)
    a_dense_by_type = [a_t.toarray().astype(np.float64) for a_t in photometry.a_by_type]
    e_min = photometry.e_min.astype(np.float64)
    e_ref = photometry.e_ref.astype(np.float64)
    e_aw = photometry.e_aw.astype(np.float64)
    cri_min = photometry.cri_min.astype(np.float64)
    cct_min = photometry.cct_min.astype(np.float64)
    cct_max = photometry.cct_max.astype(np.float64)
    w_i = photometry.w_i.astype(np.float64)
    energy_factor = (hall.annual_hours * hall.energy_price) / 1000.0

    best_chrom: Chromosome | None = None
    best_eval: EvalResult | None = None
    checked = 0

    for t_tuple in itertools.product(range(catalog.num_types + 1), repeat=n_p):
        t_arr = np.array(t_tuple, dtype=np.uint8)
        active_idx = np.flatnonzero(t_arr > 0)
        k = int(active_idx.size)
        if k == 0 or k > hall.p_max:
            continue
        c_inv = float(np.sum(catalog.c_t[t_arr]))
        if c_inv > hall.budget + 1e-6:
            continue

        checked += 1
        # Szybki filtr gornego ograniczenia przy u = 1.0 (monotoncznosc E i E_worst wzgledem u)
        A = np.column_stack(
            [a_dense_by_type[int(t_arr[p]) - 1][:, int(p)] for p in active_idx]
        )
        e_max = A.sum(axis=1)
        if np.any(e_max < e_min - 1e-6):
            continue
        ew_max = e_max - np.max(A, axis=1)
        if np.any(ew_max < e_aw - 1e-6):
            continue

        # Budowa liniowego ukladu ograniczen G @ u >= h dla wypuklego podproblemu QP
        active_types = t_arr[active_idx]
        cri_vals = catalog.cri_t[active_types].astype(np.float64)
        cct_vals = catalog.cct_t[active_types].astype(np.float64)
        p_vals = catalog.p_t[active_types].astype(np.float64)
        u_mins = catalog.u_min_t[active_types].astype(np.float64)

        g_blocks = [A]
        h_blocks = [e_min]
        for j in range(k):
            a_fail = A.copy()
            a_fail[:, j] = 0.0
            g_blocks.append(a_fail)
            h_blocks.append(e_aw)
        g_blocks.append(A * (cri_vals[None, :] - cri_min[:, None]))
        h_blocks.append(np.zeros_like(e_min))
        g_blocks.append(A * (cct_vals[None, :] - cct_min[:, None]))
        h_blocks.append(np.zeros_like(e_min))
        g_blocks.append(A * (cct_max[:, None] - cct_vals[None, :]))
        h_blocks.append(np.zeros_like(e_min))

        G = np.vstack(g_blocks)
        h = np.concatenate(h_blocks)

        c_lin = hall.beta * energy_factor * p_vals
        base_const = hall.alpha * c_inv

        def qp_obj(u: np.ndarray) -> float:
            diff = A @ u - e_ref
            return float(base_const + c_lin @ u + hall.gamma * np.sum(w_i * diff * diff))

        def qp_jac(u: np.ndarray) -> np.ndarray:
            diff = A @ u - e_ref
            return c_lin + 2.0 * hall.gamma * (A.T @ (w_i * diff))

        bounds = [(float(u_mins[j]), 1.0) for j in range(k)]
        # Delikatny margines 1e-5 eliminuje bledy zaokraglen float32 na granicy ograniczen
        h_safe = h + 1e-5
        cons = {"type": "ineq", "fun": lambda u: G @ u - h_safe, "jac": lambda u: G}

        opt = minimize(
            qp_obj,
            x0=np.ones(k, dtype=np.float64),
            jac=qp_jac,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-9, "maxiter": 200},
        )

        candidates_u = [np.clip(opt.x, u_mins, 1.0), np.ones(k, dtype=np.float64)]
        for u_vec in candidates_u:
            u_flat = np.zeros(n_p, dtype=np.float32)
            u_flat[active_idx] = u_vec.astype(np.float32)
            cand = Chromosome(
                t_grid=t_arr.reshape(photometry.grid_shape_p),
                u_grid=u_flat.reshape(photometry.grid_shape_p),
            ).enforce_consistency(catalog)
            ev_cand = evaluator.evaluate(cand, generation=params.max_generations)
            if ev_cand.constraints.is_feasible:
                if best_eval is None or ev_cand.objective < best_eval.objective:
                    best_chrom = cand.copy()
                    best_eval = ev_cand

    return best_chrom, best_eval, checked


def summarize_zones(
    eval_result: EvalResult,
    hall: HallConfig,
    photometry: PhotometryModel,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for z in hall.zones:
        m = photometry.zone_id_i == z.zone_id
        if not np.any(m):
            continue
        e_z = eval_result.e_i[m]
        ew_z = eval_result.e_worst[m]
        cri_z = eval_result.cri_i[m]
        cct_z = eval_result.cct_i[m]
        rows.append(
            {
                "zone_id": z.zone_id,
                "name": z.name,
                "num_points": int(np.sum(m)),
                "e_min_req": z.e_min,
                "e_ref": z.e_ref,
                "e_min": float(np.min(e_z)),
                "e_mean": float(np.mean(e_z)),
                "e_max": float(np.max(e_z)),
                "uniformity_u0": float(np.min(e_z) / max(float(np.mean(e_z)), 1e-6)),
                "e_aw_req": z.e_aw,
                "e_worst_min": float(np.min(ew_z)),
                "cri_min_req": z.cri_min,
                "cri_min": float(np.min(cri_z)),
                "cri_mean": float(np.mean(cri_z)),
                "cct_range_req": [z.cct_min, z.cct_max],
                "cct_min": float(np.min(cct_z)),
                "cct_max": float(np.max(cct_z)),
                "e_violated": int(np.count_nonzero(e_z < z.e_min - 1e-6)),
                "ew_violated": int(np.count_nonzero(ew_z < z.e_aw - 1e-6)),
                "cri_violated": int(np.count_nonzero(cri_z < z.cri_min - 1e-6)),
                "cct_violated": int(
                    np.count_nonzero((cct_z < z.cct_min - 1e-6) | (cct_z > z.cct_max + 1e-6))
                ),
            }
        )
    return rows


def save_instance_json(
    path: str | Path,
    hall: HallConfig,
    catalog: FixtureCatalog,
    params: EAParams,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "hall": {
            **{k: v for k, v in asdict(hall).items() if k != "zones"},
            "zones": [asdict(z) for z in hall.zones],
        },
        "catalog": {
            "names": list(catalog.names),
            "c_t": catalog.c_t.tolist(),
            "p_t": catalog.p_t.tolist(),
            "flux_t": catalog.flux_t.tolist(),
            "cri_t": catalog.cri_t.tolist(),
            "cct_t": catalog.cct_t.tolist(),
            "u_min_t": catalog.u_min_t.tolist(),
            "beam_m_t": catalog.beam_m_t.tolist(),
        },
        "params": asdict(params),
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def load_instance_json(
    path: str | Path,
) -> tuple[HallConfig, FixtureCatalog, EAParams]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    h_raw = data["hall"]
    zones = tuple(ZoneSpec(**z) for z in h_raw["zones"])
    hall = HallConfig(
        **{k: v for k, v in h_raw.items() if k != "zones"},
        zones=zones,
    )
    c_raw = data["catalog"]
    catalog = FixtureCatalog(
        names=tuple(c_raw["names"]),
        c_t=np.array(c_raw["c_t"], dtype=np.float32),
        p_t=np.array(c_raw["p_t"], dtype=np.float32),
        flux_t=np.array(c_raw["flux_t"], dtype=np.float32),
        cri_t=np.array(c_raw["cri_t"], dtype=np.float32),
        cct_t=np.array(c_raw["cct_t"], dtype=np.float32),
        u_min_t=np.array(c_raw["u_min_t"], dtype=np.float32),
        beam_m_t=np.array(c_raw["beam_m_t"], dtype=np.float32),
    )
    params = EAParams(**data.get("params", {}))
    return hall, catalog, params


def _sanitize_floats(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_floats(v) for v in obj]
    return obj


def save_result_json(
    path: str | Path,
    result: RunResult,
    hall: HallConfig,
    catalog: FixtureCatalog,
    photometry: PhotometryModel,
    params: EAParams,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best = result.best_eval
    init = result.initial_best_eval
    type_counts = {
        catalog.names[t]: int(np.count_nonzero(result.best_chromosome.t_grid == t))
        for t in range(1, catalog.num_types + 1)
    }

    payload = {
        "params": asdict(params),
        "generations_run": result.generations_run,
        "stopped_early": result.stopped_early,
        "initial_best": {
            "is_feasible": init.constraints.is_feasible,
            "fitness": init.fitness,
            "objective": init.objective,
            "c_inv": init.c_inv,
            "c_energ": init.c_energ,
            "c_nier": init.c_nier,
            "active_count": init.active_count,
            "constraints": asdict(init.constraints),
        },
        "final_best": {
            "is_feasible": best.constraints.is_feasible,
            "fitness": best.fitness,
            "objective": best.objective,
            "c_inv": best.c_inv,
            "c_energ": best.c_energ,
            "c_nier": best.c_nier,
            "penalty_total": best.penalty_total,
            "active_count": best.active_count,
            "fixture_counts_by_type": type_counts,
            "constraints": asdict(best.constraints),
            "zones": summarize_zones(best, hall, photometry),
            "t_grid": result.best_chromosome.t_grid.tolist(),
            "u_grid": np.round(result.best_chromosome.u_grid, 4).tolist(),
        },
        "operator_stats": {
            **asdict(result.operator_stats),
            "offspring_feasible_rate": result.operator_stats.offspring_feasible_rate,
            "improved_vs_best_parent_rate": result.operator_stats.improved_vs_best_parent_rate,
            "improved_vs_mean_parent_rate": result.operator_stats.improved_vs_mean_parent_rate,
            "worsened_vs_mean_parent_rate": result.operator_stats.worsened_vs_mean_parent_rate,
            "mean_delta_vs_mean_parent": result.operator_stats.mean_delta_vs_mean_parent,
        },
        "timings": asdict(result.timings),
        "history": asdict(result.history),
    }
    out_path.write_text(
        json.dumps(_sanitize_floats(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path
