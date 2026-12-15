import csv
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from .catalog import (
    _catalog_from_records,
    catalog_to_records,
    create_compact_catalog,
    create_extended_catalog,
)
from .engine import RunHistory, RunResult
from .schemas import EAParams, FixtureCatalog, HallConfig, ZoneSpec, create_default_instance

PRESET_NAMES = (
    "default",
    "small",
    "large",
    "irregular_2d",
    "adversarial_tight_budget",
    "adversarial_high_cri",
    "known_optimum",
)


def _hall_to_dict(hall: HallConfig) -> dict:
    return {
        "length": hall.length,
        "width": hall.width,
        "height": hall.height,
        "work_plane_height": hall.work_plane_height,
        "radius": hall.radius,
        "step_p": hall.step_p,
        "step_i": hall.step_i,
        "maintenance_factor": hall.maintenance_factor,
        "budget": hall.budget,
        "p_max": hall.p_max,
        "annual_hours": hall.annual_hours,
        "energy_price": hall.energy_price,
        "alpha": hall.alpha,
        "beta": hall.beta,
        "gamma": hall.gamma,
        "zones": [asdict(z) for z in hall.zones],
        "zone_grid_p": [list(row) for row in hall.zone_grid_p] if hall.zone_grid_p is not None else None,
    }


def _hall_from_dict(data: dict) -> HallConfig:
    zones = tuple(ZoneSpec(**z) for z in data["zones"])
    zg = data.get("zone_grid_p")
    zone_grid_p = tuple(tuple(int(v) for v in row) for row in zg) if zg is not None else None
    return HallConfig(
        length=float(data["length"]),
        width=float(data["width"]),
        height=float(data["height"]),
        work_plane_height=float(data["work_plane_height"]),
        radius=float(data["radius"]),
        step_p=float(data["step_p"]),
        step_i=float(data["step_i"]),
        maintenance_factor=float(data["maintenance_factor"]),
        budget=float(data["budget"]),
        p_max=int(data["p_max"]),
        annual_hours=float(data["annual_hours"]),
        energy_price=float(data["energy_price"]),
        alpha=float(data["alpha"]),
        beta=float(data["beta"]),
        gamma=float(data["gamma"]),
        zones=zones,
        zone_grid_p=zone_grid_p,
    )


def _params_from_dict(data: dict) -> EAParams:
    kwargs = dict(data)
    if "mutation_weights" in kwargs and kwargs["mutation_weights"] is not None:
        kwargs["mutation_weights"] = tuple(float(w) for w in kwargs["mutation_weights"])
    return EAParams(**kwargs)


def save_instance(
    path: str | Path,
    hall: HallConfig,
    catalog: FixtureCatalog,
    params: EAParams,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "hall": _hall_to_dict(hall),
        "catalog": catalog_to_records(catalog),
        "params": asdict(params),
    }
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def load_instance(path: str | Path) -> tuple[HallConfig, FixtureCatalog, EAParams]:
    with Path(path).open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    hall = _hall_from_dict(payload["hall"])
    catalog = _catalog_from_records(payload["catalog"])
    params = _params_from_dict(payload["params"])
    return hall, catalog, params


def save_run_result(
    path: str | Path,
    result: RunResult,
    hall: HallConfig,
    catalog: FixtureCatalog,
    params: EAParams,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    best = result.best_eval
    init_best = result.initial_best_eval
    payload = {
        "generations_run": result.generations_run,
        "stopped_early": result.stopped_early,
        "initial_best": {
            "fitness": init_best.fitness,
            "objective": init_best.objective,
            "is_feasible": init_best.constraints.is_feasible,
            "c_inv": init_best.c_inv,
            "c_energ": init_best.c_energ,
            "c_nier": init_best.c_nier,
            "active_count": init_best.active_count,
        },
        "best": {
            "fitness": best.fitness,
            "objective": best.objective,
            "c_inv": best.c_inv,
            "c_energ": best.c_energ,
            "c_nier": best.c_nier,
            "penalty_total": best.penalty_total,
            "active_count": best.active_count,
            "constraints": asdict(best.constraints),
            "t_grid": result.best_chromosome.t_grid.tolist(),
            "u_grid": np.round(result.best_chromosome.u_grid, 4).tolist(),
        },
        "stats": asdict(result.stats),
        "history": asdict(result.history),
        "hall": _hall_to_dict(hall),
        "params": asdict(params),
        "catalog_size": catalog.num_types,
    }
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def export_history_csv(path: str | Path, history: RunHistory) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "generation",
        "best_fitness",
        "mean_fitness",
        "worst_fitness",
        "best_feasible_objective",
        "feasible_ratio",
        "best_c_inv",
        "best_c_energ",
        "best_c_nier",
        "diversity",
        "unique_ratio",
        "sigma",
        "p_m",
    ]
    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(fields)
        for idx in range(len(history.best_fitness)):
            writer.writerow(
                [
                    idx,
                    history.best_fitness[idx],
                    history.mean_fitness[idx],
                    history.worst_fitness[idx],
                    history.best_feasible_objective[idx],
                    history.feasible_ratio[idx],
                    history.best_c_inv[idx],
                    history.best_c_energ[idx],
                    history.best_c_nier[idx],
                    history.diversity[idx],
                    history.unique_ratio[idx],
                    history.sigma_history[idx],
                    history.p_m_history[idx],
                ]
            )


def generate_test_instance(
    preset: str = "default",
    extended_catalog: bool = True,
) -> tuple[HallConfig, FixtureCatalog, EAParams]:
    catalog = create_extended_catalog() if extended_catalog else create_compact_catalog()

    if preset == "default":
        return create_default_instance(extended_catalog=extended_catalog)

    if preset == "small":
        zones = (
            ZoneSpec(0, "Montaz precyzyjny", 0.0, 12.0, 450.0, 500.0, 180.0, 90.0, 4200.0, 4800.0, 2.5),
            ZoneSpec(1, "Magazyn", 12.0, 20.0, 180.0, 220.0, 70.0, 75.0, 3500.0, 5200.0, 1.0),
        )
        hall = HallConfig(
            length=20.0,
            width=16.0,
            height=5.5,
            work_plane_height=0.8,
            radius=10.0,
            step_p=4.0,
            step_i=2.0,
            maintenance_factor=0.85,
            budget=18000.0,
            p_max=16,
            annual_hours=4000.0,
            energy_price=0.85,
            alpha=1.0,
            beta=3.0,
            gamma=0.02,
            zones=zones,
        )
        return hall, catalog, EAParams(population_size=80, max_generations=300)

    if preset == "large":
        zones = (
            ZoneSpec(0, "Kontrola jakosci", 0.0, 16.0, 550.0, 600.0, 220.0, 92.0, 4300.0, 4800.0, 3.5),
            ZoneSpec(1, "Montaz precyzyjny", 16.0, 32.0, 450.0, 500.0, 180.0, 88.0, 4000.0, 4800.0, 2.5),
            ZoneSpec(2, "Ciagi produkcyjne", 32.0, 48.0, 300.0, 350.0, 120.0, 80.0, 3800.0, 5000.0, 1.5),
            ZoneSpec(3, "Magazyn wysoki", 48.0, 60.0, 150.0, 200.0, 60.0, 70.0, 3000.0, 5500.0, 1.0),
        )
        hall = HallConfig(
            length=60.0,
            width=36.0,
            height=7.0,
            work_plane_height=0.8,
            radius=14.0,
            step_p=4.0,
            step_i=3.0,
            maintenance_factor=0.85,
            budget=82000.0,
            p_max=85,
            annual_hours=4000.0,
            energy_price=0.85,
            alpha=1.0,
            beta=3.0,
            gamma=0.02,
            zones=zones,
        )
        return hall, catalog, EAParams(population_size=120, max_generations=500)

    if preset == "irregular_2d":
        zones = (
            ZoneSpec(0, "Wyspa montazowa", 0.0, 40.0, 500.0, 550.0, 200.0, 90.0, 4200.0, 4800.0, 3.0),
            ZoneSpec(1, "Ciag komunikacyjny", 0.0, 40.0, 300.0, 350.0, 120.0, 80.0, 3800.0, 5000.0, 1.5),
            ZoneSpec(2, "Strefa buforowa", 0.0, 40.0, 150.0, 200.0, 60.0, 70.0, 3000.0, 5500.0, 1.0),
        )
        grid = [
            [2, 2, 1, 1, 1, 1, 1, 1, 2, 2],
            [2, 0, 0, 0, 1, 1, 0, 0, 0, 2],
            [1, 0, 0, 0, 1, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1, 1, 0, 0, 0, 1],
            [2, 1, 1, 1, 1, 1, 1, 1, 1, 2],
            [2, 2, 2, 2, 1, 1, 2, 2, 2, 2],
        ]
        hall = HallConfig(
            length=40.0,
            width=24.0,
            height=6.0,
            work_plane_height=0.8,
            radius=12.0,
            step_p=4.0,
            step_i=2.0,
            maintenance_factor=0.85,
            budget=38000.0,
            p_max=40,
            annual_hours=4000.0,
            energy_price=0.85,
            alpha=1.0,
            beta=3.0,
            gamma=0.02,
            zones=zones,
            zone_grid_p=tuple(tuple(row) for row in grid),
        )
        return hall, catalog, EAParams()

    if preset == "adversarial_tight_budget":
        base_hall, _, _ = create_default_instance(extended_catalog=extended_catalog)
        hall = HallConfig(
            length=base_hall.length,
            width=base_hall.width,
            height=base_hall.height,
            work_plane_height=base_hall.work_plane_height,
            radius=base_hall.radius,
            step_p=base_hall.step_p,
            step_i=base_hall.step_i,
            maintenance_factor=base_hall.maintenance_factor,
            budget=16000.0,
            p_max=22,
            annual_hours=base_hall.annual_hours,
            energy_price=base_hall.energy_price,
            alpha=base_hall.alpha,
            beta=base_hall.beta,
            gamma=base_hall.gamma,
            zones=base_hall.zones,
        )
        return hall, catalog, EAParams()

    if preset == "adversarial_high_cri":
        zones = (
            ZoneSpec(0, "Laboratorium metrologiczne", 0.0, 24.0, 550.0, 600.0, 220.0, 94.0, 4400.0, 4700.0, 3.5),
            ZoneSpec(1, "Kontrola barw", 24.0, 32.0, 400.0, 450.0, 160.0, 92.0, 4300.0, 4700.0, 2.5),
        )
        hall = HallConfig(
            length=32.0,
            width=20.0,
            height=5.8,
            work_plane_height=0.8,
            radius=11.0,
            step_p=4.0,
            step_i=2.0,
            maintenance_factor=0.85,
            budget=38000.0,
            p_max=32,
            annual_hours=4000.0,
            energy_price=0.85,
            alpha=1.0,
            beta=3.0,
            gamma=0.02,
            zones=zones,
        )
        return hall, catalog, EAParams()

    if preset == "known_optimum":
        zones = (
            ZoneSpec(0, "Strefa jednorodna", 0.0, 12.0, 250.0, 300.0, 80.0, 80.0, 3800.0, 4800.0, 1.0),
        )
        hall = HallConfig(
            length=12.0,
            width=12.0,
            height=5.0,
            work_plane_height=0.8,
            radius=10.0,
            step_p=4.0,
            step_i=2.0,
            maintenance_factor=0.85,
            budget=12000.0,
            p_max=9,
            annual_hours=4000.0,
            energy_price=0.85,
            alpha=1.0,
            beta=3.0,
            gamma=0.02,
            zones=zones,
        )
        return hall, catalog, EAParams(population_size=60, max_generations=150)

    raise ValueError(f"Nieznany preset instancji: {preset}")
