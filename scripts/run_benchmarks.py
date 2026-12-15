#!/usr/bin/env python3
"""
Kompleksowy zestaw eksperymentow obliczeniowych dla Algorytmu Ewolucyjnego
optymalizacji rozmieszczenia opraw oswietleniowych (BO2, AGH).

Uruchamia 7 eksperymentow (rownolegle po ziarnach losowych), eksportuje:
  - instancje testowe JSON do data/instances/
  - surowe i zagregowane wyniki do results/benchmarks_summary.json i results/benchmarks_runs.csv
  - komplet wykresow do report/figures/
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

# Zapobiega rywalizacji watkow BLAS/OpenMP przy rownoleglym uruchamianiu procesow roboczych
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lighting_ea import (
    EvolutionaryEngine,
    build_photometry_model,
    create_default_instance,
    create_weight_scenario,
    get_named_instance,
    save_instance_json,
    save_result_json,
    solve_small_exact,
    summarize_zones,
)
from lighting_ea.viz import (
    plot_boxplot_comparison,
    plot_convergence,
    plot_hall_heatmaps,
    plot_initial_vs_final,
    plot_operator_and_timing_stats,
    plot_penalty_calibration,
    plot_population_diagnostics,
    plot_scalability,
    plot_weight_pareto,
)


def _run_job(job: dict[str, Any]) -> dict[str, Any]:
    instance_name = job["instance"]
    weight_scenario = job.get("weight_scenario")
    if weight_scenario is not None:
        hall, catalog, params = create_weight_scenario(weight_scenario)
    else:
        hall, catalog, params = get_named_instance(instance_name)

    param_overrides = job.get("param_overrides", {})
    params = replace(params, **param_overrides)

    photometry = build_photometry_model(hall, catalog)
    engine = EvolutionaryEngine(hall, catalog, photometry, params)
    res = engine.run()
    b = res.best_eval
    c = b.constraints
    ops = res.operator_stats
    tm = res.timings

    return {
        "exp": job["exp"],
        "group": job["group"],
        "instance": instance_name,
        "seed": params.seed,
        "num_p": photometry.num_p,
        "num_i": photometry.num_i,
        "is_feasible": c.is_feasible,
        "fitness": b.fitness,
        "objective": b.objective,
        "c_inv": b.c_inv,
        "c_energ": b.c_energ,
        "c_nier": b.c_nier,
        "active_count": b.active_count,
        "e_violated": c.e_violated_points,
        "cri_violated": c.cri_violated_points,
        "cct_violated": c.cct_violated_points,
        "q_violated": c.emergency_violated_points,
        "total_violated": (
            c.e_violated_points
            + c.cri_violated_points
            + c.cct_violated_points
            + c.emergency_violated_points
        ),
        "generations_run": res.generations_run,
        "stopped_early": res.stopped_early,
        "time_sec": tm.total_sec,
        "eval_sec": tm.evaluation_sec,
        "repair_sec": tm.repair_sec,
        "mut_sec": tm.mutation_sec,
        "cross_sec": tm.crossover_sec,
        "memory_kb": tm.estimated_memory_kb,
        "diversity_init": res.history.diversity_hamming[0],
        "diversity_end": res.history.diversity_hamming[-1],
        "final_feasible_ratio": res.history.feasible_ratio[-1],
        "offspring_feasible_rate": ops.offspring_feasible_rate,
        "improved_vs_mean_rate": ops.improved_vs_mean_parent_rate,
        "improved_vs_best_rate": ops.improved_vs_best_parent_rate,
        "repair_triggered": ops.repair_triggered,
        "restarts_triggered": ops.restarts_triggered,
    }


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    feas_recs = [r for r in records if r["is_feasible"]]
    feas_objs = [r["objective"] for r in feas_recs]
    fits = [r["fitness"] for r in records]

    def _stats(vals: list[float]) -> dict[str, float | None]:
        if not vals:
            return {"mean": None, "median": None, "std": None, "min": None, "max": None}
        arr = np.array(vals, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    obj_stats = _stats(feas_objs)
    fit_stats = _stats(fits)
    ref_recs = feas_recs if feas_recs else records

    return {
        "n_runs": n,
        "n_feasible": len(feas_recs),
        "feasible_rate": len(feas_recs) / max(n, 1),
        "feasible_objective": obj_stats,
        "fitness": fit_stats,
        "mean_c_inv": float(np.mean([r["c_inv"] for r in ref_recs])),
        "mean_c_energ": float(np.mean([r["c_energ"] for r in ref_recs])),
        "mean_c_nier": float(np.mean([r["c_nier"] for r in ref_recs])),
        "mean_active_count": float(np.mean([r["active_count"] for r in ref_recs])),
        "mean_total_violated_points": float(np.mean([r["total_violated"] for r in records])),
        "mean_generations": float(np.mean([r["generations_run"] for r in records])),
        "mean_time_sec": float(np.mean([r["time_sec"] for r in records])),
        "ms_per_gen": float(
            np.mean([1000.0 * r["time_sec"] / max(r["generations_run"], 1) for r in records])
        ),
        "memory_kb": float(np.mean([r["memory_kb"] for r in records])),
        "mean_diversity_end": float(np.mean([r["diversity_end"] for r in records])),
        "mean_offspring_feasible_rate": float(
            np.mean([r["offspring_feasible_rate"] for r in records])
        ),
        "mean_improved_vs_mean_rate": float(
            np.mean([r["improved_vs_mean_rate"] for r in records])
        ),
    }


def export_instances() -> None:
    inst_dir = ROOT / "data" / "instances"
    for name in ["small_exact", "medium", "default", "large", "tight", "infeasible"]:
        h, c, p = get_named_instance(name)
        save_instance_json(inst_dir / f"{name}.json", h, c, p)
    for w_name in ["economic", "quality"]:
        h, c, p = create_weight_scenario(w_name)
        save_instance_json(inst_dir / f"default_{w_name}.json", h, c, p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Uruchamia komplet eksperymentow BO2 AE.")
    parser.add_argument("--seeds", type=int, default=15, help="Liczba powtorzen w glownych testach.")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(16, (os.cpu_count() or 4) - 2)),
        help="Liczba rownoleglych procesow roboczych.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    fig_dir = ROOT / "report" / "figures"
    res_dir = ROOT / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Eksport instancji testowych JSON do data/instances/...")
    export_instances()

    print("[2/5] Uruchomienie referencyjnych symulacji pojedynczych i generacja map 2D...")
    # A) Referencyjny przebieg dla instancji bazowej z rekomendowanym turniejem Deba (seed=42)
    hall_def, cat_def, params_def = create_default_instance()
    pm_def = build_photometry_model(hall_def, cat_def)
    params_showcase = replace(params_def, selection_method="deb_tournament", seed=42)
    showcase_res = EvolutionaryEngine(hall_def, cat_def, pm_def, params_showcase).run()
    save_result_json(
        res_dir / "showcase_default_deb.json",
        showcase_res,
        hall_def,
        cat_def,
        pm_def,
        params_showcase,
    )
    plot_convergence(
        showcase_res,
        hall_def,
        fig_dir / "fig01_convergence.png",
        title="Przebieg zbieżności AE — instancja bazowa (40×24 m, selekcja Deba, seed=42)",
    )
    plot_population_diagnostics(
        showcase_res,
        fig_dir / "fig02_population_diagnostics.png",
        title="Dynamika populacji i adaptacja parametrów AE (instancja bazowa, seed=42)",
    )
    plot_hall_heatmaps(
        showcase_res.best_chromosome,
        showcase_res.best_eval,
        hall_def,
        cat_def,
        pm_def,
        fig_dir / "fig03_hall_heatmaps.png",
        title="Mapy fotometryczne 2D — instancja bazowa (selekcja Deba)",
    )
    plot_initial_vs_final(
        showcase_res,
        hall_def,
        cat_def,
        pm_def,
        fig_dir / "fig04_initial_vs_final.png",
        title="Rozwiązanie startowe (epoka 0) vs końcowe po optymalizacji AE",
    )
    plot_operator_and_timing_stats(
        showcase_res,
        fig_dir / "fig05_operator_timing.png",
        title="Profil czasowy i efektywność reprodukcji AE (instancja bazowa)",
    )

    # B) Rozwiazanie dokladne dla malej instancji small_exact
    hall_sm, cat_sm, params_sm = get_named_instance("small_exact")
    pm_sm = build_photometry_model(hall_sm, cat_sm)
    t_ex0 = time.perf_counter()
    exact_chrom, exact_eval, exact_checked = solve_small_exact(hall_sm, cat_sm, pm_sm, params_sm)
    exact_time = time.perf_counter() - t_ex0
    assert exact_chrom is not None and exact_eval is not None

    # C) Scenariusz jakosciowy + przypadek zlosliwy (mapy 2D do raportu)
    hall_qual, cat_qual, params_qual = create_weight_scenario("quality")
    pm_qual = build_photometry_model(hall_qual, cat_qual)
    qual_res = EvolutionaryEngine(
        hall_qual, cat_qual, pm_qual, replace(params_qual, selection_method="deb_tournament", seed=42)
    ).run()
    plot_hall_heatmaps(
        qual_res.best_chromosome,
        qual_res.best_eval,
        hall_qual,
        cat_qual,
        pm_qual,
        fig_dir / "fig11_exp6_quality_heatmaps.png",
        title="Mapy fotometryczne 2D — scenariusz jakościowy (α=1, β=1, γ=0,10)",
    )

    hall_inf, cat_inf, params_inf = get_named_instance("infeasible")
    pm_inf = build_photometry_model(hall_inf, cat_inf)
    inf_res = EvolutionaryEngine(hall_inf, cat_inf, pm_inf, replace(params_inf, seed=42)).run()
    plot_hall_heatmaps(
        inf_res.best_chromosome,
        inf_res.best_eval,
        hall_inf,
        cat_inf,
        pm_inf,
        fig_dir / "fig13_exp7_infeasible_heatmaps.png",
        title="Przypadek złośliwy (sprzeczne normy CRI=98, budżet 10 tys. PLN)",
    )

    # Przygotowanie listy zadan rownoleglych dla eksperymentow 1-7
    seeds_main = [100 + i for i in range(args.seeds)]
    seeds_med = [200 + i for i in range(min(10, args.seeds))]
    seeds_scale = [300 + i for i in range(5)]

    jobs: list[dict[str, Any]] = []

    # EXP 1: Mala instancja (Exact vs AE)
    for s in seeds_main:
        jobs.append(
            {
                "exp": "exp1_small_exact",
                "group": "AE (turniej)",
                "instance": "small_exact",
                "param_overrides": {"seed": s, "selection_method": "tournament"},
            }
        )
        jobs.append(
            {
                "exp": "exp1_small_exact",
                "group": "AE (Deb)",
                "instance": "small_exact",
                "param_overrides": {"seed": s, "selection_method": "deb_tournament"},
            }
        )

    # EXP 2: Kalibracja wspolczynnika kary lambda_0
    for lam in [5e4, 5e5, 2e6, 5e6, 1e7]:
        for s in seeds_med:
            jobs.append(
                {
                    "exp": "exp2_penalty",
                    "group": f"lam={lam:.0e}",
                    "instance": "default",
                    "param_overrides": {
                        "seed": s,
                        "selection_method": "tournament",
                        "lambda_e_0": lam,
                        "lambda_cri_0": lam,
                        "lambda_cct_0": lam,
                        "lambda_q_0": lam,
                        "lambda_bp_0": max(lam, 1e5),
                    },
                }
            )

    # EXP 4: Inicjalizacja populacji (0%, 30%, 60%) przy bazowym turnieju i turnieju Deba
    for hr, label in [(0.0, "Losowa (0%)"), (0.30, "Hybrydowa (30%)"), (0.60, "Heurystyczna (60%)")]:
        for s in seeds_main:
            jobs.append(
                {
                    "exp": "exp4_init",
                    "group": label,
                    "instance": "default",
                    "param_overrides": {
                        "seed": s,
                        "selection_method": "deb_tournament",
                        "heuristic_ratio": hr,
                    },
                }
            )

    # EXP 3 & EXP 5: Porownanie wariantow mechanizmow AE (15 powtorzen)
    mech_configs = [
        ("Turniej (kara)", {"selection_method": "tournament", "crossover_method": "spatial_2d", "use_repair": True}),
        ("Turniej Deba", {"selection_method": "deb_tournament", "crossover_method": "spatial_2d", "use_repair": True}),
        ("Selekcja rangowa", {"selection_method": "rank", "crossover_method": "spatial_2d", "use_repair": True}),
        ("Krzyż. jednorodne", {"selection_method": "deb_tournament", "crossover_method": "uniform", "use_repair": True}),
        ("Bez naprawy", {"selection_method": "deb_tournament", "crossover_method": "spatial_2d", "use_repair": False}),
        (
            "Deb + restart",
            {
                "selection_method": "deb_tournament",
                "crossover_method": "spatial_2d",
                "use_repair": True,
                "restart_stagnation": 25,
                "restart_fraction": 0.50,
            },
        ),
    ]
    for label, ov in mech_configs:
        for s in seeds_main:
            jobs.append(
                {
                    "exp": "exp5_mechanisms",
                    "group": label,
                    "instance": "default",
                    "param_overrides": {"seed": s, **ov},
                }
            )

    # EXP 6: Analiza wrazliwosci wag funkcji celu
    for scen, label in [
        ("economic", "Ekonomiczny (γ=0.01)"),
        ("balanced", "Zrównoważony (γ=0.02)"),
        ("quality", "Jakościowy (γ=0.10)"),
    ]:
        for s in seeds_med:
            jobs.append(
                {
                    "exp": "exp6_weights",
                    "group": label,
                    "instance": "default",
                    "weight_scenario": scen,
                    "param_overrides": {"seed": s, "selection_method": "deb_tournament"},
                }
            )

    # EXP 7: Skalowalnosc i przypadki skrajne / zlosliwe
    for inst_name in ["small_exact", "medium", "default", "large", "tight", "infeasible"]:
        for s in seeds_scale:
            jobs.append(
                {
                    "exp": "exp7_scalability",
                    "group": inst_name,
                    "instance": inst_name,
                    "param_overrides": {
                        "seed": s,
                        "selection_method": "deb_tournament",
                        "population_size": 100,
                    },
                }
            )

    print(f"[3/5] Uruchamianie {len(jobs)} symulacji AE na {args.workers} rdzeniach CPU...")
    all_records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, rec in enumerate(pool.map(_run_job, jobs), start=1):
            all_records.append(rec)
            if idx % 40 == 0 or idx == len(jobs):
                print(f"      Ukonczono {idx}/{len(jobs)} uruchomien ({time.perf_counter()-t_start:.1f} s)")

    print("[4/5] Agregacja wynikow i zapis tabel (CSV / JSON)...")
    # Zapis surowych uruchomien do CSV
    csv_path = res_dir / "benchmarks_runs.csv"
    fieldnames = list(all_records[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    def by_exp(exp_name: str) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in all_records:
            if r["exp"] == exp_name:
                grouped.setdefault(r["group"], []).append(r)
        return grouped

    summary: dict[str, Any] = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "total_jobs": len(jobs),
            "wall_clock_sec": round(time.perf_counter() - t_start, 2),
        },
        "showcase_default_deb": {
            "seed": 42,
            "generations_run": showcase_res.generations_run,
            "stopped_early": showcase_res.stopped_early,
            "initial_objective": showcase_res.initial_best_eval.objective,
            "initial_fitness": showcase_res.initial_best_eval.fitness,
            "initial_feasible": showcase_res.initial_best_eval.constraints.is_feasible,
            "final_objective": showcase_res.best_eval.objective,
            "final_feasible": showcase_res.best_eval.constraints.is_feasible,
            "c_inv": showcase_res.best_eval.c_inv,
            "c_energ": showcase_res.best_eval.c_energ,
            "c_nier": showcase_res.best_eval.c_nier,
            "active_count": showcase_res.best_eval.active_count,
            "zones": summarize_zones(showcase_res.best_eval, hall_def, pm_def),
            "fixture_counts": {
                cat_def.names[t]: int(np.count_nonzero(showcase_res.best_chromosome.t_grid == t))
                for t in range(1, cat_def.num_types + 1)
            },
            "timings": {
                "total_sec": showcase_res.timings.total_sec,
                "evaluation_sec": showcase_res.timings.evaluation_sec,
                "mutation_sec": showcase_res.timings.mutation_sec,
                "repair_sec": showcase_res.timings.repair_sec,
                "crossover_sec": showcase_res.timings.crossover_sec,
                "selection_sec": showcase_res.timings.selection_sec,
                "diagnostics_sec": showcase_res.timings.diagnostics_sec,
                "init_sec": showcase_res.timings.init_sec,
                "memory_kb": showcase_res.timings.estimated_memory_kb,
            },
            "operator_stats": {
                "offspring_evaluated": showcase_res.operator_stats.offspring_evaluated,
                "offspring_feasible_rate": showcase_res.operator_stats.offspring_feasible_rate,
                "improved_vs_mean_rate": showcase_res.operator_stats.improved_vs_mean_parent_rate,
                "improved_vs_best_rate": showcase_res.operator_stats.improved_vs_best_parent_rate,
                "worsened_vs_mean_rate": showcase_res.operator_stats.worsened_vs_mean_parent_rate,
                "repair_triggered": showcase_res.operator_stats.repair_triggered,
                "repair_fixtures_removed": showcase_res.operator_stats.repair_fixtures_removed,
            },
        },
        "exp1_small_exact": {
            "exact_optimum": {
                "objective": exact_eval.objective,
                "c_inv": exact_eval.c_inv,
                "c_energ": exact_eval.c_energ,
                "c_nier": exact_eval.c_nier,
                "active_count": exact_eval.active_count,
                "checked_configs": exact_checked,
                "solve_time_sec": exact_time,
                "t_grid": exact_chrom.t_grid.tolist(),
                "u_grid": np.round(exact_chrom.u_grid, 3).tolist(),
            },
            "ea_groups": {k: _aggregate(v) for k, v in by_exp("exp1_small_exact").items()},
        },
        "exp2_penalty": {k: _aggregate(v) for k, v in by_exp("exp2_penalty").items()},
        "exp4_init": {k: _aggregate(v) for k, v in by_exp("exp4_init").items()},
        "exp5_mechanisms": {k: _aggregate(v) for k, v in by_exp("exp5_mechanisms").items()},
        "exp6_weights": {k: _aggregate(v) for k, v in by_exp("exp6_weights").items()},
        "exp7_scalability": {k: _aggregate(v) for k, v in by_exp("exp7_scalability").items()},
    }

    # Dodanie luk optymalnosci w Exp 1
    f_star = exact_eval.objective
    for grp_name, recs in by_exp("exp1_small_exact").items():
        gaps = [100.0 * (r["objective"] - f_star) / f_star for r in recs if r["is_feasible"]]
        summary["exp1_small_exact"]["ea_groups"][grp_name]["gap_pct_mean"] = float(np.mean(gaps))
        summary["exp1_small_exact"]["ea_groups"][grp_name]["gap_pct_min"] = float(np.min(gaps))
        summary["exp1_small_exact"]["ea_groups"][grp_name]["gap_pct_max"] = float(np.max(gaps))

    (res_dir / "benchmarks_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("[5/5] Generacja wykresow porownawczych do report/figures/...")
    # Fig 6: Exp 1 (Small exact vs EA)
    e1 = by_exp("exp1_small_exact")
    plot_boxplot_comparison(
        {k: [r["objective"] for r in v if r["is_feasible"]] for k, v in e1.items()},
        ylabel="Wartość funkcji celu $F(X)$",
        title="Eksperyment 1: Weryfikacja AE względem dokładnego optimum globalnego (small_exact, n=15)",
        save_path=fig_dir / "fig06_exp1_small_exact.png",
        reference_line=(f_star, f"Optimum dokładne MINLP/QP: $F^* = {f_star:,.1f}$"),
        feasibility_rates={k: summary["exp1_small_exact"]["ea_groups"][k]["feasible_rate"] for k in e1},
    )

    # Fig 7: Exp 2 (Kalibracja kar)
    lam_vals = [5e4, 5e5, 2e6, 5e6, 1e7]
    pen_rows = []
    for lam in lam_vals:
        ag = summary["exp2_penalty"][f"lam={lam:.0e}"]
        pen_rows.append(
            {
                "lambda_0": lam,
                "feasible_rate": ag["feasible_rate"],
                "mean_fitness": ag["fitness"]["mean"],
                "mean_feasible_objective": ag["feasible_objective"]["mean"],
                "mean_total_violated_points": ag["mean_total_violated_points"],
            }
        )
    plot_penalty_calibration(pen_rows, fig_dir / "fig07_exp2_penalty_calibration.png")

    # Fig 8: Exp 4 (Inicjalizacja)
    e4 = by_exp("exp4_init")
    plot_boxplot_comparison(
        {k: [r["objective"] for r in v if r["is_feasible"]] for k, v in e4.items()},
        ylabel="Wartość dopuszczalnej funkcji celu $F(X)$",
        title="Eksperyment 4: Wpływ udziału inicjalizacji heurystycznej w P(0) (n=15)",
        save_path=fig_dir / "fig08_exp4_initialization.png",
        feasibility_rates={k: summary["exp4_init"][k]["feasible_rate"] for k in e4},
    )

    # Fig 9: Exp 5 (Mechanizmy AE)
    e5 = by_exp("exp5_mechanisms")
    plot_boxplot_comparison(
        {
            k: [r["objective"] for r in v if r["is_feasible"]]
            if any(r["is_feasible"] for r in v)
            else [r["fitness"] for r in v]
            for k, v in e5.items()
        },
        ylabel="Wartość dopuszczalnej funkcji celu $F(X)$",
        title="Eksperyment 5: Porównanie wariantów selekcji, krzyżowania, naprawy i restartu (n=15)",
        save_path=fig_dir / "fig09_exp5_mechanisms.png",
        feasibility_rates={k: summary["exp5_mechanisms"][k]["feasible_rate"] for k in e5},
    )

    # Fig 10: Exp 6 (Wagi — Pareto)
    w_rows = []
    for full_label, short_name in [
        ("Ekonomiczny (γ=0.01)", "Ekonomiczny"),
        ("Zrównoważony (γ=0.02)", "Zrównoważony"),
        ("Jakościowy (γ=0.10)", "Jakościowy"),
    ]:
        ag = summary["exp6_weights"][full_label]
        w_rows.append(
            {
                "label": full_label,
                "short_name": short_name,
                "mean_c_inv": ag["mean_c_inv"],
                "mean_c_energ": ag["mean_c_energ"],
                "mean_c_nier": ag["mean_c_nier"],
            }
        )
    plot_weight_pareto(w_rows, fig_dir / "fig10_exp6_weights_pareto.png")

    # Fig 12: Exp 7 (Skalowalnosc dla rosnacych rozmiarow hali)
    scale_rows = []
    for name in ["small_exact", "medium", "default", "large"]:
        recs = by_exp("exp7_scalability")[name]
        ag = summary["exp7_scalability"][name]
        scale_rows.append(
            {
                "name": name,
                "num_p": recs[0]["num_p"],
                "num_i": recs[0]["num_i"],
                "mean_time_sec": ag["mean_time_sec"],
                "ms_per_gen": ag["ms_per_gen"],
                "memory_kb": ag["memory_kb"],
            }
        )
    plot_scalability(scale_rows, fig_dir / "fig12_exp7_scalability.png")

    print(f"Gotowe! Calkowity czas: {time.perf_counter() - t_start:.1f} s.")
    print(f"Podsumowanie JSON: {res_dir / 'benchmarks_summary.json'}")
    print(f"Wykresy PNG:       {fig_dir}")


if __name__ == "__main__":
    main()
