import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lighting_ea import (
    EAParams,
    EvolutionaryEngine,
    FixtureCatalog,
    HallConfig,
    build_photometry_model,
    generate_test_instance,
)
from lighting_ea.viz import plot_benchmark_comparison, plot_convergence_bands


def _run_batch(
    hall: HallConfig,
    catalog: FixtureCatalog,
    base_params: EAParams,
    seeds: list[int],
) -> dict:
    photometry = build_photometry_model(hall, catalog)
    fitnesses = []
    objectives = []
    c_invs = []
    c_energs = []
    c_niers = []
    times = []
    evals = []
    feasible_flags = []
    curves = []

    for seed in seeds:
        params = replace(base_params, seed=seed)
        res = EvolutionaryEngine(hall, catalog, photometry, params).run()
        b = res.best_eval
        fitnesses.append(b.fitness)
        objectives.append(b.objective)
        c_invs.append(b.c_inv)
        c_energs.append(b.c_energ)
        c_niers.append(b.c_nier)
        times.append(res.stats.total_time_s)
        evals.append(res.stats.evaluations_count)
        feasible_flags.append(1.0 if b.constraints.is_feasible else 0.0)
        curves.append(res.history.best_fitness)

    return {
        "fitness": fitnesses,
        "objective": objectives,
        "c_inv": c_invs,
        "c_energ": c_energs,
        "c_nier": c_niers,
        "time_s": times,
        "evals": evals,
        "feasible_rate": float(np.mean(feasible_flags)),
        "curves": curves,
    }


def _summarize_row(experiment: str, variant: str, batch: dict) -> dict:
    arr = np.array(batch["fitness"], dtype=np.float64)
    return {
        "experiment": experiment,
        "variant": variant,
        "runs": len(arr),
        "fitness_mean": float(np.mean(arr)),
        "fitness_median": float(np.median(arr)),
        "fitness_std": float(np.std(arr)),
        "fitness_min": float(np.min(arr)),
        "fitness_max": float(np.max(arr)),
        "objective_mean": float(np.mean(batch["objective"])),
        "c_inv_mean": float(np.mean(batch["c_inv"])),
        "c_energ_mean": float(np.mean(batch["c_energ"])),
        "c_nier_mean": float(np.mean(batch["c_nier"])),
        "feasible_rate": batch["feasible_rate"],
        "time_mean_s": float(np.mean(batch["time_s"])),
        "evals_mean": float(np.mean(batch["evals"])),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Eksperymenty obliczeniowe i benchmark statystyczny AE.")
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--compact-catalog", action="store_true")
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "results" / "benchmarks"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs = 3 if args.quick else args.runs
    max_gens = 60 if args.quick else args.generations
    seeds = [100 + i * 17 for i in range(runs)]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hall, catalog, base_params = generate_test_instance("default", extended_catalog=not args.compact_catalog)
    base_params = replace(base_params, max_generations=max_gens)
    summary_rows: list[dict] = []

    print(f"Start benchmarkow: runs={runs}, max_generations={max_gens}, katalog={catalog.num_types} opraw")

    exp1_batch = _run_batch(hall, catalog, base_params, seeds)
    summary_rows.append(_summarize_row("1_benchmark_statystyczny", "domyslny_hybrydowy", exp1_batch))
    plot_convergence_bands(
        {"Domyslny AE": exp1_batch["curves"]},
        title=f"Zbieznosc AE ({runs} powtorzen, srednia +/- std)",
        ylabel="Best fitness",
        save_path=out_dir / "exp1_benchmark_convergence.png",
    )

    exp2_groups = {}
    exp2_curves = {}
    for label, ratio in (("Losowa (0%)", 0.0), ("Hybrydowa (30%)", 0.30)):
        batch = _run_batch(hall, catalog, replace(base_params, heuristic_ratio=ratio), seeds)
        summary_rows.append(_summarize_row("2_inicjalizacja", label, batch))
        exp2_groups[label] = batch["fitness"]
        exp2_curves[label] = batch["curves"]
    plot_benchmark_comparison(exp2_groups, "Inicjalizacja: losowa vs hybrydowa", "Koncowy fitness", out_dir / "exp2_init_boxplot.png")
    plot_convergence_bands(exp2_curves, "Inicjalizacja: przebieg zbieznosci", "Best fitness", True, out_dir / "exp2_init_convergence.png")

    exp3_groups = {}
    for label, a, b_w, g_w in (
        ("Ekonomiczny (1,3,0.01)", 1.0, 3.0, 0.01),
        ("Zrownowazony (1,3,0.02)", 1.0, 3.0, 0.02),
        ("Jakosciowy (1,1,0.10)", 1.0, 1.0, 0.10),
    ):
        hall_w = replace(hall, alpha=a, beta=b_w, gamma=g_w)
        batch = _run_batch(hall_w, catalog, base_params, seeds)
        summary_rows.append(_summarize_row("3_wrazliwosc_wag", label, batch))
        exp3_groups[label] = batch["c_nier"]
    plot_benchmark_comparison(exp3_groups, "Wrazliwosc wag funkcji celu (C_nier)", "Miara nierownomiernosci C_nier", out_dir / "exp3_weights_cnier.png")

    exp4_groups = {}
    exp4_curves = {}
    for sel in ("tournament", "roulette", "rank"):
        batch = _run_batch(hall, catalog, replace(base_params, selection_method=sel), seeds)
        summary_rows.append(_summarize_row("4_selekcja", sel, batch))
        exp4_groups[sel] = batch["fitness"]
        exp4_curves[sel] = batch["curves"]
    plot_benchmark_comparison(exp4_groups, "Porownanie metod selekcji", "Koncowy fitness", out_dir / "exp4_selection_boxplot.png")
    plot_convergence_bands(exp4_curves, "Metody selekcji: zbieznosc", "Best fitness", True, out_dir / "exp4_selection_convergence.png")

    exp5_groups = {}
    exp5_curves = {}
    for label, cm, rep in (
        ("Spatial 2D + repair", "spatial_2d", True),
        ("Uniform + repair", "uniform", True),
        ("Two-point + repair", "two_point", True),
        ("Spatial 2D (bez repair)", "spatial_2d", False),
    ):
        batch = _run_batch(hall, catalog, replace(base_params, crossover_method=cm, use_repair=rep), seeds)
        summary_rows.append(_summarize_row("5_krzyzowanie_naprawa", label, batch))
        exp5_groups[label] = batch["fitness"]
        exp5_curves[label] = batch["curves"]
    plot_benchmark_comparison(exp5_groups, "Krzyzowanie i operator naprawy", "Koncowy fitness", out_dir / "exp5_crossover_boxplot.png")
    plot_convergence_bands(exp5_curves, "Krzyzowanie i naprawa: zbieznosc", "Best fitness", True, out_dir / "exp5_crossover_convergence.png")

    exp6_groups = {}
    for label, pop_n, rst in (
        ("N=50", 50, None),
        ("N=100", 100, None),
        ("N=100 + restart(25)", 100, 25),
    ):
        batch = _run_batch(hall, catalog, replace(base_params, population_size=pop_n, restart_stagnation=rst), seeds)
        summary_rows.append(_summarize_row("6_populacja_restart", label, batch))
        exp6_groups[label] = batch["fitness"]
    plot_benchmark_comparison(exp6_groups, "Rozmiar populacji i restart", "Koncowy fitness", out_dir / "exp6_pop_restart_boxplot.png")

    csv_path = out_dir / "benchmark_summary.csv"
    fieldnames = list(summary_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    for row in summary_rows:
        print(
            f"[{row['experiment']}] {row['variant']:26s} | "
            f"mean={row['fitness_mean']:10.1f} +/- {row['fitness_std']:8.1f} | "
            f"min={row['fitness_min']:10.1f} | feas={row['feasible_rate']*100:5.1f}% | "
            f"t={row['time_mean_s']:.2f}s"
        )
    print(f"Zapisano podsumowanie i wykresy w: {out_dir}")


if __name__ == "__main__":
    main()
