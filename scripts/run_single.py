import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lighting_ea import (
    PRESET_NAMES,
    EvolutionaryEngine,
    build_photometry_model,
    export_history_csv,
    generate_test_instance,
    load_instance,
    save_run_result,
)
from lighting_ea.viz import plot_convergence, plot_heatmaps, plot_operator_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pojedyncze uruchomienie AE z zapisem wykresow i raportu.")
    parser.add_argument("--preset", choices=PRESET_NAMES, default="default")
    parser.add_argument("--input-json", type=str, default=None)
    parser.add_argument("--compact-catalog", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--pop", type=int, default=None)
    parser.add_argument("--selection", choices=("tournament", "roulette", "rank"), default="tournament")
    parser.add_argument("--crossover", choices=("spatial_2d", "uniform", "two_point"), default="spatial_2d")
    parser.add_argument("--restart", type=int, default=None)
    parser.add_argument("--no-repair", action="store_true")
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "results" / "single"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_json:
        hall, catalog, params = load_instance(args.input_json)
    else:
        hall, catalog, params = generate_test_instance(args.preset, extended_catalog=not args.compact_catalog)

    overrides: dict = {
        "seed": args.seed,
        "selection_method": args.selection,
        "crossover_method": args.crossover,
        "use_repair": not args.no_repair,
        "restart_stagnation": args.restart,
    }
    if args.generations is not None:
        overrides["max_generations"] = args.generations
    if args.pop is not None:
        overrides["population_size"] = args.pop
    params = replace(params, **overrides)

    photometry = build_photometry_model(hall, catalog)
    engine = EvolutionaryEngine(hall, catalog, photometry, params)
    result = engine.run()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_convergence(result, save_path=out_dir / "convergence.png")
    plot_heatmaps(result.best_chromosome, result.best_eval, hall, catalog, photometry, save_path=out_dir / "heatmaps.png")
    plot_operator_stats(result, save_path=out_dir / "operators.png")
    save_run_result(out_dir / "result.json", result, hall, catalog, params)
    export_history_csv(out_dir / "history.csv", result.history)

    best = result.best_eval
    init_b = result.initial_best_eval
    s = result.stats
    print(f"Instancja: {args.input_json or args.preset} | Katalog opraw: {catalog.num_types}")
    print(f"Epoki: {result.generations_run}/{params.max_generations}, early_stop={result.stopped_early}, czas={s.total_time_s:.2f} s")
    print(f"Start P(0): dopuszczalne={init_b.constraints.is_feasible}, fitness={init_b.fitness:.2f}, F(X)={init_b.objective:.2f}")
    print(f"Najlepsze:  dopuszczalne={best.constraints.is_feasible}, fitness={best.fitness:.2f}, F(X)={best.objective:.2f}")
    print(
        f"CAPEX={best.c_inv:.1f} PLN (<= {hall.budget:.0f}), "
        f"OPEX/rok={best.c_energ:.1f} PLN, "
        f"C_nier={best.c_nier:.1f}, "
        f"oprawy={best.active_count}/{hall.p_max}"
    )
    print(f"Ograniczenia: {best.constraints}")
    print(
        f"Statystyki: oceny={s.evaluations_count}, mutacje(A/B/C/D)={s.mutation_op_counts}, "
        f"naprawy={s.repair_triggered}/{s.repair_calls} (usunieto {s.repair_fixtures_removed}), "
        f"restarty={len(s.restart_epochs)}, pamiec_peak={s.peak_memory_kb:.1f} KB"
    )
    print(f"Zapisano wyniki i wykresy w: {out_dir}")


if __name__ == "__main__":
    main()
