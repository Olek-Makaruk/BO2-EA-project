#!/usr/bin/env python3
"""Pojedyncza symulacja Algorytmu Ewolucyjnego z pelnym raportem i generacja wykresow."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lighting_ea import (
    EvolutionaryEngine,
    build_photometry_model,
    create_weight_scenario,
    get_named_instance,
    load_instance_json,
    save_instance_json,
    save_result_json,
    summarize_zones,
)
from lighting_ea.viz import (
    plot_convergence,
    plot_hall_heatmaps,
    plot_initial_vs_final,
    plot_operator_and_timing_stats,
    plot_population_diagnostics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Symulacja rozmieszczenia opraw oswietleniowych z uzyciem AE."
    )
    parser.add_argument(
        "--instance",
        choices=["default", "small_exact", "medium", "large", "tight", "infeasible"],
        default="default",
        help="Nazwa predefiniowanej instancji testowej (domyslnie: default).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Sciezka do pliku JSON z instancja (nadpisuje --instance).",
    )
    parser.add_argument(
        "--weights",
        choices=["balanced", "economic", "quality"],
        default=None,
        help="Opcjonalny scenariusz wag funkcji celu (dotyczy instancji default).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pop", type=int, default=None, help="Rozmiar populacji N.")
    parser.add_argument("--gens", type=int, default=None, help="Maksymalna liczba epok G_max.")
    parser.add_argument("--stagnation", type=int, default=None, help="Limit stagnacji.")
    parser.add_argument(
        "--selection",
        choices=["tournament", "deb_tournament", "rank"],
        default=None,
    )
    parser.add_argument(
        "--crossover",
        choices=["spatial_2d", "uniform"],
        default=None,
    )
    parser.add_argument("--heuristic-ratio", type=float, default=None)
    parser.add_argument("--lambda-0", type=float, default=None)
    parser.add_argument("--no-repair", action="store_true")
    parser.add_argument("--restart-stagnation", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "single",
        help="Katalog zapisu wynikow JSON i wykresow PNG.",
    )
    parser.add_argument(
        "--save-config",
        type=Path,
        default=None,
        help="Opcjonalny zapis uzytej konfiguracji do pliku JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.config is not None:
        hall, catalog, params = load_instance_json(args.config)
        label = args.config.stem
    elif args.weights is not None and args.instance == "default":
        hall, catalog, params = create_weight_scenario(args.weights)
        label = f"default_{args.weights}"
    else:
        hall, catalog, params = get_named_instance(args.instance)
        label = args.instance

    updates: dict = {"seed": args.seed}
    if args.pop is not None:
        updates["population_size"] = args.pop
    if args.gens is not None:
        updates["max_generations"] = args.gens
    if args.stagnation is not None:
        updates["stagnation_limit"] = args.stagnation
    if args.selection is not None:
        updates["selection_method"] = args.selection
    if args.crossover is not None:
        updates["crossover_method"] = args.crossover
    if args.heuristic_ratio is not None:
        updates["heuristic_ratio"] = args.heuristic_ratio
    if args.lambda_0 is not None:
        updates.update(
            {
                "lambda_e_0": args.lambda_0,
                "lambda_cri_0": args.lambda_0,
                "lambda_cct_0": args.lambda_0,
                "lambda_q_0": args.lambda_0,
                "lambda_bp_0": args.lambda_0,
            }
        )
    if args.no_repair:
        updates["use_repair"] = False
    if args.restart_stagnation is not None:
        updates["restart_stagnation"] = args.restart_stagnation
    params = replace(params, **updates)

    if args.save_config is not None:
        save_instance_json(args.save_config, hall, catalog, params)

    photometry = build_photometry_model(hall, catalog)
    engine = EvolutionaryEngine(hall, catalog, photometry, params)
    result = engine.run()

    best = result.best_eval
    init = result.initial_best_eval
    ops = result.operator_stats
    tm = result.timings

    print("=" * 78)
    print(f"SYMULACJA AE — instancja: {label} (seed={params.seed})")
    print(
        f"Hala: {hall.length}x{hall.width} m, |P|={photometry.num_p}, |I|={photometry.num_i}, "
        f"B={hall.budget:,.0f} PLN, P_max={hall.p_max}"
    )
    print(
        f"Konfiguracja AE: N={params.population_size}, G_max={params.max_generations}, "
        f"selekcja={params.selection_method}, krzyzowanie={params.crossover_method}, "
        f"naprawa={params.use_repair}, heur={params.heuristic_ratio:.0%}"
    )
    print("-" * 78)
    print(
        f"Epoki: {result.generations_run}/{params.max_generations} "
        f"(early_stop={result.stopped_early}) | Czas: {tm.total_sec:.2f} s | Pamiec: {tm.estimated_memory_kb:.1f} KB"
    )
    print(
        f"START (ep. 0):  dopuszczalne={init.constraints.is_feasible}, "
        f"F(X)={init.objective:,.1f}, fitness={init.fitness:,.1f}, oprawy={init.active_count}/{hall.p_max}"
    )
    print(
        f"KONIEC (ep.{result.generations_run:3d}): dopuszczalne={best.constraints.is_feasible}, "
        f"F(X)={best.objective:,.1f}, fitness={best.fitness:,.1f}, oprawy={best.active_count}/{hall.p_max}"
    )
    print(
        f"  CAPEX = {best.c_inv:,.1f} PLN (<= {hall.budget:,.0f}) | "
        f"OPEX/rok = {best.c_energ:,.1f} PLN | "
        f"C_nier = {best.c_nier:,.1f} (wazone: {hall.gamma * best.c_nier:,.1f})"
    )
    print("  Dobor typow opraw:")
    for t in range(1, catalog.num_types + 1):
        cnt = int(np.count_nonzero(result.best_chromosome.t_grid == t))
        if cnt > 0:
            mean_u = float(np.mean(result.best_chromosome.u_grid[result.best_chromosome.t_grid == t]))
            print(f"    - T{t} ({catalog.names[t]}): {cnt} szt., sr. moc u={mean_u*100:.1f}%")
    print("-" * 78)
    print("Parametry fotometryczne wg stref:")
    for zr in summarize_zones(best, hall, photometry):
        print(
            f"  [{zr['zone_id']}] {zr['name']:<18s} | "
            f"E: min={zr['e_min']:5.1f} (norma {zr['e_min_req']:3.0f}), sr={zr['e_mean']:5.1f}, U0={zr['uniformity_u0']:.2f} | "
            f"E_aw: min={zr['e_worst_min']:5.1f}/{zr['e_aw_req']:3.0f} | "
            f"CRI: min={zr['cri_min']:4.1f}/{zr['cri_min_req']:2.0f} | "
            f"CCT: [{zr['cct_min']:.0f},{zr['cct_max']:.0f}]"
        )
    print("-" * 78)
    print(
        f"Statystyki operatorow: oceny potomstwa={ops.offspring_evaluated:,}, "
        f"dopuszczalne={ops.offspring_feasible_rate*100:.1f}%, "
        f"poprawa vs sr. rodz.={ops.improved_vs_mean_parent_rate*100:.1f}%, "
        f"poprawa vs lepszy rodz.={ops.improved_vs_best_parent_rate*100:.1f}%, "
        f"interwencje naprawy={ops.repair_triggered:,} (usunieto {ops.repair_fixtures_removed:,} opraw)"
    )
    print("=" * 78)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    save_result_json(out_dir / "result.json", result, hall, catalog, photometry, params)
    plot_convergence(result, hall, out_dir / "01_convergence.png")
    plot_population_diagnostics(result, out_dir / "02_population_diagnostics.png")
    plot_hall_heatmaps(
        result.best_chromosome,
        result.best_eval,
        hall,
        catalog,
        photometry,
        out_dir / "03_hall_heatmaps.png",
    )
    plot_initial_vs_final(
        result,
        hall,
        catalog,
        photometry,
        out_dir / "04_initial_vs_final.png",
    )
    plot_operator_and_timing_stats(result, out_dir / "05_operator_timing.png")
    print(f"Zapisano wyniki JSON oraz 5 wykresow PNG w katalogu: {out_dir}")


if __name__ == "__main__":
    main()
