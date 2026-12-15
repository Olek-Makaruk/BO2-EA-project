import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lighting_ea import (
    EvolutionaryEngine,
    build_photometry_model,
    create_default_instance,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Optymalizacja rozmieszczenia opraw oswietleniowych (AE).")
    parser.add_argument("--gui", action="store_true", help="Uruchom graficzne stanowisko badawcze.")
    parser.add_argument("--compact-catalog", action="store_true", help="Uzyj bazowego katalogu 4 opraw.")
    args = parser.parse_args()

    if args.gui:
        from lighting_ea.gui import launch_gui

        launch_gui()
        return

    hall, catalog, params = create_default_instance(extended_catalog=not args.compact_catalog)
    photometry = build_photometry_model(hall, catalog)
    engine = EvolutionaryEngine(hall, catalog, photometry, params)

    result = engine.run()
    best = result.best_eval
    s = result.stats

    print(f"Katalog opraw: {catalog.num_types}")
    print(f"Epoki: {result.generations_run}/{params.max_generations}, early_stop={result.stopped_early}, czas={s.total_time_s:.2f} s")
    print(f"Dopuszczalne: {best.constraints.is_feasible}, fitness={best.fitness:.2f}, F(X)={best.objective:.2f}")
    print(
        f"CAPEX={best.c_inv:.1f} PLN (<= {hall.budget:.0f}), "
        f"OPEX/rok={best.c_energ:.1f} PLN, "
        f"C_nier={best.c_nier:.1f}, "
        f"oprawy={best.active_count}/{hall.p_max}"
    )
    print(f"Ograniczenia: {best.constraints}")
    print(
        f"Statystyki: oceny={s.evaluations_count}, mutacje(A/B/C/D)={s.mutation_op_counts}, "
        f"naprawy={s.repair_triggered}/{s.repair_calls}, restarty={len(s.restart_epochs)}"
    )


if __name__ == "__main__":
    main()
