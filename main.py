from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lighting_ea import (
    EvolutionaryEngine,
    build_photometry_model,
    create_default_instance,
)


def main() -> None:
    hall, catalog, params = create_default_instance()
    params = replace(params, selection_method="deb_tournament")
    photometry = build_photometry_model(hall, catalog)
    engine = EvolutionaryEngine(hall, catalog, photometry, params)

    result = engine.run()
    init = result.initial_best_eval
    best = result.best_eval

    print(
        f"Epoki: {result.generations_run}/{params.max_generations}, "
        f"early_stop={result.stopped_early}, czas={result.timings.total_sec:.2f} s"
    )
    print(
        f"Start (ep. 0): dopuszczalne={init.constraints.is_feasible}, "
        f"fitness={init.fitness:.2f}, F(X)={init.objective:.2f}"
    )
    print(
        f"Koniec:        dopuszczalne={best.constraints.is_feasible}, "
        f"fitness={best.fitness:.2f}, F(X)={best.objective:.2f}"
    )
    print(
        f"CAPEX={best.c_inv:.1f} PLN (<= {hall.budget:.0f}), "
        f"OPEX/rok={best.c_energ:.1f} PLN, "
        f"C_nier={best.c_nier:.1f}, "
        f"oprawy={best.active_count}/{hall.p_max}"
    )
    print(f"Ograniczenia: {best.constraints}")
    print("Wiecej opcji, wykresy i badania: scripts/run_single.py oraz scripts/run_benchmarks.py")


if __name__ == "__main__":
    main()
