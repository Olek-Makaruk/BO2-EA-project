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
    photometry = build_photometry_model(hall, catalog)
    engine = EvolutionaryEngine(hall, catalog, photometry, params)

    result = engine.run()
    best = result.best_eval

    print(f"Epoki: {result.generations_run}/{params.max_generations}, early_stop={result.stopped_early}")
    print(f"Dopuszczalne: {best.constraints.is_feasible}, fitness={best.fitness:.2f}, F(X)={best.objective:.2f}")
    print(
        f"CAPEX={best.c_inv:.1f} PLN (<= {hall.budget:.0f}), "
        f"OPEX/rok={best.c_energ:.1f} PLN, "
        f"C_nier={best.c_nier:.1f}, "
        f"oprawy={best.active_count}/{hall.p_max}"
    )
    print(f"Ograniczenia: {best.constraints}")


if __name__ == "__main__":
    main()
