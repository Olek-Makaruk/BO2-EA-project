import json
from pathlib import Path
import numpy as np

from .schemas import FixtureCatalog

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parents[2] / "data" / "fixtures_catalog.json"


def _catalog_from_records(records: list[dict]) -> FixtureCatalog:
    names = ["Brak"]
    c_t = [0.0]
    p_t = [0.0]
    flux_t = [0.0]
    cri_t = [0.0]
    cct_t = [0.0]
    u_min_t = [0.0]
    beam_m_t = [0.0]

    for item in records:
        names.append(str(item["name"]))
        c_t.append(float(item["c_t"]))
        p_t.append(float(item["p_t"]))
        flux_t.append(float(item["flux_t"]))
        cri_t.append(float(item["cri_t"]))
        cct_t.append(float(item["cct_t"]))
        u_min_t.append(float(item["u_min_t"]))
        beam_m_t.append(float(item["beam_m_t"]))

    return FixtureCatalog(
        names=tuple(names),
        c_t=np.array(c_t, dtype=np.float32),
        p_t=np.array(p_t, dtype=np.float32),
        flux_t=np.array(flux_t, dtype=np.float32),
        cri_t=np.array(cri_t, dtype=np.float32),
        cct_t=np.array(cct_t, dtype=np.float32),
        u_min_t=np.array(u_min_t, dtype=np.float32),
        beam_m_t=np.array(beam_m_t, dtype=np.float32),
    )


def catalog_to_records(catalog: FixtureCatalog) -> list[dict]:
    records = []
    for t in range(1, catalog.num_types + 1):
        records.append(
            {
                "name": str(catalog.names[t]),
                "c_t": float(catalog.c_t[t]),
                "p_t": float(catalog.p_t[t]),
                "flux_t": float(catalog.flux_t[t]),
                "cri_t": float(catalog.cri_t[t]),
                "cct_t": float(catalog.cct_t[t]),
                "u_min_t": float(catalog.u_min_t[t]),
                "beam_m_t": float(catalog.beam_m_t[t]),
            }
        )
    return records


def load_catalog_from_json(path: str | Path) -> FixtureCatalog:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return _catalog_from_records(data)


def save_catalog_to_json(catalog: FixtureCatalog, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(catalog_to_records(catalog), fh, indent=2, ensure_ascii=False)


def create_compact_catalog() -> FixtureCatalog:
    return FixtureCatalog(
        names=(
            "Brak",
            "LED Magazyn 100W",
            "LED High-Bay 150W",
            "LED Precision 180W",
            "LED High-Power 240W",
        ),
        c_t=np.array([0.0, 450.0, 750.0, 1100.0, 1400.0], dtype=np.float32),
        p_t=np.array([0.0, 100.0, 150.0, 180.0, 240.0], dtype=np.float32),
        flux_t=np.array([0.0, 16000.0, 26000.0, 32000.0, 42000.0], dtype=np.float32),
        cri_t=np.array([0.0, 75.0, 84.0, 95.0, 88.0], dtype=np.float32),
        cct_t=np.array([0.0, 4000.0, 4500.0, 4500.0, 5000.0], dtype=np.float32),
        u_min_t=np.array([0.0, 0.20, 0.15, 0.10, 0.20], dtype=np.float32),
        beam_m_t=np.array([0.0, 1.2, 1.4, 1.4, 1.8], dtype=np.float32),
    )


def create_extended_catalog(path: str | Path | None = None) -> FixtureCatalog:
    catalog_path = Path(path) if path is not None else DEFAULT_CATALOG_PATH
    if catalog_path.exists():
        return load_catalog_from_json(catalog_path)
    return create_compact_catalog()


def add_fixture(
    catalog: FixtureCatalog,
    name: str,
    c_t: float,
    p_t: float,
    flux_t: float,
    cri_t: float,
    cct_t: float,
    u_min_t: float,
    beam_m_t: float,
) -> FixtureCatalog:
    records = catalog_to_records(catalog)
    records.append(
        {
            "name": name,
            "c_t": float(c_t),
            "p_t": float(p_t),
            "flux_t": float(flux_t),
            "cri_t": float(cri_t),
            "cct_t": float(cct_t),
            "u_min_t": float(u_min_t),
            "beam_m_t": float(beam_m_t),
        }
    )
    return _catalog_from_records(records)


def remove_fixture(catalog: FixtureCatalog, type_id: int) -> FixtureCatalog:
    if type_id < 1 or type_id > catalog.num_types:
        raise ValueError(f"Nieprawidlowy indeks oprawy: {type_id}")
    if catalog.num_types <= 1:
        raise ValueError("Katalog musi zawierac co najmniej jedna oprawe.")
    records = catalog_to_records(catalog)
    del records[type_id - 1]
    return _catalog_from_records(records)
