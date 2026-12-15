from dataclasses import replace
from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np

from .catalog import (
    add_fixture,
    create_compact_catalog,
    create_extended_catalog,
    load_catalog_from_json,
    remove_fixture,
    save_catalog_to_json,
)
from .engine import EvolutionaryEngine, RunHistory, RunResult
from .instances import (
    PRESET_NAMES,
    export_history_csv,
    generate_test_instance,
    load_instance,
    save_instance,
    save_run_result,
)
from .photometry import build_photometry_model
from .schemas import (
    EAParams,
    EvalResult,
    FixtureCatalog,
    HallConfig,
    PhotometryModel,
    ZoneSpec,
)
from .viz import plot_convergence, plot_heatmaps, plot_operator_stats

ZONE_PALETTE = (
    "#5dade2",
    "#58d68d",
    "#f5b041",
    "#af7ac5",
    "#ec7063",
    "#48c9b0",
    "#f4d03f",
    "#eb984e",
    "#85c1e9",
    "#a3e4d7",
)

FIXTURE_BADGE_COLORS = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#8c564b",
    "#e377c2",
)


def _parse_float(raw: str, default: float, label: str, min_val: float | None = None, max_val: float | None = None) -> float:
    text = raw.strip().replace(",", ".")
    val = default if text == "" else float(text)
    if min_val is not None and val < min_val:
        raise ValueError(f"{label} musi byc >= {min_val}.")
    if max_val is not None and val > max_val:
        raise ValueError(f"{label} musi byc <= {max_val}.")
    return val


def _parse_int(raw: str, default: int, label: str, min_val: int | None = None, max_val: int | None = None) -> int:
    text = raw.strip()
    val = default if text == "" else int(text)
    if min_val is not None and val < min_val:
        raise ValueError(f"{label} musi byc >= {min_val}.")
    if max_val is not None and val > max_val:
        raise ValueError(f"{label} musi byc <= {max_val}.")
    return val


def _build_default_zone_grid(hall: HallConfig) -> np.ndarray:
    xs_p = np.arange(hall.step_p / 2.0, hall.length, hall.step_p, dtype=np.float32)
    ys_p = np.arange(hall.step_p / 2.0, hall.width, hall.step_p, dtype=np.float32)
    rows, cols = ys_p.size, xs_p.size
    if hall.zone_grid_p is not None and len(hall.zone_grid_p) == rows and len(hall.zone_grid_p[0]) == cols:
        return np.asarray(hall.zone_grid_p, dtype=np.int16)
    grid = np.full((rows, cols), hall.zones[-1].zone_id, dtype=np.int16)
    for c, x in enumerate(xs_p):
        for z in reversed(hall.zones):
            if z.x_min <= x <= z.x_max:
                grid[:, c] = z.zone_id
    return grid


class ScrollableFrame(ttk.Frame):
    def __init__(self, parent: tk.Widget) -> None:
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfigure(self._win_id, width=e.width),
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")


class LightingEAApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Optymalizacja oswietlenia hali - Stanowisko badawcze AE (BO2 AGH)")
        self.geometry("1420x880")
        self.minsize(1160, 740)

        style = ttk.Style(self)
        for theme in ("vista", "clam", "default"):
            if theme in style.theme_names():
                style.theme_use(theme)
                break

        hall, catalog, params = generate_test_instance("default", extended_catalog=True)
        self.catalog: FixtureCatalog = catalog
        self.zones: list[ZoneSpec] = list(hall.zones)
        self.zone_colors: dict[int, str] = {
            z.zone_id: ZONE_PALETTE[idx % len(ZONE_PALETTE)] for idx, z in enumerate(self.zones)
        }
        self.active_zone_id: int = self.zones[0].zone_id
        self.zone_grid: np.ndarray = _build_default_zone_grid(hall)

        self.last_result: RunResult | None = None
        self.last_hall: HallConfig | None = None
        self.last_catalog: FixtureCatalog | None = None
        self.last_photometry: PhotometryModel | None = None
        self.last_params: EAParams | None = None

        self._stop_event: threading.Event | None = None
        self._worker_thread: threading.Thread | None = None
        self._result_tooltip: tk.Toplevel | None = None
        self._result_cell_rects: list[tuple[float, float, float, float, int, int]] = []
        self._editor_cell_meta: dict[str, float] = {}

        self._build_top_toolbar()
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        self._build_hall_tab()
        self._build_catalog_tab()
        self._build_ea_tab()
        self._build_results_tab()

        self._populate_hall_fields(hall)
        self._populate_ea_fields(params)
        self._refresh_zone_tree()
        self._refresh_catalog_tree()
        self.after(80, self._draw_zone_editor_grid)

    def _build_top_toolbar(self) -> None:
        bar = ttk.Frame(self, padding=(8, 6))
        bar.pack(fill="x")

        ttk.Label(bar, text="Preset instancji:").pack(side="left", padx=(0, 4))
        self.preset_var = tk.StringVar(value="default")
        preset_cb = ttk.Combobox(bar, textvariable=self.preset_var, values=PRESET_NAMES, state="readonly", width=24)
        preset_cb.pack(side="left", padx=(0, 6))
        ttk.Button(bar, text="Zaladuj preset", command=self._on_load_preset).pack(side="left", padx=(0, 10))

        ttk.Button(bar, text="Wczytaj JSON", command=self._on_load_json).pack(side="left", padx=(0, 4))
        ttk.Button(bar, text="Zapisz JSON", command=self._on_save_json).pack(side="left", padx=(0, 14))

        self.run_btn = ttk.Button(bar, text="Uruchom algorytm AE", command=self._on_run_ea)
        self.run_btn.pack(side="left", padx=(0, 6))
        self.stop_btn = ttk.Button(bar, text="Zatrzymaj", command=self._on_stop_ea, state="disabled")
        self.stop_btn.pack(side="left", padx=(0, 12))

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(bar, variable=self.progress_var, maximum=100.0, length=180)
        self.progress_bar.pack(side="left", padx=(0, 10))

        self.status_var = tk.StringVar(value="Gotowy. Zdefiniuj strefy lub uruchom AE.")
        ttk.Label(bar, textvariable=self.status_var).pack(side="left", fill="x", expand=True)

    def _build_hall_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="1. Hala i Strefy (Edytor 2D)")

        paned = ttk.Panedwindow(tab, orient="horizontal")
        paned.pack(fill="both", expand=True)

        left_scroll = ScrollableFrame(paned)
        paned.add(left_scroll, weight=2)
        left = left_scroll.inner

        hall_box = ttk.LabelFrame(left, text="Parametry hali, ekonomii i funkcji celu (puste = domyslne)", padding=8)
        hall_box.pack(fill="x", padx=4, pady=(0, 8))

        self.hall_vars: dict[str, tk.StringVar] = {}
        hall_fields = [
            ("length", "Dlugosc L [m]", "dom. 40, zakres 8-120"),
            ("width", "Szerokosc W [m]", "dom. 24, zakres 8-80"),
            ("height", "Wysokosc H [m]", "dom. 6.0, zakres 3-16"),
            ("work_plane_height", "Plaszczyzna rob. h_r [m]", "dom. 0.8, zakres 0-1.5"),
            ("radius", "Promien zasiegu R [m]", "dom. 12.0, zakres 4-25"),
            ("step_p", "Krok montazu step_p [m]", "dom. 4.0, zakres 2-8"),
            ("step_i", "Krok pomiaru step_i [m]", "dom. 2.0, zakres 1-4"),
            ("maintenance_factor", "Wsp. utrzymania MF", "dom. 0.85, zakres 0.6-1.0"),
            ("budget", "Budzet B [PLN]", "dom. 36000, zakres 5k-200k"),
            ("p_max", "Limit opraw P_max", "dom. 38, zakres 4-200"),
            ("annual_hours", "Godziny pracy h [h/rok]", "dom. 4000, zakres 500-8760"),
            ("energy_price", "Cena energii c_e [PLN/kWh]", "dom. 0.85, zakres 0.3-2.5"),
            ("alpha", "Waga CAPEX (alpha)", "dom. 1.0, zakres 0-10"),
            ("beta", "Waga OPEX (beta)", "dom. 3.0, zakres 0-10"),
            ("gamma", "Waga C_nier (gamma)", "dom. 0.02, zakres 0-1"),
        ]
        for row_idx, (key, lbl, hint) in enumerate(hall_fields):
            ttk.Label(hall_box, text=lbl).grid(row=row_idx, column=0, sticky="w", pady=1)
            var = tk.StringVar()
            self.hall_vars[key] = var
            ttk.Entry(hall_box, textvariable=var, width=11).grid(row=row_idx, column=1, padx=4, pady=1)
            ttk.Label(hall_box, text=hint, foreground="#555555").grid(row=row_idx, column=2, sticky="w", pady=1)

        ttk.Button(hall_box, text="Generuj siatke hali", command=self._on_generate_grid).grid(
            row=len(hall_fields), column=0, columnspan=3, sticky="ew", pady=(6, 0)
        )

        zone_box = ttk.LabelFrame(left, text="Strefy funkcjonalne (kliknij strefe aby nia malowac)", padding=8)
        zone_box.pack(fill="both", expand=True, padx=4)

        cols = ("id", "name", "e_min", "cri", "cct", "w")
        self.zone_tree = ttk.Treeview(zone_box, columns=cols, show="headings", height=5)
        for c_id, title, w in (
            ("id", "ID", 32),
            ("name", "Nazwa strefy", 130),
            ("e_min", "E_min/ref", 78),
            ("cri", "CRI", 42),
            ("cct", "CCT [K]", 84),
            ("w", "Waga", 42),
        ):
            self.zone_tree.heading(c_id, text=title)
            self.zone_tree.column(c_id, width=w, anchor="center" if c_id != "name" else "w")
        self.zone_tree.pack(fill="x", pady=(0, 6))
        self.zone_tree.bind("<<TreeviewSelect>>", self._on_zone_select)

        z_form = ttk.Frame(zone_box)
        z_form.pack(fill="x")
        self.zone_form_vars: dict[str, tk.StringVar] = {}
        z_fields = [
            ("name", "Nazwa", "dom. Nowa strefa"),
            ("e_min", "E_min [lx]", "dom. 300 (100-750)"),
            ("e_ref", "E_ref [lx]", "dom. 350 (150-800)"),
            ("e_aw", "E_aw [lx]", "dom. 120 (40-300)"),
            ("cri_min", "CRI_min [Ra]", "dom. 80 (70-97)"),
            ("cct_min", "CCT_min [K]", "dom. 3800 (2700-5000)"),
            ("cct_max", "CCT_max [K]", "dom. 5000 (4000-6500)"),
            ("weight", "Waga w_i", "dom. 1.5 (0.5-5.0)"),
        ]
        for idx, (key, lbl, hint) in enumerate(z_fields):
            ttk.Label(z_form, text=lbl).grid(row=idx, column=0, sticky="w", pady=1)
            var = tk.StringVar()
            self.zone_form_vars[key] = var
            ttk.Entry(z_form, textvariable=var, width=13).grid(row=idx, column=1, padx=4, pady=1)
            ttk.Label(z_form, text=hint, foreground="#555555").grid(row=idx, column=2, sticky="w", pady=1)

        z_btns = ttk.Frame(zone_box)
        z_btns.pack(fill="x", pady=(6, 0))
        ttk.Button(z_btns, text="Dodaj strefe", command=self._on_add_zone).pack(side="left", padx=(0, 4))
        ttk.Button(z_btns, text="Aktualizuj zazn.", command=self._on_update_zone).pack(side="left", padx=(0, 4))
        ttk.Button(z_btns, text="Usun strefe", command=self._on_delete_zone).pack(side="left")

        right = ttk.Frame(paned, padding=(6, 0, 0, 0))
        paned.add(right, weight=3)

        paint_bar = ttk.Frame(right)
        paint_bar.pack(fill="x", pady=(0, 4))
        self.active_zone_lbl = ttk.Label(paint_bar, text="Aktywny pedzel: -", font=("Segoe UI", 9, "bold"))
        self.active_zone_lbl.pack(side="left", padx=(0, 10))
        self.brush_size_var = tk.IntVar(value=1)
        ttk.Radiobutton(paint_bar, text="Pedzel 1x1", variable=self.brush_size_var, value=1).pack(side="left", padx=3)
        ttk.Radiobutton(paint_bar, text="Pedzel 2x2", variable=self.brush_size_var, value=2).pack(side="left", padx=3)
        ttk.Button(paint_bar, text="Wypelnij cala hale", command=self._on_fill_all_zone).pack(side="left", padx=(8, 4))
        ttk.Button(paint_bar, text="Uklad pasmowy", command=self._on_reset_stripes).pack(side="left")

        self.editor_canvas = tk.Canvas(right, bg="#f8f9fa", relief="sunken", bd=1)
        self.editor_canvas.pack(fill="both", expand=True)
        self.editor_canvas.bind("<Configure>", lambda _e: self._draw_zone_editor_grid())
        self.editor_canvas.bind("<Button-1>", self._on_editor_paint)
        self.editor_canvas.bind("<B1-Motion>", self._on_editor_paint)
        self.editor_canvas.bind("<Motion>", self._on_editor_hover)

        self.editor_hover_var = tk.StringVar(value="Kliknij lub przeciagnij mysza po siatce, aby przypisac strefe.")
        ttk.Label(right, textvariable=self.editor_hover_var).pack(fill="x", pady=(4, 0))

    def _build_catalog_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="2. Katalog Opraw (60+)")

        top = ttk.Frame(tab)
        top.pack(fill="x", pady=(0, 6))
        ttk.Label(top, text="Filtruj nazwe:").pack(side="left")
        self.cat_filter_var = tk.StringVar()
        self.cat_filter_var.trace_add("write", lambda *_a: self._refresh_catalog_tree())
        ttk.Entry(top, textvariable=self.cat_filter_var, width=26).pack(side="left", padx=(4, 12))

        self.cat_count_var = tk.StringVar()
        ttk.Label(top, textvariable=self.cat_count_var, font=("Segoe UI", 9, "bold")).pack(side="left", padx=(0, 14))

        ttk.Button(top, text="Pelny katalog (60)", command=self._on_load_extended_catalog).pack(side="left", padx=2)
        ttk.Button(top, text="Katalog bazowy (4)", command=self._on_load_compact_catalog).pack(side="left", padx=2)
        ttk.Button(top, text="Wczytaj katalog JSON", command=self._on_load_catalog_json).pack(side="left", padx=2)
        ttk.Button(top, text="Zapisz katalog JSON", command=self._on_save_catalog_json).pack(side="left", padx=2)

        body = ttk.Panedwindow(tab, orient="horizontal")
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body)
        body.add(left, weight=3)

        cols = ("id", "name", "c_t", "p_t", "flux_t", "eff", "cri_t", "cct_t", "u_min", "beam_m")
        self.catalog_tree = ttk.Treeview(left, columns=cols, show="headings")
        for cid, title, w in (
            ("id", "ID", 38),
            ("name", "Nazwa oprawy", 260),
            ("c_t", "Cena [PLN]", 78),
            ("p_t", "Moc [W]", 64),
            ("flux_t", "Strum. [lm]", 82),
            ("eff", "lm/W", 58),
            ("cri_t", "CRI", 50),
            ("cct_t", "CCT [K]", 66),
            ("u_min", "u_min", 56),
            ("beam_m", "Optyka m", 68),
        ):
            self.catalog_tree.heading(cid, text=title)
            self.catalog_tree.column(cid, width=w, anchor="w" if cid == "name" else "center")
        sb = ttk.Scrollbar(left, orient="vertical", command=self.catalog_tree.yview)
        self.catalog_tree.configure(yscrollcommand=sb.set)
        self.catalog_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        right = ttk.LabelFrame(body, text="Dodaj nowa oprawe (puste = domyslne)", padding=10)
        body.add(right, weight=1)

        self.fix_vars: dict[str, tk.StringVar] = {}
        fix_fields = [
            ("name", "Nazwa oprawy", "dom. Custom LED 150W"),
            ("c_t", "Cena c_t [PLN]", "dom. 850 (150-4000)"),
            ("p_t", "Moc p_t [W]", "dom. 150 (30-400)"),
            ("flux_t", "Strumien [lm]", "dom. 24000 (4000-60000)"),
            ("cri_t", "CRI [Ra]", "dom. 85 (70-98)"),
            ("cct_t", "CCT [K]", "dom. 4500 (2700-6500)"),
            ("u_min_t", "Pr. sciemniania u_min", "dom. 0.10 (0.05-0.40)"),
            ("beam_m_t", "Optyka Lamberta m_t", "dom. 1.4 (0.8-3.0)"),
        ]
        for idx, (key, lbl, hint) in enumerate(fix_fields):
            ttk.Label(right, text=lbl).grid(row=idx * 2, column=0, sticky="w", pady=(4, 0))
            var = tk.StringVar()
            self.fix_vars[key] = var
            ttk.Entry(right, textvariable=var, width=24).grid(row=idx * 2 + 1, column=0, sticky="ew")
            ttk.Label(right, text=hint, foreground="#555555").grid(row=idx * 2 + 1, column=1, sticky="w", padx=(6, 0))

        btn_row = ttk.Frame(right)
        btn_row.grid(row=len(fix_fields) * 2, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        ttk.Button(btn_row, text="Dodaj oprawe", command=self._on_add_fixture).pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="Usun zaznaczona", command=self._on_remove_fixture).pack(side="left")

    def _build_ea_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="3. Parametry Algorytmu AE")

        scroll = ScrollableFrame(tab)
        scroll.pack(fill="both", expand=True)
        root_f = scroll.inner

        self.ea_vars: dict[str, tk.StringVar] = {}
        self.ea_bools: dict[str, tk.BooleanVar] = {}

        grid_frame = ttk.Frame(root_f)
        grid_frame.pack(fill="both", expand=True)
        grid_frame.columnconfigure(0, weight=1)
        grid_frame.columnconfigure(1, weight=1)

        box_basic = ttk.LabelFrame(grid_frame, text="Parametry podstawowe i inicjalizacja", padding=8)
        box_basic.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        for idx, (key, lbl, hint) in enumerate(
            [
                ("population_size", "Rozmiar populacji N", "dom. 100 (20-300)"),
                ("max_generations", "Liczba epok G_max", "dom. 500 (10-2000)"),
                ("stagnation_limit", "Limit stagnacji", "dom. 50 (10-500)"),
                ("heuristic_ratio", "Udzial heurystyczny P(0)", "dom. 0.30 (0.0-1.0)"),
                ("elitism_ratio", "Elitaryzm (ulamek N)", "dom. 0.05 (0.01-0.25)"),
                ("improvement_tol", "Prog poprawy tol", "dom. 0.001"),
                ("seed", "Ziarno losowe (seed)", "dom. 42"),
            ]
        ):
            ttk.Label(box_basic, text=lbl).grid(row=idx, column=0, sticky="w", pady=2)
            var = tk.StringVar()
            self.ea_vars[key] = var
            ttk.Entry(box_basic, textvariable=var, width=12).grid(row=idx, column=1, padx=6, pady=2)
            ttk.Label(box_basic, text=hint, foreground="#555555").grid(row=idx, column=2, sticky="w")

        box_sel = ttk.LabelFrame(grid_frame, text="Selekcja, krzyzowanie i naprawa", padding=8)
        box_sel.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)

        ttk.Label(box_sel, text="Metoda selekcji").grid(row=0, column=0, sticky="w", pady=2)
        self.ea_vars["selection_method"] = tk.StringVar(value="tournament")
        ttk.Combobox(
            box_sel,
            textvariable=self.ea_vars["selection_method"],
            values=("tournament", "roulette", "rank"),
            state="readonly",
            width=14,
        ).grid(row=0, column=1, padx=6, pady=2)
        ttk.Label(box_sel, text="turniej / ruletka / ranking", foreground="#555555").grid(row=0, column=2, sticky="w")

        ttk.Label(box_sel, text="Rozmiar turnieju k").grid(row=1, column=0, sticky="w", pady=2)
        self.ea_vars["tournament_k"] = tk.StringVar()
        ttk.Entry(box_sel, textvariable=self.ea_vars["tournament_k"], width=12).grid(row=1, column=1, padx=6, pady=2)
        ttk.Label(box_sel, text="dom. 3 (2-10)", foreground="#555555").grid(row=1, column=2, sticky="w")

        ttk.Label(box_sel, text="Metoda krzyzowania").grid(row=2, column=0, sticky="w", pady=2)
        self.ea_vars["crossover_method"] = tk.StringVar(value="spatial_2d")
        ttk.Combobox(
            box_sel,
            textvariable=self.ea_vars["crossover_method"],
            values=("spatial_2d", "uniform", "two_point"),
            state="readonly",
            width=14,
        ).grid(row=2, column=1, padx=6, pady=2)
        ttk.Label(box_sel, text="przestrzenne 2D / jednorodne / 2-pkt", foreground="#555555").grid(row=2, column=2, sticky="w")

        for row_i, (key, lbl, hint) in enumerate(
            [
                ("crossover_prob", "Prawdop. krzyzowania p_c", "dom. 0.80 (0.0-1.0)"),
                ("blx_alpha", "Parametr BLX-alpha", "dom. 0.25 (0.0-0.5)"),
            ],
            start=3,
        ):
            ttk.Label(box_sel, text=lbl).grid(row=row_i, column=0, sticky="w", pady=2)
            var = tk.StringVar()
            self.ea_vars[key] = var
            ttk.Entry(box_sel, textvariable=var, width=12).grid(row=row_i, column=1, padx=6, pady=2)
            ttk.Label(box_sel, text=hint, foreground="#555555").grid(row=row_i, column=2, sticky="w")

        self.ea_bools["use_repair"] = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            box_sel,
            text="Wlacz operator naprawy (budzet B i limit P_max)",
            variable=self.ea_bools["use_repair"],
        ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 2))

        box_mut = ttk.LabelFrame(grid_frame, text="Operatory mutacji (wybor i wagi) oraz adaptacja", padding=8)
        box_mut.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)

        mut_ops = [
            ("mut_a", "A: Montaz / demontaz (t_p <-> 0)", "w_a", "0.30"),
            ("mut_b", "B: Zmiana typu oprawy (t_p -> t')", "w_b", "0.20"),
            ("mut_c", "C: Perturbacja Gaussa mocy (u_p)", "w_c", "0.35"),
            ("mut_d", "D: Migracja lokalna 2D (Moore)", "w_d", "0.15"),
        ]
        for idx, (b_key, label, w_key, default_w) in enumerate(mut_ops):
            bvar = tk.BooleanVar(value=True)
            self.ea_bools[b_key] = bvar
            ttk.Checkbutton(box_mut, text=label, variable=bvar).grid(row=idx, column=0, sticky="w", pady=2)
            wvar = tk.StringVar(value=default_w)
            self.ea_vars[w_key] = wvar
            ttk.Entry(box_mut, textvariable=wvar, width=8).grid(row=idx, column=1, padx=6, pady=2)
            ttk.Label(box_mut, text=f"waga (dom. {default_w})", foreground="#555555").grid(row=idx, column=2, sticky="w")

        for row_i, (key, lbl, hint) in enumerate(
            [
                ("mutation_prob", "Prawdop. mutacji p_m", "puste = auto 1/|P|"),
                ("sigma_init", "Sigma poczatkowe", "dom. 0.15 (0.01-0.5)"),
                ("sigma_min", "Sigma koncowe", "dom. 0.03 (0.005-0.2)"),
                ("stagnation_boost_epochs", "Podbicie p_m po epokach", "dom. 15"),
                ("mutation_boost_factor", "Mnoznik podbicia p_m", "dom. 2.0 (1.0-5.0)"),
            ],
            start=4,
        ):
            ttk.Label(box_mut, text=lbl).grid(row=row_i, column=0, sticky="w", pady=2)
            var = tk.StringVar()
            self.ea_vars[key] = var
            ttk.Entry(box_mut, textvariable=var, width=10).grid(row=row_i, column=1, padx=6, pady=2)
            ttk.Label(box_mut, text=hint, foreground="#555555").grid(row=row_i, column=2, sticky="w")

        self.ea_bools["use_adaptive_sigma"] = tk.BooleanVar(value=True)
        ttk.Checkbutton(box_mut, text="Adaptacyjne zmniejszanie sigma", variable=self.ea_bools["use_adaptive_sigma"]).grid(
            row=9, column=0, columnspan=3, sticky="w", pady=(4, 0)
        )
        self.ea_bools["use_adaptive_mutation"] = tk.BooleanVar(value=True)
        ttk.Checkbutton(box_mut, text="Adaptacyjne podbicie p_m w stagnacji", variable=self.ea_bools["use_adaptive_mutation"]).grid(
            row=10, column=0, columnspan=3, sticky="w"
        )

        box_pen = ttk.LabelFrame(grid_frame, text="Restart populacji i funkcja kary dynamicznej", padding=8)
        box_pen.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)

        self.ea_bools["enable_restart"] = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            box_pen,
            text="Wlacz restart (odswiezanie populacji w stagnacji)",
            variable=self.ea_bools["enable_restart"],
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))

        for row_i, (key, lbl, hint) in enumerate(
            [
                ("restart_stagnation", "Restart po stagnacji [epok]", "dom. 25 (10-200)"),
                ("restart_keep_ratio", "Zachowana elita restartu", "dom. 0.15 (0.05-0.5)"),
                ("lambda_e_0", "Kara lambda_E0 (natezenie)", "dom. 50000"),
                ("lambda_cri_0", "Kara lambda_CRI0", "dom. 50000"),
                ("lambda_cct_0", "Kara lambda_CCT0", "dom. 50000"),
                ("lambda_q_0", "Kara lambda_Q0 (awaria N-1)", "dom. 50000"),
                ("lambda_bp_0", "Kara lambda_BP0 (budzet/P_max)", "dom. 100000"),
                ("penalty_growth", "Wzrost kar (penalty_growth)", "dom. 4.0 (0-10)"),
            ],
            start=1,
        ):
            ttk.Label(box_pen, text=lbl).grid(row=row_i, column=0, sticky="w", pady=2)
            var = tk.StringVar()
            self.ea_vars[key] = var
            ttk.Entry(box_pen, textvariable=var, width=12).grid(row=row_i, column=1, padx=6, pady=2)
            ttk.Label(box_pen, text=hint, foreground="#555555").grid(row=row_i, column=2, sticky="w")

    def _build_results_tab(self) -> None:
        tab = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab, text="4. Wyniki i Wizualizacja")

        top = ttk.Frame(tab)
        top.pack(fill="x", pady=(0, 6))
        self.kpi_var = tk.StringVar(value="Brak wynikow - uruchom algorytm AE.")
        ttk.Label(top, textvariable=self.kpi_var, font=("Segoe UI", 10, "bold")).pack(side="left", fill="x", expand=True)
        ttk.Button(top, text="Eksportuj wykresy PNG", command=self._on_export_plots).pack(side="right", padx=(4, 0))
        ttk.Button(top, text="Eksportuj raport JSON+CSV", command=self._on_export_report).pack(side="right")

        self.res_notebook = ttk.Notebook(tab)
        self.res_notebook.pack(fill="both", expand=True)

        sub1 = ttk.Frame(self.res_notebook, padding=6)
        self.res_notebook.add(sub1, text="Siatka opraw (podpowiedzi) i Konsola wynikow")
        paned = ttk.Panedwindow(sub1, orient="horizontal")
        paned.pack(fill="both", expand=True)

        canvas_wrap = ttk.Frame(paned)
        paned.add(canvas_wrap, weight=3)
        ttk.Label(
            canvas_wrap,
            text="Najedz kursorem na punkt siatki / oprawe, aby wyswietlic szczegoly techniczne i optyczne:",
        ).pack(anchor="w", pady=(0, 4))
        self.result_canvas = tk.Canvas(canvas_wrap, bg="#ffffff", relief="sunken", bd=1)
        self.result_canvas.pack(fill="both", expand=True)
        self.result_canvas.bind("<Configure>", lambda _e: self._draw_result_grid())
        self.result_canvas.bind("<Motion>", self._on_result_hover)
        self.result_canvas.bind("<Leave>", lambda _e: self._hide_result_tooltip())

        text_wrap = ttk.LabelFrame(paned, text="Ogolne wyniki przebiegu i statystyki", padding=6)
        paned.add(text_wrap, weight=2)
        self.summary_text = tk.Text(text_wrap, wrap="word", font=("Consolas", 9), state="disabled")
        tsb = ttk.Scrollbar(text_wrap, orient="vertical", command=self.summary_text.yview)
        self.summary_text.configure(yscrollcommand=tsb.set)
        self.summary_text.pack(side="left", fill="both", expand=True)
        tsb.pack(side="right", fill="y")

        sub2 = ttk.Frame(self.res_notebook, padding=4)
        self.res_notebook.add(sub2, text="Wykresy przebiegu algorytmu")
        self.conv_fig = Figure(figsize=(10, 6.5), dpi=100)
        self.conv_canvas = FigureCanvasTkAgg(self.conv_fig, master=sub2)
        NavigationToolbar2Tk(self.conv_canvas, sub2).pack(side="top", fill="x")
        self.conv_canvas.get_tk_widget().pack(fill="both", expand=True)

        sub3 = ttk.Frame(self.res_notebook, padding=4)
        self.res_notebook.add(sub3, text="Mapy cieplne 2D (E, E_worst, CRI, CCT)")
        self.heat_fig = Figure(figsize=(10, 6.8), dpi=100)
        self.heat_canvas = FigureCanvasTkAgg(self.heat_fig, master=sub3)
        NavigationToolbar2Tk(self.heat_canvas, sub3).pack(side="top", fill="x")
        self.heat_canvas.get_tk_widget().pack(fill="both", expand=True)

        sub4 = ttk.Frame(self.res_notebook, padding=4)
        self.res_notebook.add(sub4, text="Efektywnosc operatorow i czasy")
        self.ops_fig = Figure(figsize=(10, 4.5), dpi=100)
        self.ops_canvas = FigureCanvasTkAgg(self.ops_fig, master=sub4)
        NavigationToolbar2Tk(self.ops_canvas, sub4).pack(side="top", fill="x")
        self.ops_canvas.get_tk_widget().pack(fill="both", expand=True)

    def _populate_hall_fields(self, hall: HallConfig) -> None:
        mapping = {
            "length": str(hall.length),
            "width": str(hall.width),
            "height": str(hall.height),
            "work_plane_height": str(hall.work_plane_height),
            "radius": str(hall.radius),
            "step_p": str(hall.step_p),
            "step_i": str(hall.step_i),
            "maintenance_factor": str(hall.maintenance_factor),
            "budget": str(hall.budget),
            "p_max": str(hall.p_max),
            "annual_hours": str(hall.annual_hours),
            "energy_price": str(hall.energy_price),
            "alpha": str(hall.alpha),
            "beta": str(hall.beta),
            "gamma": str(hall.gamma),
        }
        for k, v in mapping.items():
            self.hall_vars[k].set(v)

    def _populate_ea_fields(self, params: EAParams) -> None:
        for k in (
            "population_size",
            "max_generations",
            "stagnation_limit",
            "heuristic_ratio",
            "elitism_ratio",
            "improvement_tol",
            "seed",
            "selection_method",
            "tournament_k",
            "crossover_method",
            "crossover_prob",
            "blx_alpha",
            "sigma_init",
            "sigma_min",
            "stagnation_boost_epochs",
            "mutation_boost_factor",
            "restart_keep_ratio",
            "lambda_e_0",
            "lambda_cri_0",
            "lambda_cct_0",
            "lambda_q_0",
            "lambda_bp_0",
            "penalty_growth",
        ):
            self.ea_vars[k].set(str(getattr(params, k)))

        self.ea_vars["mutation_prob"].set("" if params.mutation_prob is None else str(params.mutation_prob))
        self.ea_vars["restart_stagnation"].set("25" if params.restart_stagnation is None else str(params.restart_stagnation))
        self.ea_bools["enable_restart"].set(params.restart_stagnation is not None)
        self.ea_bools["use_repair"].set(params.use_repair)
        self.ea_bools["use_adaptive_sigma"].set(params.use_adaptive_sigma)
        self.ea_bools["use_adaptive_mutation"].set(params.use_adaptive_mutation)

        for idx, (b_key, w_key) in enumerate((("mut_a", "w_a"), ("mut_b", "w_b"), ("mut_c", "w_c"), ("mut_d", "w_d"))):
            w = float(params.mutation_weights[idx])
            self.ea_bools[b_key].set(w > 0.0)
            self.ea_vars[w_key].set(f"{w:.2f}")

    def _collect_hall_config(self) -> HallConfig:
        length = _parse_float(self.hall_vars["length"].get(), 40.0, "Dlugosc L", 4.0, 200.0)
        width = _parse_float(self.hall_vars["width"].get(), 24.0, "Szerokosc W", 4.0, 200.0)
        height = _parse_float(self.hall_vars["height"].get(), 6.0, "Wysokosc H", 2.5, 30.0)
        work_plane_height = _parse_float(self.hall_vars["work_plane_height"].get(), 0.8, "Wysokosc h_r", 0.0, height - 0.5)
        radius = _parse_float(self.hall_vars["radius"].get(), 12.0, "Promien R", 2.0, 100.0)
        step_p = _parse_float(self.hall_vars["step_p"].get(), 4.0, "Krok step_p", 1.0, min(length, width))
        step_i = _parse_float(self.hall_vars["step_i"].get(), 2.0, "Krok step_i", 0.5, min(length, width))
        mf = _parse_float(self.hall_vars["maintenance_factor"].get(), 0.85, "MF", 0.2, 1.0)
        budget = _parse_float(self.hall_vars["budget"].get(), 36000.0, "Budzet B", 100.0)
        p_max = _parse_int(self.hall_vars["p_max"].get(), 38, "Limit P_max", 1, 5000)
        annual_hours = _parse_float(self.hall_vars["annual_hours"].get(), 4000.0, "Godziny h", 1.0, 8760.0)
        energy_price = _parse_float(self.hall_vars["energy_price"].get(), 0.85, "Cena energii c_e", 0.01)
        alpha = _parse_float(self.hall_vars["alpha"].get(), 1.0, "alpha", 0.0)
        beta = _parse_float(self.hall_vars["beta"].get(), 3.0, "beta", 0.0)
        gamma = _parse_float(self.hall_vars["gamma"].get(), 0.02, "gamma", 0.0)

        xs_p = np.arange(step_p / 2.0, length, step_p, dtype=np.float32)
        ys_p = np.arange(step_p / 2.0, width, step_p, dtype=np.float32)
        expected_shape = (ys_p.size, xs_p.size)
        if self.zone_grid.shape != expected_shape:
            self._resize_zone_grid(expected_shape)

        valid_ids = {z.zone_id for z in self.zones}
        fallback_id = self.zones[0].zone_id
        cleaned = np.where(np.isin(self.zone_grid, list(valid_ids)), self.zone_grid, fallback_id)
        self.zone_grid = cleaned.astype(np.int16)

        return HallConfig(
            length=length,
            width=width,
            height=height,
            work_plane_height=work_plane_height,
            radius=radius,
            step_p=step_p,
            step_i=step_i,
            maintenance_factor=mf,
            budget=budget,
            p_max=p_max,
            annual_hours=annual_hours,
            energy_price=energy_price,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            zones=tuple(self.zones),
            zone_grid_p=tuple(tuple(int(v) for v in row) for row in self.zone_grid),
        )

    def _collect_ea_params(self) -> EAParams:
        w_a = _parse_float(self.ea_vars["w_a"].get(), 0.30, "Waga mutacji A", 0.0) if self.ea_bools["mut_a"].get() else 0.0
        w_b = _parse_float(self.ea_vars["w_b"].get(), 0.20, "Waga mutacji B", 0.0) if self.ea_bools["mut_b"].get() else 0.0
        w_c = _parse_float(self.ea_vars["w_c"].get(), 0.35, "Waga mutacji C", 0.0) if self.ea_bools["mut_c"].get() else 0.0
        w_d = _parse_float(self.ea_vars["w_d"].get(), 0.15, "Waga mutacji D", 0.0) if self.ea_bools["mut_d"].get() else 0.0

        pm_raw = self.ea_vars["mutation_prob"].get().strip()
        mutation_prob = None if pm_raw == "" else _parse_float(pm_raw, 0.02, "p_m", 0.0, 1.0)

        restart_stagnation = (
            _parse_int(self.ea_vars["restart_stagnation"].get(), 25, "Restart stagnacja", 2, 1000)
            if self.ea_bools["enable_restart"].get()
            else None
        )

        return EAParams(
            population_size=_parse_int(self.ea_vars["population_size"].get(), 100, "Populacja N", 4, 2000),
            heuristic_ratio=_parse_float(self.ea_vars["heuristic_ratio"].get(), 0.30, "Udzial heurystyczny", 0.0, 1.0),
            max_generations=_parse_int(self.ea_vars["max_generations"].get(), 500, "Epoki G_max", 1, 10000),
            stagnation_limit=_parse_int(self.ea_vars["stagnation_limit"].get(), 50, "Limit stagnacji", 1, 10000),
            crossover_prob=_parse_float(self.ea_vars["crossover_prob"].get(), 0.80, "p_c", 0.0, 1.0),
            blx_alpha=_parse_float(self.ea_vars["blx_alpha"].get(), 0.25, "BLX-alpha", 0.0, 1.0),
            tournament_k=_parse_int(self.ea_vars["tournament_k"].get(), 3, "Turniej k", 1, 50),
            elitism_ratio=_parse_float(self.ea_vars["elitism_ratio"].get(), 0.05, "Elitaryzm", 0.0, 0.5),
            lambda_e_0=_parse_float(self.ea_vars["lambda_e_0"].get(), 5e4, "lambda_E0", 0.0),
            lambda_cri_0=_parse_float(self.ea_vars["lambda_cri_0"].get(), 5e4, "lambda_CRI0", 0.0),
            lambda_cct_0=_parse_float(self.ea_vars["lambda_cct_0"].get(), 5e4, "lambda_CCT0", 0.0),
            lambda_q_0=_parse_float(self.ea_vars["lambda_q_0"].get(), 5e4, "lambda_Q0", 0.0),
            lambda_bp_0=_parse_float(self.ea_vars["lambda_bp_0"].get(), 1e5, "lambda_BP0", 0.0),
            penalty_growth=_parse_float(self.ea_vars["penalty_growth"].get(), 4.0, "penalty_growth", 0.0, 20.0),
            seed=_parse_int(self.ea_vars["seed"].get(), 42, "seed"),
            mutation_prob=mutation_prob,
            sigma_init=_parse_float(self.ea_vars["sigma_init"].get(), 0.15, "sigma_init", 0.001, 1.0),
            sigma_min=_parse_float(self.ea_vars["sigma_min"].get(), 0.03, "sigma_min", 0.001, 1.0),
            stagnation_boost_epochs=_parse_int(self.ea_vars["stagnation_boost_epochs"].get(), 15, "stagnation_boost_epochs", 1, 1000),
            mutation_boost_factor=_parse_float(self.ea_vars["mutation_boost_factor"].get(), 2.0, "mutation_boost_factor", 1.0, 10.0),
            improvement_tol=_parse_float(self.ea_vars["improvement_tol"].get(), 1e-3, "improvement_tol", 0.0),
            selection_method=self.ea_vars["selection_method"].get(),
            crossover_method=self.ea_vars["crossover_method"].get(),
            mutation_weights=(w_a, w_b, w_c, w_d),
            use_repair=self.ea_bools["use_repair"].get(),
            use_adaptive_sigma=self.ea_bools["use_adaptive_sigma"].get(),
            use_adaptive_mutation=self.ea_bools["use_adaptive_mutation"].get(),
            restart_stagnation=restart_stagnation,
            restart_keep_ratio=_parse_float(self.ea_vars["restart_keep_ratio"].get(), 0.15, "restart_keep_ratio", 0.02, 0.8),
        )

    def _resize_zone_grid(self, new_shape: tuple[int, int]) -> None:
        new_rows, new_cols = new_shape
        old_rows, old_cols = self.zone_grid.shape
        resized = np.full((new_rows, new_cols), self.zones[0].zone_id, dtype=np.int16)
        r_copy = min(old_rows, new_rows)
        c_copy = min(old_cols, new_cols)
        resized[:r_copy, :c_copy] = self.zone_grid[:r_copy, :c_copy]
        self.zone_grid = resized

    def _on_generate_grid(self) -> None:
        try:
            hall = self._collect_hall_config()
            self._populate_hall_fields(hall)
            self._draw_zone_editor_grid()
            rows, cols = self.zone_grid.shape
            self.status_var.set(f"Wygenerowano siatke montazowa {rows}x{cols} ({rows * cols} pkt) dla hali {hall.length:.1f}x{hall.width:.1f} m.")
        except Exception as exc:
            messagebox.showerror("Blad parametrow hali", str(exc))

    def _refresh_zone_tree(self) -> None:
        for item in self.zone_tree.get_children():
            self.zone_tree.delete(item)
        for z in self.zones:
            self.zone_tree.insert(
                "",
                "end",
                iid=str(z.zone_id),
                values=(
                    z.zone_id,
                    z.name,
                    f"{z.e_min:.0f}/{z.e_ref:.0f}",
                    f"{z.cri_min:.0f}",
                    f"{z.cct_min:.0f}-{z.cct_max:.0f}",
                    f"{z.weight:.1f}",
                ),
            )
        if str(self.active_zone_id) in self.zone_tree.get_children():
            self.zone_tree.selection_set(str(self.active_zone_id))
        elif self.zones:
            self.active_zone_id = self.zones[0].zone_id
            self.zone_tree.selection_set(str(self.active_zone_id))
        self._update_active_zone_label()

    def _update_active_zone_label(self) -> None:
        z_map = {z.zone_id: z for z in self.zones}
        z = z_map.get(self.active_zone_id, self.zones[0])
        self.active_zone_lbl.configure(text=f"Aktywny pedzel: [{z.zone_id}] {z.name}")

    def _on_zone_select(self, _event=None) -> None:
        sel = self.zone_tree.selection()
        if not sel:
            return
        z_id = int(sel[0])
        self.active_zone_id = z_id
        self._update_active_zone_label()
        z_map = {z.zone_id: z for z in self.zones}
        if z_id in z_map:
            z = z_map[z_id]
            self.zone_form_vars["name"].set(z.name)
            self.zone_form_vars["e_min"].set(str(z.e_min))
            self.zone_form_vars["e_ref"].set(str(z.e_ref))
            self.zone_form_vars["e_aw"].set(str(z.e_aw))
            self.zone_form_vars["cri_min"].set(str(z.cri_min))
            self.zone_form_vars["cct_min"].set(str(z.cct_min))
            self.zone_form_vars["cct_max"].set(str(z.cct_max))
            self.zone_form_vars["weight"].set(str(z.weight))

    def _read_zone_form(self, zone_id: int) -> ZoneSpec:
        name = self.zone_form_vars["name"].get().strip() or f"Strefa {zone_id}"
        e_min = _parse_float(self.zone_form_vars["e_min"].get(), 300.0, "E_min", 20.0, 2000.0)
        e_ref = _parse_float(self.zone_form_vars["e_ref"].get(), max(350.0, e_min + 50.0), "E_ref", e_min, 2500.0)
        e_aw = _parse_float(self.zone_form_vars["e_aw"].get(), round(0.4 * e_min, 1), "E_aw", 10.0, e_min)
        cri_min = _parse_float(self.zone_form_vars["cri_min"].get(), 80.0, "CRI_min", 50.0, 99.0)
        cct_min = _parse_float(self.zone_form_vars["cct_min"].get(), 3800.0, "CCT_min", 2000.0, 7000.0)
        cct_max = _parse_float(self.zone_form_vars["cct_max"].get(), max(5000.0, cct_min + 400.0), "CCT_max", cct_min, 8000.0)
        weight = _parse_float(self.zone_form_vars["weight"].get(), 1.5, "Waga w_i", 0.1, 20.0)
        length = _parse_float(self.hall_vars["length"].get(), 40.0, "L", 4.0)
        return ZoneSpec(zone_id, name, 0.0, length, e_min, e_ref, e_aw, cri_min, cct_min, cct_max, weight)

    def _on_add_zone(self) -> None:
        try:
            new_id = max((z.zone_id for z in self.zones), default=-1) + 1
            spec = self._read_zone_form(new_id)
            self.zones.append(spec)
            self.zone_colors[new_id] = ZONE_PALETTE[new_id % len(ZONE_PALETTE)]
            self.active_zone_id = new_id
            self._refresh_zone_tree()
            self._draw_zone_editor_grid()
            self.status_var.set(f"Dodano strefe [{new_id}] {spec.name}. Zaznacz ja na siatce hali.")
        except Exception as exc:
            messagebox.showerror("Blad strefy", str(exc))

    def _on_update_zone(self) -> None:
        sel = self.zone_tree.selection()
        if not sel:
            return
        try:
            z_id = int(sel[0])
            spec = self._read_zone_form(z_id)
            self.zones = [spec if z.zone_id == z_id else z for z in self.zones]
            self._refresh_zone_tree()
            self._draw_zone_editor_grid()
        except Exception as exc:
            messagebox.showerror("Blad strefy", str(exc))

    def _on_delete_zone(self) -> None:
        if len(self.zones) <= 1:
            messagebox.showwarning("Strefy", "Hala musi posiadac co najmniej jedna strefe.")
            return
        sel = self.zone_tree.selection()
        if not sel:
            return
        z_id = int(sel[0])
        self.zones = [z for z in self.zones if z.zone_id != z_id]
        fallback_id = self.zones[0].zone_id
        self.zone_grid[self.zone_grid == z_id] = fallback_id
        self.active_zone_id = fallback_id
        self._refresh_zone_tree()
        self._draw_zone_editor_grid()

    def _on_fill_all_zone(self) -> None:
        self.zone_grid[:, :] = self.active_zone_id
        self._draw_zone_editor_grid()

    def _on_reset_stripes(self) -> None:
        rows, cols = self.zone_grid.shape
        n_z = len(self.zones)
        for c in range(cols):
            z_idx = min(n_z - 1, int(c * n_z / max(cols, 1)))
            self.zone_grid[:, c] = self.zones[z_idx].zone_id
        self._draw_zone_editor_grid()

    def _draw_zone_editor_grid(self) -> None:
        canvas = self.editor_canvas
        canvas.delete("all")
        cw = max(canvas.winfo_width(), 400)
        ch = max(canvas.winfo_height(), 320)

        rows, cols = self.zone_grid.shape
        pad_l, pad_r, pad_t, pad_b = 46, 20, 26, 62
        avail_w = max(cw - pad_l - pad_r, 80)
        avail_h = max(ch - pad_t - pad_b, 80)

        cell_size = min(avail_w / max(cols, 1), avail_h / max(rows, 1))
        grid_w = cell_size * cols
        grid_h = cell_size * rows
        x0 = pad_l + (avail_w - grid_w) / 2.0
        y0 = pad_t + (avail_h - grid_h) / 2.0
        self._editor_cell_meta = {"x0": x0, "y0": y0, "cell": cell_size, "rows": rows, "cols": cols}

        try:
            length = _parse_float(self.hall_vars["length"].get(), 40.0, "L")
            width = _parse_float(self.hall_vars["width"].get(), 24.0, "W")
        except ValueError:
            length, width = 40.0, 24.0

        z_map = {z.zone_id: z for z in self.zones}
        for r in range(rows):
            for c in range(cols):
                z_id = int(self.zone_grid[r, c])
                color = self.zone_colors.get(z_id, "#cccccc")
                cx1 = x0 + c * cell_size
                cy1 = y0 + (rows - 1 - r) * cell_size
                cx2 = cx1 + cell_size
                cy2 = cy1 + cell_size
                canvas.create_rectangle(cx1, cy1, cx2, cy2, fill=color, outline="#ffffff", width=1)
                if cell_size >= 24:
                    canvas.create_text(
                        (cx1 + cx2) / 2.0,
                        (cy1 + cy2) / 2.0,
                        text=f"S{z_id}",
                        fill="#111111",
                        font=("Segoe UI", 8, "bold"),
                    )

        canvas.create_rectangle(x0, y0, x0 + grid_w, y0 + grid_h, outline="#222222", width=2)
        canvas.create_text(x0 + grid_w / 2.0, y0 - 12, text=f"Hala {length:.1f} m x {width:.1f} m | Siatka montazowa: {rows} x {cols} ({rows * cols} pkt)", font=("Segoe UI", 9, "bold"))
        canvas.create_text(x0, y0 + grid_h + 12, text="0 m", anchor="w", font=("Segoe UI", 8))
        canvas.create_text(x0 + grid_w, y0 + grid_h + 12, text=f"{length:.1f} m", anchor="e", font=("Segoe UI", 8))
        canvas.create_text(x0 - 8, y0 + grid_h, text="0 m", anchor="e", font=("Segoe UI", 8))
        canvas.create_text(x0 - 8, y0, text=f"{width:.1f} m", anchor="e", font=("Segoe UI", 8))

        lx = x0
        ly = y0 + grid_h + 32
        for z in self.zones:
            col = self.zone_colors.get(z.zone_id, "#cccccc")
            canvas.create_rectangle(lx, ly - 6, lx + 14, ly + 6, fill=col, outline="#333333")
            txt = f"S{z.zone_id}: {z.name} ({z.e_min:.0f} lx)"
            tid = canvas.create_text(lx + 18, ly, text=txt, anchor="w", font=("Segoe UI", 8))
            bbox = canvas.bbox(tid)
            lx = (bbox[2] + 14) if bbox else (lx + 120)
            if lx > cw - 100:
                lx = x0
                ly += 18

    def _canvas_to_grid_rc(self, x: float, y: float) -> tuple[int, int] | None:
        meta = self._editor_cell_meta
        if not meta:
            return None
        cell = meta["cell"]
        rows = int(meta["rows"])
        cols = int(meta["cols"])
        c = int((x - meta["x0"]) // cell)
        r_top = int((y - meta["y0"]) // cell)
        r = rows - 1 - r_top
        if 0 <= r < rows and 0 <= c < cols:
            return r, c
        return None

    def _on_editor_paint(self, event) -> None:
        rc = self._canvas_to_grid_rc(event.x, event.y)
        if rc is None:
            return
        r, c = rc
        rows, cols = self.zone_grid.shape
        brush = self.brush_size_var.get()
        changed = False
        for dr in range(brush):
            for dc in range(brush):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and self.zone_grid[nr, nc] != self.active_zone_id:
                    self.zone_grid[nr, nc] = self.active_zone_id
                    changed = True
        if changed:
            self._draw_zone_editor_grid()

    def _on_editor_hover(self, event) -> None:
        rc = self._canvas_to_grid_rc(event.x, event.y)
        if rc is None:
            return
        r, c = rc
        z_id = int(self.zone_grid[r, c])
        z_map = {z.zone_id: z for z in self.zones}
        z = z_map.get(z_id, self.zones[0])
        try:
            step_p = _parse_float(self.hall_vars["step_p"].get(), 4.0, "step_p")
        except ValueError:
            step_p = 4.0
        x_m = (c + 0.5) * step_p
        y_m = (r + 0.5) * step_p
        self.editor_hover_var.set(
            f"Punkt ({r}, {c}) | x={x_m:.1f} m, y={y_m:.1f} m | Strefa S{z.zone_id}: {z.name} "
            f"(E_min={z.e_min:.0f} lx, CRI>={z.cri_min:.0f}, CCT={z.cct_min:.0f}-{z.cct_max:.0f} K)"
        )

    def _refresh_catalog_tree(self) -> None:
        for item in self.catalog_tree.get_children():
            self.catalog_tree.delete(item)
        query = self.cat_filter_var.get().strip().lower()
        shown = 0
        for t in range(1, self.catalog.num_types + 1):
            name = self.catalog.names[t]
            if query and query not in name.lower():
                continue
            p_w = float(self.catalog.p_t[t])
            flux = float(self.catalog.flux_t[t])
            eff = flux / max(p_w, 1e-6)
            self.catalog_tree.insert(
                "",
                "end",
                iid=str(t),
                values=(
                    t,
                    name,
                    f"{self.catalog.c_t[t]:.0f}",
                    f"{p_w:.0f}",
                    f"{flux:.0f}",
                    f"{eff:.1f}",
                    f"{self.catalog.cri_t[t]:.0f}",
                    f"{self.catalog.cct_t[t]:.0f}",
                    f"{self.catalog.u_min_t[t]:.2f}",
                    f"{self.catalog.beam_m_t[t]:.2f}",
                ),
            )
            shown += 1
        self.cat_count_var.set(f"Oprawy: {shown}/{self.catalog.num_types}")

    def _on_add_fixture(self) -> None:
        try:
            name = self.fix_vars["name"].get().strip() or f"Custom LED #{self.catalog.num_types + 1}"
            c_t = _parse_float(self.fix_vars["c_t"].get(), 850.0, "Cena c_t", 10.0)
            p_t = _parse_float(self.fix_vars["p_t"].get(), 150.0, "Moc p_t", 5.0)
            flux_t = _parse_float(self.fix_vars["flux_t"].get(), 24000.0, "Strumien", 500.0)
            cri_t = _parse_float(self.fix_vars["cri_t"].get(), 85.0, "CRI", 50.0, 100.0)
            cct_t = _parse_float(self.fix_vars["cct_t"].get(), 4500.0, "CCT", 2000.0, 8000.0)
            u_min_t = _parse_float(self.fix_vars["u_min_t"].get(), 0.10, "u_min", 0.0, 1.0)
            beam_m_t = _parse_float(self.fix_vars["beam_m_t"].get(), 1.4, "Optyka m_t", 0.2, 6.0)
            self.catalog = add_fixture(self.catalog, name, c_t, p_t, flux_t, cri_t, cct_t, u_min_t, beam_m_t)
            for v in self.fix_vars.values():
                v.set("")
            self._refresh_catalog_tree()
            self.status_var.set(f"Dodano oprawe '{name}'. Lacznie opraw: {self.catalog.num_types}.")
        except Exception as exc:
            messagebox.showerror("Blad dodawania oprawy", str(exc))

    def _on_remove_fixture(self) -> None:
        sel = self.catalog_tree.selection()
        if not sel:
            return
        try:
            self.catalog = remove_fixture(self.catalog, int(sel[0]))
            self._refresh_catalog_tree()
        except Exception as exc:
            messagebox.showerror("Blad usuwania oprawy", str(exc))

    def _on_load_extended_catalog(self) -> None:
        self.catalog = create_extended_catalog()
        self._refresh_catalog_tree()
        self.status_var.set(f"Zaladowano pelny katalog ({self.catalog.num_types} opraw).")

    def _on_load_compact_catalog(self) -> None:
        self.catalog = create_compact_catalog()
        self._refresh_catalog_tree()
        self.status_var.set(f"Zaladowano katalog bazowy ({self.catalog.num_types} oprawy).")

    def _on_load_catalog_json(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            self.catalog = load_catalog_from_json(path)
            self._refresh_catalog_tree()
            self.status_var.set(f"Wczytano katalog ({self.catalog.num_types} opraw) z {Path(path).name}.")
        except Exception as exc:
            messagebox.showerror("Blad odczytu katalogu", str(exc))

    def _on_save_catalog_json(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            save_catalog_to_json(self.catalog, path)
            self.status_var.set(f"Zapisano katalog opraw do {Path(path).name}.")
        except Exception as exc:
            messagebox.showerror("Blad zapisu katalogu", str(exc))

    def _on_load_preset(self) -> None:
        preset = self.preset_var.get()
        hall, catalog, params = generate_test_instance(preset, extended_catalog=True)
        self.catalog = catalog
        self.zones = list(hall.zones)
        self.zone_colors = {z.zone_id: ZONE_PALETTE[i % len(ZONE_PALETTE)] for i, z in enumerate(self.zones)}
        self.active_zone_id = self.zones[0].zone_id
        self.zone_grid = _build_default_zone_grid(hall)
        self._populate_hall_fields(hall)
        self._populate_ea_fields(params)
        self._refresh_zone_tree()
        self._refresh_catalog_tree()
        self._draw_zone_editor_grid()
        self.status_var.set(f"Zaladowano preset '{preset}'.")

    def _on_load_json(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            hall, catalog, params = load_instance(path)
            self.catalog = catalog
            self.zones = list(hall.zones)
            self.zone_colors = {z.zone_id: ZONE_PALETTE[i % len(ZONE_PALETTE)] for i, z in enumerate(self.zones)}
            self.active_zone_id = self.zones[0].zone_id
            self.zone_grid = _build_default_zone_grid(hall)
            self._populate_hall_fields(hall)
            self._populate_ea_fields(params)
            self._refresh_zone_tree()
            self._refresh_catalog_tree()
            self._draw_zone_editor_grid()
            self.status_var.set(f"Wczytano instancje z {Path(path).name}.")
        except Exception as exc:
            messagebox.showerror("Blad wczytywania JSON", str(exc))

    def _on_save_json(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            hall = self._collect_hall_config()
            params = self._collect_ea_params()
            save_instance(path, hall, self.catalog, params)
            self.status_var.set(f"Zapisano instancje do {Path(path).name}.")
        except Exception as exc:
            messagebox.showerror("Blad zapisu JSON", str(exc))

    def _on_run_ea(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        try:
            hall = self._collect_hall_config()
            params = self._collect_ea_params()
            photometry = build_photometry_model(hall, self.catalog)
        except Exception as exc:
            messagebox.showerror("Blad konfiguracji", str(exc))
            return

        self.run_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.progress_var.set(0.0)
        self.status_var.set("Uruchamianie algorytmu ewolucyjnego...")
        self._stop_event = threading.Event()
        catalog_snapshot = self.catalog

        def progress_cb(gen: int, max_gen: int, best_eval: EvalResult, _history: RunHistory) -> None:
            if gen % max(1, max_gen // 40) == 0 or gen == max_gen:
                pct = 100.0 * gen / max(max_gen, 1)
                msg = (
                    f"Epoka {gen}/{max_gen} | best fitness={best_eval.fitness:.1f} | "
                    f"F(X)={best_eval.objective:.1f} | dopuszcz.={best_eval.constraints.is_feasible}"
                )
                self.after(0, lambda p=pct, m=msg: (self.progress_var.set(p), self.status_var.set(m)))

        def worker() -> None:
            try:
                engine = EvolutionaryEngine(hall, catalog_snapshot, photometry, params)
                result = engine.run(progress_callback=progress_cb, stop_event=self._stop_event)
                self.after(0, lambda: self._on_ea_finished(result, hall, catalog_snapshot, photometry, params))
            except Exception as exc:
                self.after(0, lambda e=exc: self._on_ea_failed(e))

        self._worker_thread = threading.Thread(target=worker, daemon=True)
        self._worker_thread.start()

    def _on_stop_ea(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
            self.status_var.set("Zatrzymywanie po biezacej epoce...")

    def _on_ea_failed(self, exc: Exception) -> None:
        self.run_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status_var.set("Blad podczas wykonania AE.")
        messagebox.showerror("Blad wykonania AE", str(exc))

    def _on_ea_finished(
        self,
        result: RunResult,
        hall: HallConfig,
        catalog: FixtureCatalog,
        photometry: PhotometryModel,
        params: EAParams,
    ) -> None:
        self.run_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.progress_var.set(100.0)

        self.last_result = result
        self.last_hall = hall
        self.last_catalog = catalog
        self.last_photometry = photometry
        self.last_params = params

        b = result.best_eval
        self.kpi_var.set(
            f"Dopuszczalne: {'TAK' if b.constraints.is_feasible else 'NIE'} | "
            f"F(X)={b.objective:.1f} | Fitness={b.fitness:.1f} | "
            f"CAPEX={b.c_inv:.0f}/{hall.budget:.0f} PLN | "
            f"OPEX={b.c_energ:.0f} PLN/rok | Oprawy={b.active_count}/{hall.p_max} | "
            f"Czas={result.stats.total_time_s:.2f} s"
        )
        self.status_var.set(f"Zakonczono po {result.generations_run} epokach ({result.stats.total_time_s:.2f} s).")

        self._update_summary_console(result, hall, catalog, params)
        self._draw_result_grid()
        plot_convergence(result, fig=self.conv_fig)
        self.conv_canvas.draw_idle()
        plot_heatmaps(result.best_chromosome, result.best_eval, hall, catalog, photometry, fig=self.heat_fig)
        self.heat_canvas.draw_idle()
        plot_operator_stats(result, fig=self.ops_fig)
        self.ops_canvas.draw_idle()

        self.notebook.select(3)

    def _update_summary_console(
        self,
        result: RunResult,
        hall: HallConfig,
        catalog: FixtureCatalog,
        params: EAParams,
    ) -> None:
        b = result.best_eval
        ib = result.initial_best_eval
        s = result.stats
        c = b.constraints
        off_n = max(s.offspring_total, 1)

        t_flat = result.best_chromosome.t_grid.ravel()
        u_flat = result.best_chromosome.u_grid.ravel()
        used_lines = []
        for t_raw in np.unique(t_flat):
            t = int(t_raw)
            if t == 0:
                continue
            mask = t_flat == t
            cnt = int(np.count_nonzero(mask))
            avg_u = float(np.mean(u_flat[mask])) * 100.0
            used_lines.append(
                f"  T{t:02d} {catalog.names[t]}: {cnt} szt., sr. moc {avg_u:.1f}%, "
                f"cena {catalog.c_t[t]:.0f} PLN, CRI={catalog.cri_t[t]:.0f}, CCT={catalog.cct_t[t]:.0f}K"
            )

        lines = [
            "=== WYNIKI OGOLNE PRZEBIEGU AE ===",
            f"Epoki: {result.generations_run}/{params.max_generations}, early_stop={result.stopped_early}",
            f"Dopuszczalne: {c.is_feasible}, fitness={b.fitness:.2f}, F(X)={b.objective:.2f}",
            f"CAPEX={b.c_inv:.1f} PLN (<= {hall.budget:.0f}), OPEX/rok={b.c_energ:.1f} PLN, "
            f"C_nier={b.c_nier:.1f}, oprawy={b.active_count}/{hall.p_max}",
            f"Kary lacznie: {b.penalty_total:.2f}",
            "",
            "=== POROWNANIE: START P(0) vs NAJLEPSZE ===",
            f"Start P(0): dopuszczalne={ib.constraints.is_feasible}, fitness={ib.fitness:.2f}, F(X)={ib.objective:.2f}, oprawy={ib.active_count}",
            f"Najlepsze:  dopuszczalne={c.is_feasible}, fitness={b.fitness:.2f}, F(X)={b.objective:.2f}, oprawy={b.active_count}",
            f"Poprawa fitness: {(1.0 - b.fitness / max(ib.fitness, 1e-9)) * 100.0:.2f}%",
            "",
            "=== RAPORT OGRANICZEN ===",
            f"E_min: {c.e_ok} (naruszen: {c.e_violated_points}, k_e={c.k_e:.5f})",
            f"CRI:   {c.cri_ok} (naruszen: {c.cri_violated_points}, k_cri={c.k_cri:.5f})",
            f"CCT:   {c.cct_ok} (naruszen: {c.cct_violated_points}, k_cct={c.k_cct:.5f})",
            f"Awaria N-1: {c.emergency_ok} (naruszen: {c.emergency_violated_points}, k_q={c.k_q:.5f})",
            f"Budzet: {c.budget_ok} | Limit opraw: {c.count_ok} | Sciemnianie: {c.dimming_ok} | Nieoswietlone: {c.unlit_points}",
            "",
            "=== EFEKTYWNOSC ELEMENTOW ALGORYTMU ===",
            f"Konfiguracja: selekcja={params.selection_method}, krzyzowanie={params.crossover_method}, repair={params.use_repair}",
            f"Pierwsze dopuszczalne: {s.first_feasible_gen if s.first_feasible_gen is not None else 'brak'}",
            f"Epoki z poprawa: {s.improvement_epochs} | Podbicia mutacji: {s.mutation_boost_epochs} | Restarty: {list(s.restart_epochs)}",
            f"Oceny f. celu: {s.evaluations_count} ({s.evaluation_time_s:.3f} s) | Calkowity czas: {s.total_time_s:.3f} s | Pamiec peak: {s.peak_memory_kb:.1f} KB",
            f"Mutacje (A/B/C/D): {s.mutation_op_counts} ({s.mutation_time_s:.3f} s)",
            f"Naprawa: aktywowana {s.repair_triggered}/{s.repair_calls} razy, usunieto {s.repair_fixtures_removed} opraw ({s.repair_time_s:.3f} s)",
            f"Potomstwo lepsze od sr. rodzicow: {s.offspring_better_than_parents_avg}/{s.offspring_total} ({100.0 * s.offspring_better_than_parents_avg / off_n:.1f}%)",
            f"Potomstwo lepsze od najl. rodzica: {s.offspring_better_than_best_parent}/{s.offspring_total} ({100.0 * s.offspring_better_than_best_parent / off_n:.1f}%)",
            f"Potomstwo dopuszczalne: {s.offspring_feasible_count}/{s.offspring_total} ({100.0 * s.offspring_feasible_count / off_n:.1f}%)",
            "",
            "=== ZASTOSOWANE OPRAWY ===",
            *(used_lines or ["  Brak zamontowanych opraw."]),
        ]

        self.summary_text.configure(state="normal")
        self.summary_text.delete("1.0", "end")
        self.summary_text.insert("1.0", "\n".join(lines))
        self.summary_text.configure(state="disabled")

    def _draw_result_grid(self) -> None:
        canvas = self.result_canvas
        canvas.delete("all")
        self._result_cell_rects.clear()
        if self.last_result is None or self.last_hall is None or self.last_photometry is None:
            canvas.create_text(220, 120, text="Uruchom algorytm AE, aby zobaczyc rozmieszczenie opraw.", fill="#666666")
            return

        hall = self.last_hall
        phot = self.last_photometry
        chrom = self.last_result.best_chromosome
        rows, cols = phot.grid_shape_p
        z_grid = phot.zone_id_p.reshape(rows, cols)

        cw = max(canvas.winfo_width(), 420)
        ch = max(canvas.winfo_height(), 320)
        pad_l, pad_r, pad_t, pad_b = 44, 18, 26, 36
        avail_w = max(cw - pad_l - pad_r, 80)
        avail_h = max(ch - pad_t - pad_b, 80)

        cell_size = min(avail_w / max(cols, 1), avail_h / max(rows, 1))
        grid_w = cell_size * cols
        grid_h = cell_size * rows
        x0 = pad_l + (avail_w - grid_w) / 2.0
        y0 = pad_t + (avail_h - grid_h) / 2.0

        unique_types = [int(t) for t in np.unique(chrom.t_grid) if int(t) > 0]
        type_color = {t: FIXTURE_BADGE_COLORS[i % len(FIXTURE_BADGE_COLORS)] for i, t in enumerate(unique_types)}

        for r in range(rows):
            for c in range(cols):
                z_id = int(z_grid[r, c])
                bg = self.zone_colors.get(z_id, "#e5e8e8")
                cx1 = x0 + c * cell_size
                cy1 = y0 + (rows - 1 - r) * cell_size
                cx2 = cx1 + cell_size
                cy2 = cy1 + cell_size
                canvas.create_rectangle(cx1, cy1, cx2, cy2, fill=bg, outline="#ffffff", width=1)
                self._result_cell_rects.append((cx1, cy1, cx2, cy2, r, c))

                t_val = int(chrom.t_grid[r, c])
                if t_val > 0:
                    u_pct = int(round(float(chrom.u_grid[r, c]) * 100.0))
                    mx = (cx1 + cx2) / 2.0
                    my = (cy1 + cy2) / 2.0
                    rad = max(8.0, min(cell_size * 0.34, 18.0))
                    col = type_color[t_val]
                    canvas.create_oval(mx - rad, my - rad, mx + rad, my + rad, fill=col, outline="#111111", width=1.6)
                    if cell_size >= 28:
                        canvas.create_text(mx, my - 1, text=f"T{t_val}", fill="white", font=("Segoe UI", 7, "bold"))
                        canvas.create_text(mx, cy2 - 7, text=f"{u_pct}%", fill="#111111", font=("Segoe UI", 7, "bold"))

        canvas.create_rectangle(x0, y0, x0 + grid_w, y0 + grid_h, outline="#222222", width=2)
        canvas.create_text(
            x0 + grid_w / 2.0,
            y0 - 12,
            text=f"Rozmieszczenie opraw ({chrom.active_count}/{hall.p_max}) - najedz na komorke po szczegoly",
            font=("Segoe UI", 9, "bold"),
        )
        canvas.create_text(x0, y0 + grid_h + 14, text="0 m", anchor="w", font=("Segoe UI", 8))
        canvas.create_text(x0 + grid_w, y0 + grid_h + 14, text=f"{hall.length:.1f} m", anchor="e", font=("Segoe UI", 8))
        canvas.create_text(x0 - 6, y0 + grid_h, text="0 m", anchor="e", font=("Segoe UI", 8))
        canvas.create_text(x0 - 6, y0, text=f"{hall.width:.1f} m", anchor="e", font=("Segoe UI", 8))

    def _on_result_hover(self, event) -> None:
        if self.last_result is None or self.last_hall is None or self.last_photometry is None or self.last_catalog is None:
            return
        cat = self.last_catalog
        hit = None
        for cx1, cy1, cx2, cy2, r, c in self._result_cell_rects:
            if cx1 <= event.x <= cx2 and cy1 <= event.y <= cy2:
                hit = (r, c)
                break
        if hit is None:
            self._hide_result_tooltip()
            return

        r, c = hit
        phot = self.last_photometry
        hall = self.last_hall
        chrom = self.last_result.best_chromosome
        ev_res = self.last_result.best_eval
        p_idx = r * phot.grid_shape_p[1] + c
        px, py = phot.coords_p[p_idx]
        z_id = int(phot.zone_id_p[p_idx])
        z_map = {z.zone_id: z for z in hall.zones}
        z = z_map.get(z_id, hall.zones[0])

        dists_sq = np.sum((phot.coords_i - np.array([px, py], dtype=np.float32)) ** 2, axis=1)
        nearest_i = int(np.argmin(dists_sq))
        e_val = float(ev_res.e_i[nearest_i])
        ew_val = float(ev_res.e_worst[nearest_i])
        cri_val = float(ev_res.cri_i[nearest_i])
        cct_val = float(ev_res.cct_i[nearest_i])

        t_val = int(chrom.t_grid[r, c])
        if t_val > 0:
            u_val = float(chrom.u_grid[r, c])
            fix_block = (
                f"Oprawa: [T{t_val}] {cat.names[t_val]}\n"
                f"Sterowanie u_p: {u_val * 100.0:.1f}% (moc czynna: {float(cat.p_t[t_val]) * u_val:.1f} W / {cat.p_t[t_val]:.0f} W)\n"
                f"Cena: {cat.c_t[t_val]:.0f} PLN | Strumien: {cat.flux_t[t_val]:.0f} lm\n"
                f"CRI: {cat.cri_t[t_val]:.0f} | CCT: {cat.cct_t[t_val]:.0f} K | u_min={cat.u_min_t[t_val]:.2f}, m={cat.beam_m_t[t_val]:.2f}"
            )
        else:
            fix_block = "Oprawa: Brak (punkt wolny)"

        tooltip_text = (
            f"Punkt montazowy ({r}, {c}) | x={px:.1f} m, y={py:.1f} m\n"
            f"Strefa S{z.zone_id}: {z.name}\n"
            f"----------------------------------------\n"
            f"{fix_block}\n"
            f"----------------------------------------\n"
            f"Pomiar lokalny (najblizszy pkt I):\n"
            f"E = {e_val:.1f} lx (norma >= {z.e_min:.0f}, ref {z.e_ref:.0f})\n"
            f"E_worst (N-1) = {ew_val:.1f} lx (norma >= {z.e_aw:.0f})\n"
            f"CRI = {cri_val:.1f} (norma >= {z.cri_min:.0f}) | CCT = {cct_val:.0f} K ([{z.cct_min:.0f}, {z.cct_max:.0f}])"
        )
        self._show_result_tooltip(event.x_root + 16, event.y_root + 16, tooltip_text)

    def _show_result_tooltip(self, x_root: int, y_root: int, text: str) -> None:
        if self._result_tooltip is None:
            tip = tk.Toplevel(self)
            tip.wm_overrideredirect(True)
            tip.attributes("-topmost", True)
            lbl = tk.Label(
                tip,
                text=text,
                justify="left",
                background="#ffffe6",
                foreground="#111111",
                relief="solid",
                borderwidth=1,
                font=("Consolas", 8),
                padx=8,
                pady=6,
            )
            lbl.pack()
            self._result_tooltip = tip
            self._result_tooltip_lbl = lbl
        else:
            self._result_tooltip_lbl.configure(text=text)
        self._result_tooltip.wm_geometry(f"+{x_root}+{y_root}")

    def _hide_result_tooltip(self) -> None:
        if self._result_tooltip is not None:
            self._result_tooltip.destroy()
            self._result_tooltip = None

    def _on_export_plots(self) -> None:
        if self.last_result is None or self.last_hall is None or self.last_photometry is None or self.last_catalog is None:
            messagebox.showinfo("Eksport", "Najpierw uruchom algorytm AE.")
            return
        folder = filedialog.askdirectory(title="Wybierz katalog do zapisu wykresow PNG")
        if not folder:
            return
        out = Path(folder)
        plot_convergence(self.last_result, save_path=out / "convergence.png")
        plot_heatmaps(
            self.last_result.best_chromosome,
            self.last_result.best_eval,
            self.last_hall,
            self.last_catalog,
            self.last_photometry,
            save_path=out / "heatmaps.png",
        )
        plot_operator_stats(self.last_result, save_path=out / "operators.png")
        self.status_var.set(f"Zapisano wykresy PNG w {out}.")

    def _on_export_report(self) -> None:
        if self.last_result is None or self.last_hall is None or self.last_params is None or self.last_catalog is None:
            messagebox.showinfo("Eksport", "Najpierw uruchom algorytm AE.")
            return
        folder = filedialog.askdirectory(title="Wybierz katalog do zapisu raportu JSON i CSV")
        if not folder:
            return
        out = Path(folder)
        save_run_result(out / "result.json", self.last_result, self.last_hall, self.last_catalog, self.last_params)
        export_history_csv(out / "history.csv", self.last_result.history)
        self.status_var.set(f"Zapisano result.json oraz history.csv w {out}.")


def launch_gui() -> None:
    app = LightingEAApp()
    app.mainloop()
