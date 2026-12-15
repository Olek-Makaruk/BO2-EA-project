from pathlib import Path
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import numpy as np

from .engine import RunResult
from .schemas import Chromosome, EvalResult, FixtureCatalog, HallConfig, PhotometryModel


def _draw_zone_boundaries(ax, photometry: PhotometryModel, hall: HallConfig) -> None:
    rows, cols = photometry.grid_shape_i
    z_grid = photometry.zone_id_i.reshape(rows, cols)
    dx = hall.length / cols
    dy = hall.width / rows
    segments = []

    for r in range(rows):
        for c in range(cols - 1):
            if z_grid[r, c] != z_grid[r, c + 1]:
                x = (c + 1) * dx
                segments.append([(x, r * dy), (x, (r + 1) * dy)])
    for r in range(rows - 1):
        for c in range(cols):
            if z_grid[r, c] != z_grid[r + 1, c]:
                y = (r + 1) * dy
                segments.append([(c * dx, y), ((c + 1) * dx, y)])

    if segments:
        lc = LineCollection(segments, colors="white", linewidths=1.5, linestyles="--", alpha=0.9)
        ax.add_collection(lc)


def _overlay_fixtures(
    ax,
    chrom: Chromosome,
    catalog: FixtureCatalog,
    photometry: PhotometryModel,
    show_labels: bool = True,
) -> None:
    t_flat = chrom.t_grid.ravel()
    u_flat = chrom.u_grid.ravel()
    active_idx = np.flatnonzero(t_flat > 0)
    if active_idx.size == 0:
        return

    markers = ("o", "s", "^", "D", "P", "v")
    unique_types = np.unique(t_flat[active_idx])
    for idx_u, t_raw in enumerate(unique_types):
        t = int(t_raw)
        mask = active_idx[t_flat[active_idx] == t]
        pts = photometry.coords_p[mask]
        marker = markers[idx_u % len(markers)]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            marker=marker,
            s=46,
            edgecolors="black",
            facecolors="white",
            linewidths=1.1,
            zorder=5,
            label=f"T{t}: {catalog.names[t][:22]}",
        )
        if show_labels:
            for p_idx in mask:
                x, y = photometry.coords_p[p_idx]
                pct = int(round(float(u_flat[p_idx]) * 100.0))
                ax.text(
                    x,
                    y + 0.55,
                    f"{pct}%",
                    fontsize=6.5,
                    color="black",
                    ha="center",
                    va="bottom",
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.72},
                    zorder=6,
                )


def plot_convergence(
    result: RunResult,
    save_path: str | Path | None = None,
    fig: Figure | None = None,
) -> Figure:
    if fig is None:
        fig = Figure(figsize=(11, 7.5), dpi=110)
    else:
        fig.clear()

    h = result.history
    gens = np.arange(len(h.best_fitness))
    axes = fig.subplots(2, 2)

    ax1 = axes[0, 0]
    ax1.plot(gens, h.best_fitness, label="Best fitness", color="#1f77b4", linewidth=2.0)
    ax1.plot(gens, h.mean_fitness, label="Mean fitness", color="#ff7f0e", linewidth=1.4)
    ax1.plot(gens, h.worst_fitness, label="Worst fitness", color="#d62728", linewidth=1.0, alpha=0.65)
    ax1.set_yscale("log")
    if result.stats.first_feasible_gen is not None:
        ax1.axvline(
            result.stats.first_feasible_gen,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.2,
            label=f"1. dopuszcz. (g={result.stats.first_feasible_gen})",
        )
    for idx_r, rg in enumerate(result.stats.restart_epochs):
        ax1.axvline(
            rg,
            color="#9467bd",
            linestyle=":",
            linewidth=1.1,
            label="Restart" if idx_r == 0 else None,
        )
    ax1.set_title("Przystosowanie populacji (skala log)")
    ax1.set_xlabel("Epoka")
    ax1.set_ylabel("F_oceny(X)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2 = axes[0, 1]
    feas_obj = np.array(h.best_feasible_objective, dtype=np.float64)
    if np.any(np.isfinite(feas_obj)):
        ax2.plot(gens, feas_obj, color="#2ca02c", linewidth=2.0, label="Najlepsze dopuszczalne F(X)")
    else:
        ax2.text(
            0.5,
            0.5,
            "Brak rozwiazan dopuszczalnych",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="#666666",
        )
    ax2.set_xlabel("Epoka")
    ax2.set_ylabel("F(X) dopuszczalne", color="#2ca02c")
    ax2.grid(True, alpha=0.3)
    ax2_twin = ax2.twinx()
    ax2_twin.fill_between(
        gens,
        0,
        np.array(h.feasible_ratio) * 100.0,
        color="#17becf",
        alpha=0.22,
        label="Odsetek dopuszczalnych [%]",
    )
    ax2_twin.plot(gens, np.array(h.feasible_ratio) * 100.0, color="#17becf", linewidth=1.2)
    ax2_twin.set_ylabel("Dopuszczalne [%]", color="#17becf")
    ax2_twin.set_ylim(0, 105)
    ax2.set_title("Jakosc dopuszczalna i odsetek rozwiazan dopuszczalnych")

    ax3 = axes[1, 0]
    ax3.plot(gens, h.diversity, color="#9467bd", linewidth=1.8, label="Roznorodnosc Hamminga")
    ax3.plot(gens, h.unique_ratio, color="#8c564b", linewidth=1.4, linestyle="--", label="Unikalnosc populacji")
    ax3.set_ylim(0, 1.05)
    ax3.set_title("Roznorodnosc i powtorzenia w populacji")
    ax3.set_xlabel("Epoka")
    ax3.set_ylabel("Wskaznik [0-1]")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)

    ax4 = axes[1, 1]
    ax4.plot(gens, h.best_c_inv, label="CAPEX [PLN]", color="#1f77b4", linewidth=1.6)
    ax4.plot(gens, h.best_c_energ, label="OPEX/rok [PLN]", color="#ff7f0e", linewidth=1.6)
    ax4.set_xlabel("Epoka")
    ax4.set_ylabel("Koszt [PLN]")
    ax4.grid(True, alpha=0.3)
    ax4_twin = ax4.twinx()
    ax4_twin.plot(gens, h.best_c_nier, label="C_nier", color="#d62728", linestyle=":", linewidth=1.4)
    ax4_twin.set_ylabel("C_nier", color="#d62728")
    ax4.set_title("Skladowe funkcji celu najlepszego osobnika")
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="lower right")

    fig.tight_layout()
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150, bbox_inches="tight")
    return fig


def plot_heatmaps(
    chrom: Chromosome,
    eval_res: EvalResult,
    hall: HallConfig,
    catalog: FixtureCatalog,
    photometry: PhotometryModel,
    save_path: str | Path | None = None,
    fig: Figure | None = None,
) -> Figure:
    if fig is None:
        fig = Figure(figsize=(12, 8), dpi=110)
    else:
        fig.clear()

    rows, cols = photometry.grid_shape_i
    extent = [0.0, hall.length, 0.0, hall.width]
    panels = [
        ("Natezenie E_i [lx]", eval_res.e_i.reshape(rows, cols), "viridis", True),
        ("Awaryjne E_worst [lx] (N-1)", eval_res.e_worst.reshape(rows, cols), "magma", False),
        ("Oddawanie barw CRI_i [Ra]", eval_res.cri_i.reshape(rows, cols), "plasma", False),
        ("Temperatura barwowa CCT_i [K]", eval_res.cct_i.reshape(rows, cols), "coolwarm", False),
    ]

    axes = fig.subplots(2, 2)
    for ax, (title, data, cmap, show_lbl) in zip(axes.ravel(), panels):
        im = ax.imshow(data, origin="lower", extent=extent, aspect="auto", cmap=cmap)
        _draw_zone_boundaries(ax, photometry, hall)
        _overlay_fixtures(ax, chrom, catalog, photometry, show_labels=show_lbl)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        max_items = min(len(handles), 8)
        fig.legend(
            handles[:max_items],
            labels[:max_items],
            loc="lower center",
            ncol=min(4, max_items),
            fontsize=7.5,
            frameon=True,
        )
        fig.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])
    else:
        fig.tight_layout()

    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150, bbox_inches="tight")
    return fig


def plot_operator_stats(
    result: RunResult,
    save_path: str | Path | None = None,
    fig: Figure | None = None,
) -> Figure:
    if fig is None:
        fig = Figure(figsize=(11, 4.2), dpi=110)
    else:
        fig.clear()

    s = result.stats
    axes = fig.subplots(1, 3)

    ax1 = axes[0]
    labels_op = ["Mut A\n(Mont/Dem)", "Mut B\n(Typ)", "Mut C\n(Gauss)", "Mut D\n(Migr 2D)", "Naprawa\n(aktyw.)"]
    counts_op = list(s.mutation_op_counts) + [s.repair_triggered]
    bars1 = ax1.bar(labels_op, counts_op, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"])
    ax1.set_title("Liczba realizacji operatorow")
    ax1.set_ylabel("Liczba wywolan")
    ax1.tick_params(axis="x", labelsize=8)
    ax1.grid(axis="y", alpha=0.3)
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2.0, b.get_height(), f"{int(b.get_height())}", ha="center", va="bottom", fontsize=7.5)

    ax2 = axes[1]
    total_off = max(s.offspring_total, 1)
    pct_better_avg = 100.0 * s.offspring_better_than_parents_avg / total_off
    pct_better_best = 100.0 * s.offspring_better_than_best_parent / total_off
    pct_worse_avg = 100.0 * s.offspring_worse_than_parents_avg / total_off
    pct_feas = 100.0 * s.offspring_feasible_count / total_off
    labels_q = ["Lepsze\n(sr. rodz.)", "Lepsze\n(najl. rodz.)", "Gorsze\n(sr. rodz.)", "Dopuszcz.\npotomstwo"]
    vals_q = [pct_better_avg, pct_better_best, pct_worse_avg, pct_feas]
    bars2 = ax2.bar(labels_q, vals_q, color=["#2ca02c", "#17becf", "#d62728", "#bcbd22"])
    ax2.set_ylim(0, 108)
    ax2.set_title("Efektywnosc reprodukcji [%]")
    ax2.set_ylabel("Procent potomstwa [%]")
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.grid(axis="y", alpha=0.3)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax3 = axes[2]
    measured = s.evaluation_time_s + s.mutation_time_s + s.crossover_time_s + s.repair_time_s + s.selection_time_s
    other_t = max(0.0, s.total_time_s - measured)
    labels_t = ["Ewal.", "Mut.", "Krzyz.", "Napr.", "Selek.", "Inne"]
    vals_t = [
        s.evaluation_time_s * 1000.0,
        s.mutation_time_s * 1000.0,
        s.crossover_time_s * 1000.0,
        s.repair_time_s * 1000.0,
        s.selection_time_s * 1000.0,
        other_t * 1000.0,
    ]
    bars3 = ax3.bar(labels_t, vals_t, color=["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#7f7f7f"])
    ax3.set_title(f"Czas wykonania (suma: {s.total_time_s:.2f} s)")
    ax3.set_ylabel("Czas [ms]")
    ax3.tick_params(axis="x", labelsize=7.5)
    ax3.grid(axis="y", alpha=0.3)
    for b in bars3:
        ax3.text(b.get_x() + b.get_width() / 2.0, b.get_height(), f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150, bbox_inches="tight")
    return fig


def plot_benchmark_comparison(
    groups: dict[str, list[float]],
    title: str,
    ylabel: str,
    save_path: str | Path | None = None,
) -> Figure:
    fig = Figure(figsize=(9, 5), dpi=120)
    ax = fig.subplots(1, 1)
    names = list(groups.keys())
    data = [groups[k] for k in names]
    ax.boxplot(data, tick_labels=names, showmeans=True)
    for idx, vals in enumerate(data, start=1):
        xs = np.full(len(vals), idx, dtype=np.float64)
        ax.scatter(xs, vals, color="#1f77b4", alpha=0.6, s=24, zorder=4)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150, bbox_inches="tight")
    return fig


def plot_convergence_bands(
    curves: dict[str, list[list[float]]],
    title: str,
    ylabel: str,
    log_scale: bool = True,
    save_path: str | Path | None = None,
) -> Figure:
    fig = Figure(figsize=(9, 5), dpi=120)
    ax = fig.subplots(1, 1)
    for name, runs in curves.items():
        if not runs:
            continue
        max_len = max(len(r) for r in runs)
        padded = np.array([r + [r[-1]] * (max_len - len(r)) for r in runs], dtype=np.float64)
        mean = np.mean(padded, axis=0)
        std = np.std(padded, axis=0)
        xs = np.arange(max_len)
        line, = ax.plot(xs, mean, linewidth=1.8, label=name)
        lower = np.maximum(mean - std, 1e-3) if log_scale else mean - std
        ax.fill_between(xs, lower, mean + std, alpha=0.18, color=line.get_color())
    if log_scale:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("Epoka")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150, bbox_inches="tight")
    return fig
