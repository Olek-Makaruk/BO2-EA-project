from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .engine import RunResult
from .schemas import Chromosome, EvalResult, FixtureCatalog, HallConfig, PhotometryModel

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
    }
)

_FIXTURE_STYLES = {
    1: ("o", "#1f77b4"),
    2: ("s", "#ff7f0e"),
    3: ("^", "#2ca02c"),
    4: ("D", "#d62728"),
}


def _ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def plot_convergence(
    result: RunResult,
    hall: HallConfig,
    save_path: str | Path,
    title: str = "Przebieg zbieżności Algorytmu Ewolucyjnego",
) -> Path:
    out = _ensure_parent(save_path)
    h = result.history
    gens = np.arange(len(h.best_fitness))

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 9.5), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

    # Panel 1: Fitness (best / mean / worst) w skali logarytmicznej
    ax = axes[0]
    best_arr = np.maximum(np.array(h.best_fitness, dtype=np.float64), 1.0)
    mean_arr = np.maximum(np.array(h.mean_fitness, dtype=np.float64), 1.0)
    worst_arr = np.maximum(np.array(h.worst_fitness, dtype=np.float64), 1.0)
    ax.fill_between(gens, best_arr, worst_arr, color="#4c78a8", alpha=0.14, label="Zakres [min, max]")
    ax.plot(gens, mean_arr, color="#f58518", lw=1.6, ls="--", label="Średnie fitness")
    ax.plot(gens, best_arr, color="#1f77b4", lw=2.2, label="Najlepsze fitness")
    for rg in h.restart_generations:
        ax.axvline(rg, color="#d62728", ls=":", lw=1.2, alpha=0.8)
    if h.restart_generations:
        ax.plot([], [], color="#d62728", ls=":", lw=1.2, label="Restart populacji")
    ax.set_yscale("log")
    ax.set_ylabel("Funkcja przystosowania\n$F_{\\mathrm{oceny}}$ (skala log)")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax.set_title("1. Funkcja przystosowania populacji (najlepszy, średnia, najgorszy)", loc="left", fontsize=10)

    # Panel 2: Najlepsza dopuszczalna funkcja celu + odsetek rozwiazan dopuszczalnych
    ax2 = axes[1]
    feas_obj = np.array(h.best_feasible_objective, dtype=np.float64)
    feas_pct = np.array(h.feasible_ratio, dtype=np.float64) * 100.0
    valid = ~np.isnan(feas_obj)
    if np.any(valid):
        ax2.plot(gens[valid], feas_obj[valid], color="#1f77b4", lw=2.2, label="Najlepsze dopuszczalne $F(X)$")
    else:
        ax2.text(
            0.5,
            0.5,
            "Brak rozwiązań dopuszczalnych w przebiegu",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            color="#d62728",
            fontsize=10,
            fontweight="bold",
        )
    ax2.set_ylabel("Dopuszczalne $F(X)$", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.fill_between(gens, 0, feas_pct, color="#2ca02c", alpha=0.18)
    ax2r.plot(gens, feas_pct, color="#2ca02c", lw=1.6, label="Odsetek dopuszczalnych [%]")
    ax2r.set_ylabel("Dopuszczalne w populacji [%]", color="#2ca02c")
    ax2r.set_ylim(-2, 105)
    ax2r.tick_params(axis="y", labelcolor="#2ca02c")
    ax2r.grid(False)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2r.get_legend_handles_labels()
    if lines1 or lines2:
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, fontsize=8.5)
    ax2.set_title("2. Jakość rozwiązań dopuszczalnych i udział rozwiązań dopuszczalnych", loc="left", fontsize=10)

    # Panel 3: Dekompozycja skladnikow funkcji celu
    ax3 = axes[2]
    c_inv_w = hall.alpha * np.array(h.best_c_inv, dtype=np.float64)
    c_en_w = hall.beta * np.array(h.best_c_energ, dtype=np.float64)
    c_nier_w = hall.gamma * np.array(h.best_c_nier, dtype=np.float64)
    ax3.stackplot(
        gens,
        c_inv_w,
        c_en_w,
        c_nier_w,
        labels=[
            f"$\\alpha \\cdot C_{{\\mathrm{{inv}}}}$ (CAPEX, $\\alpha={hall.alpha:g}$)",
            f"$\\beta \\cdot C_{{\\mathrm{{energ}}}}$ (OPEX, $\\beta={hall.beta:g}$)",
            f"$\\gamma \\cdot C_{{\\mathrm{{nier}}}}$ (nierównom., $\\gamma={hall.gamma:g}$)",
        ],
        colors=["#4c78a8", "#f58518", "#54a24b"],
        alpha=0.80,
    )
    ax3.set_xlabel("Epoka $g$")
    ax3.set_ylabel("Ważony koszt [jednostki $F$]")
    ax3.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax3.set_title("3. Dekompozycja funkcji celu $F(X)$ dla lidera epoki", loc="left", fontsize=10)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_population_diagnostics(
    result: RunResult,
    save_path: str | Path,
    title: str = "Dynamika populacji i mechanizmy adaptacyjne AE",
) -> Path:
    out = _ensure_parent(save_path)
    h = result.history
    gens = np.arange(len(h.diversity_hamming))

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.8), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

    # Panel 1: Różnorodność Hamminga
    ax1 = axes[0]
    ax1.plot(gens, h.diversity_hamming, color="#6a3d9a", lw=2.0, label="Średni znormalizowany dystans Hamminga")
    for rg in h.restart_generations:
        ax1.axvline(rg, color="#d62728", ls=":", lw=1.2)
    ax1.set_ylim(-0.02, max(0.85, max(h.diversity_hamming) * 1.1))
    ax1.set_ylabel("Dystans Hamminga\n(siatka typów $t_p$)")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax1.set_title("1. Różnorodność strukturalna populacji", loc="left", fontsize=10)

    # Panel 2: Unikalne vs duplikaty
    ax2 = axes[1]
    ax2.stackplot(
        gens,
        h.unique_count,
        h.duplicate_count,
        labels=["Osobniki unikalne", "Powtórzenia (duplikaty)"],
        colors=["#2ca02c", "#d62728"],
        alpha=0.72,
    )
    ax2.set_ylabel("Liczebność populacji")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax2.set_title("2. Struktura populacji: osobniki unikalne vs powtórzenia", loc="left", fontsize=10)

    # Panel 3: Parametry adaptacyjne (p_m, sigma, s(g))
    ax3 = axes[2]
    ax3.plot(gens, h.mutation_prob, color="#1f77b4", lw=1.8, label="Prawdopodobieństwo mutacji $p_m$")
    ax3.plot(gens, h.sigma, color="#ff7f0e", lw=1.8, ls="--", label="Odchylenie mutacji mocy $\\sigma$")
    ax3.set_xlabel("Epoka $g$")
    ax3.set_ylabel("Wartość $p_m$, $\\sigma$")

    ax3r = ax3.twinx()
    ax3r.spines["top"].set_visible(False)
    ax3r.plot(gens, h.penalty_scale, color="#d62728", lw=1.6, ls="-.", label="Mnożnik kary $s(g)$")
    ax3r.set_ylabel("Skala kar $s(g)$", color="#d62728")
    ax3r.tick_params(axis="y", labelcolor="#d62728")
    ax3r.grid(False)

    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, fontsize=8.5)
    ax3.set_title("3. Adaptacja operatorów i harmonogram dynamicznych kar $s(g)$", loc="left", fontsize=10)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _overlay_hall_elements(
    ax: plt.Axes,
    chromosome: Chromosome,
    hall: HallConfig,
    catalog: FixtureCatalog,
    photometry: PhotometryModel,
    show_power_labels: bool = True,
) -> None:
    # Granice stref
    for z in hall.zones[:-1]:
        ax.axvline(z.x_max, color="white", ls="--", lw=1.4, alpha=0.9)
        ax.axvline(z.x_max, color="black", ls=":", lw=0.8, alpha=0.7)
    for z in hall.zones:
        xm = 0.5 * (z.x_min + z.x_max)
        ax.text(
            xm,
            hall.width - 0.8,
            z.name,
            ha="center",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.55),
        )

    # Zamontowane oprawy
    t_flat = chromosome.t_grid.ravel()
    u_flat = chromosome.u_grid.ravel()
    active_idx = np.flatnonzero(t_flat > 0)
    for idx in active_idx:
        t = int(t_flat[idx])
        u = float(u_flat[idx])
        x, y = float(photometry.coords_p[idx, 0]), float(photometry.coords_p[idx, 1])
        marker, color = _FIXTURE_STYLES.get(t, ("*", "#9467bd"))
        ax.scatter(
            x,
            y,
            marker=marker,
            s=52,
            facecolor=color,
            edgecolor="white",
            linewidth=0.9,
            zorder=5,
        )
        if show_power_labels:
            ax.text(
                x,
                y - 0.85,
                f"{int(round(u * 100))}%",
                ha="center",
                va="top",
                fontsize=6.2,
                color="white",
                fontweight="bold",
                zorder=6,
                bbox=dict(boxstyle="square,pad=0.05", fc="black", ec="none", alpha=0.45),
            )


def plot_hall_heatmaps(
    chromosome: Chromosome,
    eval_result: EvalResult,
    hall: HallConfig,
    catalog: FixtureCatalog,
    photometry: PhotometryModel,
    save_path: str | Path,
    title: str = "Mapy fotometryczne 2D hali produkcyjnej",
) -> Path:
    out = _ensure_parent(save_path)
    shape_i = photometry.grid_shape_i
    extent = [0.0, hall.length, 0.0, hall.width]

    e_map = eval_result.e_i.reshape(shape_i)
    ew_map = eval_result.e_worst.reshape(shape_i)
    cri_map = eval_result.cri_i.reshape(shape_i)
    cct_map = eval_result.cct_i.reshape(shape_i)

    e_viol = eval_result.e_i < photometry.e_min - 1e-6
    ew_viol = eval_result.e_worst < photometry.e_aw - 1e-6
    cri_viol = eval_result.cri_i < photometry.cri_min - 1e-6
    cct_viol = (eval_result.cct_i < photometry.cct_min - 1e-6) | (
        eval_result.cct_i > photometry.cct_max + 1e-6
    )

    panels = [
        (e_map, e_viol, "Natężenie oświetlenia $E_i$ [lx]", "inferno", None, None),
        (ew_map, ew_viol, "Natężenie awaryjne $E_i^{\\mathrm{worst}}$ (N-1) [lx]", "viridis", None, None),
        (cri_map, cri_viol, "Współczynnik oddawania barw $\\mathrm{CRI}_i$ [Ra]", "YlGnBu", 70.0, 96.0),
        (cct_map, cct_viol, "Temperatura barwowa $\\mathrm{CCT}_i$ [K]", "coolwarm", 3800.0, 5200.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    status_txt = "DOPUSZCZALNE" if eval_result.constraints.is_feasible else "NIEDOPUSZCZALNE"
    fig.suptitle(
        f"{title} — {status_txt} | $F(X)={eval_result.objective:,.0f}$, "
        f"CAPEX={eval_result.c_inv:,.0f} PLN, oprawy={eval_result.active_count}/{hall.p_max}",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    show_labels = photometry.num_p <= 80
    for ax, (field_2d, viol_mask, subtitle, cmap, vmin, vmax) in zip(axes.ravel(), panels):
        im = ax.imshow(
            field_2d,
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        _overlay_hall_elements(
            ax, chromosome, hall, catalog, photometry, show_power_labels=show_labels
        )
        if np.any(viol_mask):
            vc = photometry.coords_i[viol_mask]
            ax.scatter(
                vc[:, 0],
                vc[:, 1],
                marker="x",
                s=36,
                color="#ff1744",
                linewidth=1.5,
                zorder=7,
            )
        cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
        cb.ax.tick_params(labelsize=8)
        n_v = int(np.count_nonzero(viol_mask))
        ax.set_title(f"{subtitle} (naruszenia: {n_v})", fontsize=10)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.grid(False)

    # Wspólna legenda typów opraw
    handles = []
    for t in range(1, catalog.num_types + 1):
        marker, color = _FIXTURE_STYLES.get(t, ("*", "#9467bd"))
        cnt = int(np.count_nonzero(chromosome.t_grid == t))
        handles.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                color="w",
                label=f"T{t}: {catalog.names[t]} (szt.: {cnt})",
                markerfacecolor=color,
                markeredgecolor="black",
                markersize=8,
            )
        )
    handles.append(
        Line2D([0], [0], marker="x", color="#ff1744", linestyle="None", markersize=7, label="Punkt z naruszeniem normy")
    )
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5), frameon=True, fontsize=8.5)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_initial_vs_final(
    result: RunResult,
    hall: HallConfig,
    catalog: FixtureCatalog,
    photometry: PhotometryModel,
    save_path: str | Path,
    title: str = "Porównanie rozwiązania startowego i końcowego ($E_i$ oraz kryteria)",
) -> Path:
    out = _ensure_parent(save_path)
    shape_i = photometry.grid_shape_i
    extent = [0.0, hall.length, 0.0, hall.width]

    init_ev = result.initial_best_eval
    fin_ev = result.best_eval
    e_init = init_ev.e_i.reshape(shape_i)
    e_fin = fin_ev.e_i.reshape(shape_i)
    vmax = float(max(e_init.max(), e_fin.max(), 600.0))

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2))
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)

    for ax, chrom, ev, label in [
        (axes[0, 0], result.initial_best_chromosome, init_ev, "Rozwiązanie startowe (epoka 0)"),
        (axes[0, 1], result.best_chromosome, fin_ev, f"Rozwiązanie końcowe (epoka {result.generations_run})"),
    ]:
        im = ax.imshow(
            ev.e_i.reshape(shape_i),
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap="inferno",
            vmin=0.0,
            vmax=vmax,
        )
        _overlay_hall_elements(ax, chrom, hall, catalog, photometry, show_power_labels=False)
        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02, label="$E_i$ [lx]")
        feas_str = "DOPUSZCZALNE" if ev.constraints.is_feasible else "NIEDOPUSZCZALNE"
        ax.set_title(f"{label}\n{feas_str} | $F={ev.objective:,.0f}$, fit={ev.fitness:,.0f}", fontsize=9.8)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.grid(False)

    # Dolny lewy: Składniki funkcji celu
    ax_bl = axes[1, 0]
    cats = ["$\\alpha C_{\\mathrm{inv}}$\n(CAPEX)", "$\\beta C_{\\mathrm{energ}}$\n(OPEX)", "$\\gamma C_{\\mathrm{nier}}$\n(Nierównom.)", "$F(X)$\n(Razem)"]
    v_init = [hall.alpha * init_ev.c_inv, hall.beta * init_ev.c_energ, hall.gamma * init_ev.c_nier, init_ev.objective]
    v_fin = [hall.alpha * fin_ev.c_inv, hall.beta * fin_ev.c_energ, hall.gamma * fin_ev.c_nier, fin_ev.objective]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax_bl.bar(x - w / 2, v_init, width=w, color="#a6bddb", edgecolor="#3690c0", label="Start (epoka 0)")
    b2 = ax_bl.bar(x + w / 2, v_fin, width=w, color="#1f77b4", edgecolor="#08306b", label="Końcowe (AE)")
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax_bl.text(bar.get_x() + bar.get_width() / 2, h_val, f"{h_val:,.0f}", ha="center", va="bottom", fontsize=7.5)
    ax_bl.set_xticks(x)
    ax_bl.set_xticklabels(cats)
    ax_bl.set_ylabel("Wartość [jednostki $F$]")
    ax_bl.set_title("Składniki funkcji celu: start vs koniec", fontsize=10)
    ax_bl.legend(frameon=True, fontsize=8.5)

    # Dolny prawy: Liczba punktów z naruszeniami ograniczeń
    ax_br = axes[1, 1]
    c_labels = ["$E_i < E_{\\min}$", "$E_{\\mathrm{worst}} < E_{\\mathrm{aw}}$", "$\\mathrm{CRI} < \\mathrm{CRI}_{\\min}$", "$\\mathrm{CCT}$ poza zakr."]
    ci = [
        init_ev.constraints.e_violated_points,
        init_ev.constraints.emergency_violated_points,
        init_ev.constraints.cri_violated_points,
        init_ev.constraints.cct_violated_points,
    ]
    cf = [
        fin_ev.constraints.e_violated_points,
        fin_ev.constraints.emergency_violated_points,
        fin_ev.constraints.cri_violated_points,
        fin_ev.constraints.cct_violated_points,
    ]
    x2 = np.arange(len(c_labels))
    ax_br.bar(x2 - w / 2, ci, width=w, color="#fcae91", edgecolor="#cb181d", label="Start (epoka 0)")
    ax_br.bar(x2 + w / 2, cf, width=w, color="#2ca02c", edgecolor="#006d2c", label="Końcowe (AE)")
    for idx_b, (vi, vf) in enumerate(zip(ci, cf)):
        ax_br.text(idx_b - w / 2, vi + 0.5, str(vi), ha="center", va="bottom", fontsize=8)
        ax_br.text(idx_b + w / 2, vf + 0.5, str(vf), ha="center", va="bottom", fontsize=8)
    ax_br.set_xticks(x2)
    ax_br.set_xticklabels(c_labels)
    ax_br.set_ylim(0, max(max(ci + cf), 1) * 1.18 + 0.5)
    ax_br.set_ylabel("Liczba punktów pomiarowych $|I|$")
    ax_br.set_title("Naruszenia ograniczeń fotometrycznych: start vs koniec", fontsize=10)
    ax_br.legend(frameon=True, fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_operator_and_timing_stats(
    result: RunResult,
    save_path: str | Path,
    title: str = "Efektywność operatorów i profil czasowy elementów AE",
) -> Path:
    out = _ensure_parent(save_path)
    t = result.timings
    s = result.operator_stats

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.99)

    # Lewy: Profil czasowy
    stages = [
        ("Ewaluacja", t.evaluation_sec),
        ("Mutacja", t.mutation_sec),
        ("Naprawa", t.repair_sec),
        ("Krzyżowanie", t.crossover_sec),
        ("Diagnostyka", t.diagnostics_sec),
        ("Selekcja", t.selection_sec),
        ("Inicjalizacja", t.init_sec),
    ]
    stages.sort(key=lambda pair: pair[1])
    labels = [p[0] for p in stages]
    vals = [p[1] for p in stages]
    pcts = [100.0 * v / max(t.total_sec, 1e-9) for v in vals]

    bars = ax1.barh(labels, vals, color="#4c78a8", edgecolor="#1f4e79", alpha=0.88)
    for bar, v, p in zip(bars, vals, pcts):
        ax1.text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.3f} s ({p:.1f}%)", va="center", fontsize=8.5)
    ax1.set_xlim(0, max(vals) * 1.32 if max(vals) > 0 else 1.0)
    ax1.set_xlabel("Czas CPU [s]")
    ax1.set_title(
        f"Rozkład czasu obliczeń (razem: {t.total_sec:.2f} s, pam.: {t.estimated_memory_kb:.1f} KB)",
        fontsize=10,
    )

    # Prawy: Statystyki operatorów
    op_labels = [
        "Potomstwo\ndopuszczalne",
        "Poprawa vs\nśr. rodziców",
        "Poprawa vs\nlepszy rodzic",
        "Pogorszenie vs\nśr. rodziców",
        "Interwencje\nnaprawy",
    ]
    op_vals = [
        100.0 * s.offspring_feasible_rate,
        100.0 * s.improved_vs_mean_parent_rate,
        100.0 * s.improved_vs_best_parent_rate,
        100.0 * s.worsened_vs_mean_parent_rate,
        100.0 * (s.repair_triggered / max(s.repair_calls, 1)),
    ]
    colors = ["#2ca02c", "#1f77b4", "#17becf", "#ff7f0e", "#9467bd"]
    b_op = ax2.bar(op_labels, op_vals, color=colors, alpha=0.85, edgecolor="black", linewidth=0.6)
    ax2.tick_params(axis="x", labelsize=8.3)
    for bar, v in zip(b_op, op_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylim(0, max(op_vals) * 1.18 + 5.0)
    ax2.set_ylabel("Udział realizacji [%]")
    ax2.set_title(f"Skuteczność reprodukcji ({s.offspring_evaluated:,} ocen potomstwa)", fontsize=10)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_boxplot_comparison(
    groups: dict[str, list[float]],
    ylabel: str,
    title: str,
    save_path: str | Path,
    reference_line: tuple[float, str] | None = None,
    feasibility_rates: dict[str, float] | None = None,
) -> Path:
    out = _ensure_parent(save_path)
    labels = list(groups.keys())
    data = [groups[k] for k in labels]

    fig, ax = plt.subplots(figsize=(max(7.5, 1.8 * len(labels)), 5.0))
    bp = ax.boxplot(
        data,
        labels=labels,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="#d62728", markeredgecolor="white", markersize=6.5),
        medianprops=dict(color="black", linewidth=1.6),
    )
    palette = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2"]
    for patch, color in zip(bp["boxes"], palette * 3):
        patch.set_facecolor(color)
        patch.set_alpha(0.60)

    rng = np.random.default_rng(0)
    for idx, vals in enumerate(data, start=1):
        if len(vals) == 0:
            continue
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, color="#222222", s=20, alpha=0.65, zorder=4)

    if reference_line is not None:
        ref_val, ref_label = reference_line
        ax.axhline(ref_val, color="#2ca02c", ls="--", lw=1.6, label=ref_label)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    if feasibility_rates is not None:
        ymin, ymax = ax.get_ylim()
        pad = 0.08 * (ymax - ymin) if ymax > ymin else 1.0
        ax.set_ylim(ymin, ymax + pad * 1.4)
        for idx, k in enumerate(labels, start=1):
            rate = feasibility_rates.get(k, 1.0) * 100.0
            ax.text(
                idx,
                ymax + pad * 0.35,
                f"dop.: {rate:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#006d2c" if rate >= 95.0 else "#b30000",
            )

    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_penalty_calibration(
    rows: list[dict[str, Any]],
    save_path: str | Path,
) -> Path:
    out = _ensure_parent(save_path)
    lams = [r["lambda_0"] for r in rows]
    feas_pct = [r["feasible_rate"] * 100.0 for r in rows]
    mean_fit = [r["mean_fitness"] for r in rows]
    mean_obj = [r["mean_feasible_objective"] for r in rows]
    viol_pts = [r["mean_total_violated_points"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    fig.suptitle("Kalibracja współczynnika kary bazowej $\\lambda_0$ (funkcja kary zewnętrznej)", fontsize=12, fontweight="bold")

    ax1.plot(lams, feas_pct, marker="o", lw=2.2, color="#2ca02c", label="Skuteczność (dopuszczalność) [%]")
    ax1.set_xscale("log")
    ax1.set_ylim(-5, 110)
    ax1.set_xlabel("Współczynnik kary bazowej $\\lambda_0$ (skala log)")
    ax1.set_ylabel("Udział uruchomień dopuszczalnych [%]", color="#2ca02c")
    ax1.tick_params(axis="y", labelcolor="#2ca02c")

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.plot(lams, viol_pts, marker="s", lw=1.8, ls="--", color="#d62728", label="Śr. liczba naruszonych punktów")
    ax1r.set_ylabel("Śr. suma naruszeń (E + CRI + CCT + N-1)", color="#d62728")
    ax1r.tick_params(axis="y", labelcolor="#d62728")
    ax1r.grid(False)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="center right", frameon=True, fontsize=8)
    ax1.set_title("1. Osiągalność rozwiązań dopuszczalnych", fontsize=10)

    ax2.plot(lams, mean_fit, marker="o", lw=2.0, color="#f58518", ls="--", label="Średnie $F_{\\mathrm{oceny}}$ (wszystkie)")
    valid_l = [l for l, o in zip(lams, mean_obj) if o is not None]
    valid_o = [o for o in mean_obj if o is not None]
    if valid_l:
        ax2.plot(valid_l, valid_o, marker="D", lw=2.2, color="#1f77b4", label="Średnie $F(X)$ (tylko dopuszczalne)")
    ax2.set_xscale("log")
    ax2.set_xlabel("Współczynnik kary bazowej $\\lambda_0$ (skala log)")
    ax2.set_ylabel("Wartość funkcji celu / przystosowania")
    ax2.legend(loc="best", frameon=True, fontsize=8.5)
    ax2.set_title("2. Wartość funkcji celu i przystosowania", fontsize=10)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_weight_pareto(
    scenario_rows: list[dict[str, Any]],
    save_path: str | Path,
) -> Path:
    out = _ensure_parent(save_path)
    names = [r["label"] for r in scenario_rows]
    capex = [r["mean_c_inv"] for r in scenario_rows]
    opex3 = [3.0 * r["mean_c_energ"] for r in scenario_rows]
    total_money = [c + o for c, o in zip(capex, opex3)]
    cnier = [r["mean_c_nier"] / 1e6 for r in scenario_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
    fig.suptitle("Analiza wrażliwości wag funkcji celu: kompromis koszt vs równomierność", fontsize=12, fontweight="bold")

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    offsets = [(10, -24), (-110, -26), (10, 8)]
    for idx, r in enumerate(scenario_rows):
        ax1.scatter(
            total_money[idx] / 1000.0,
            cnier[idx],
            s=140,
            color=colors[idx % len(colors)],
            edgecolor="black",
            zorder=5,
            label=r["label"],
        )
        dx, dy = offsets[idx % len(offsets)]
        ax1.annotate(
            f"{r['short_name']}\n({total_money[idx]/1000:.1f} tys. PLN, {cnier[idx]:.2f}M)",
            (total_money[idx] / 1000.0, cnier[idx]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.2,
        )
    ax1.plot([m / 1000.0 for m in total_money], cnier, color="#555555", ls="--", lw=1.2, alpha=0.7)
    ax1.margins(x=0.18, y=0.22)
    ax1.set_xlabel("Łączny koszt 3-letni CAPEX + 3×OPEX [tys. PLN]")
    ax1.set_ylabel("Miara nierównomierności $C_{\\mathrm{nier}}$ [mln $\\mathrm{lx}^2$]")
    ax1.set_title("1. Kompromis Pareto (koszt vs równomierność)", fontsize=10)
    ax1.legend(loc="lower left", frameon=True, fontsize=8)

    x = np.arange(len(names))
    w = 0.50
    ax2.bar(x, [c / 1000.0 for c in capex], width=w, color="#4c78a8", label="CAPEX [tys. PLN]")
    ax2.bar(x, [o / 1000.0 for o in opex3], width=w, bottom=[c / 1000.0 for c in capex], color="#f58518", label="3×OPEX [tys. PLN]")
    ax2.set_xticks(x)
    ax2.set_xticklabels([r["short_name"] for r in scenario_rows])
    ax2.set_ylabel("Koszt [tys. PLN]")
    ax2.set_title("2. Struktura kosztów finansowych wg scenariusza", fontsize=10)
    ax2.legend(frameon=True, fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_scalability(
    rows: list[dict[str, Any]],
    save_path: str | Path,
) -> Path:
    out = _ensure_parent(save_path)
    labels = [f"{r['name']}\n(|P|={r['num_p']}, |I|={r['num_i']})" for r in rows]
    sizes = [r["num_p"] * r["num_i"] for r in rows]
    times = [r["mean_time_sec"] for r in rows]
    ms_per_gen = [r["ms_per_gen"] for r in rows]
    mem_kb = [r["memory_kb"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    fig.suptitle("Skalowalność czasowa i pamięciowa algorytmu względem rozmiaru hali", fontsize=12, fontweight="bold")

    ax1.plot(sizes, ms_per_gen, marker="o", lw=2.2, color="#1f77b4", label="Czas jednej epoki [ms/epoka]")
    for idx_pt, (s, m, lb) in enumerate(zip(sizes, ms_per_gen, labels)):
        short = lb.split("\n")[0]
        if idx_pt == 0:
            xytext, ha = (8, -14), "left"
        elif idx_pt == len(sizes) - 1:
            xytext, ha = (-6, -15), "right"
        else:
            xytext, ha = (0, 9), "center"
        ax1.annotate(short, (s, m), textcoords="offset points", xytext=xytext, ha=ha, fontsize=8.2)
    ax1.margins(x=0.14, y=0.18)
    ax1.set_xlabel("Rozmiar macierzy fotometrycznej $|P| \\times |I|$")
    ax1.set_ylabel("Średni czas 1 epoki [ms]")
    ax1.set_title("1. Złożoność czasowa na epokę ($N=100$)", fontsize=10)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)

    x = np.arange(len(rows))
    ax2.bar(x - 0.18, times, width=0.35, color="#4c78a8", label="Łączny czas [s]")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Łączny czas uruchomienia [s]", color="#4c78a8")
    ax2.tick_params(axis="y", labelcolor="#4c78a8")

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.bar(x + 0.18, mem_kb, width=0.35, color="#54a24b", alpha=0.82, label="Pamięć struktur [KB]")
    ax2r.set_ylabel("Szacowana pamięć [KB]", color="#54a24b")
    ax2r.tick_params(axis="y", labelcolor="#54a24b")
    ax2r.grid(False)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, fontsize=8)
    ax2.set_title("2. Całkowity czas i zapotrzebowanie na pamięć", fontsize=10)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
