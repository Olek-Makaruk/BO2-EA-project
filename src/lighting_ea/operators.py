import numpy as np

from .evaluator import LightingEvaluator
from .schemas import (
    Chromosome,
    EAParams,
    EvalResult,
    FixtureCatalog,
    HallConfig,
    PhotometryModel,
)

DEFAULT_MUTATION_WEIGHTS = np.array([0.30, 0.20, 0.35, 0.15], dtype=np.float64)


def compute_zone_preferred_types(
    photometry: PhotometryModel, catalog: FixtureCatalog
) -> dict[int, list[int]]:
    preferred: dict[int, list[int]] = {}
    unique_zones = np.unique(photometry.zone_id_p)
    all_types = list(range(1, catalog.num_types + 1))

    for z_id_raw in unique_zones:
        z_id = int(z_id_raw)
        i_mask = photometry.zone_id_i == z_id
        if np.any(i_mask):
            cri_min = float(np.max(photometry.cri_min[i_mask]))
            cct_min = float(np.max(photometry.cct_min[i_mask]))
            cct_max = float(np.min(photometry.cct_max[i_mask]))
            matching = [
                t
                for t in all_types
                if catalog.cri_t[t] >= cri_min
                and cct_min <= catalog.cct_t[t] <= cct_max
            ]
        else:
            matching = []
        if not matching:
            matching = list(all_types)
        matching.sort(key=lambda t: float(catalog.c_t[t]))
        preferred[z_id] = matching
    return preferred


class PopulationInitializer:
    def __init__(
        self,
        hall: HallConfig,
        catalog: FixtureCatalog,
        photometry: PhotometryModel,
        params: EAParams,
        rng: np.random.Generator,
    ) -> None:
        self.hall = hall
        self.catalog = catalog
        self.photometry = photometry
        self.params = params
        self.rng = rng
        self._zone_map = {z.zone_id: z for z in hall.zones}
        self._zone_preferred_types = self._compute_zone_preferred_types()

    def _compute_zone_preferred_types(self) -> dict[int, list[int]]:
        preferred: dict[int, list[int]] = {}
        for z in self.hall.zones:
            matching = [
                t
                for t in range(1, self.catalog.num_types + 1)
                if self.catalog.cri_t[t] >= z.cri_min
                and z.cct_min <= self.catalog.cct_t[t] <= z.cct_max
            ]
            if not matching:
                matching = list(range(1, self.catalog.num_types + 1))
            matching.sort(key=lambda t: float(self.catalog.c_t[t]))
            preferred[z.zone_id] = matching
        return preferred

    def create_random_individual(self) -> Chromosome:
        chrom = Chromosome.empty(self.photometry.grid_shape_p)
        n_p = self.photometry.num_p
        k_max = min(self.hall.p_max, n_p)
        if k_max <= 0:
            return chrom
        k_min = max(1, k_max // 3)
        k = int(self.rng.integers(k_min, k_max + 1))

        selected = self.rng.choice(n_p, size=k, replace=False)
        types = self.rng.integers(1, self.catalog.num_types + 1, size=k, dtype=np.uint8)
        u_mins = self.catalog.u_min_t[types]
        powers = self.rng.uniform(u_mins, 1.0).astype(np.float32)

        t_flat = chrom.t_grid.ravel()
        u_flat = chrom.u_grid.ravel()
        t_flat[selected] = types
        u_flat[selected] = powers
        return chrom.enforce_consistency(self.catalog)

    def create_heuristic_individual(self) -> Chromosome:
        chrom = Chromosome.empty(self.photometry.grid_shape_p)
        rows, cols = self.photometry.grid_shape_p
        zone_grid = self.photometry.zone_id_p.reshape(rows, cols)

        base_step = max(1, int(round((0.7 * self.hall.radius) / self.hall.step_p)))
        row_offset = int(self.rng.integers(0, base_step))
        col_offset = int(self.rng.integers(0, base_step))
        staggered = bool(self.rng.integers(0, 2))

        default_zone = self.hall.zones[0]
        candidates: list[tuple[int, int, int, float]] = []
        for r in range(rows):
            for c in range(cols):
                z_id = int(zone_grid[r, c])
                z_spec = self._zone_map.get(z_id, default_zone)
                is_edge = r in (0, rows - 1) or c in (0, cols - 1)
                if z_spec.e_min >= 450.0:
                    place = (r % 2 == row_offset % 2) or (is_edge and c % 2 == col_offset % 2)
                elif z_spec.e_min >= 250.0:
                    c_shift = (col_offset + (r % 2)) % base_step if staggered else col_offset
                    place = (r % base_step == row_offset) or (c % base_step == c_shift and r % 2 == 0)
                else:
                    place = (r % base_step == row_offset) and (c % base_step == col_offset or is_edge)
                if place:
                    priority = z_spec.weight + (0.5 if is_edge else 0.0) + float(self.rng.uniform(0.0, 0.4))
                    candidates.append((r, c, z_id, priority))

        candidates.sort(key=lambda item: item[3], reverse=True)
        total_cost = 0.0
        placed = 0

        for r, c, z_id, _ in candidates:
            if placed >= self.hall.p_max:
                break
            pref_list = self._zone_preferred_types.get(z_id) or list(range(1, self.catalog.num_types + 1))
            top_pool = pref_list[: min(4, len(pref_list))]
            if len(top_pool) == 1 or self.rng.random() < 0.80:
                t_choice = int(self.rng.choice(top_pool))
            else:
                t_choice = int(self.rng.choice(pref_list))
            cost = float(self.catalog.c_t[t_choice])
            if total_cost + cost > self.hall.budget:
                affordable = [t for t in pref_list if total_cost + float(self.catalog.c_t[t]) <= self.hall.budget]
                if not affordable:
                    continue
                t_choice = affordable[0]
                cost = float(self.catalog.c_t[t_choice])
            chrom.t_grid[r, c] = np.uint8(t_choice)
            u_low = max(float(self.catalog.u_min_t[t_choice]), 0.70)
            chrom.u_grid[r, c] = np.float32(self.rng.uniform(u_low, 1.0))
            total_cost += cost
            placed += 1

        return chrom.enforce_consistency(self.catalog)

    def generate(self, count: int | None = None) -> list[Chromosome]:
        n_total = self.params.population_size if count is None else count
        n_heur = int(round(n_total * self.params.heuristic_ratio))
        n_rand = n_total - n_heur
        population = [self.create_random_individual() for _ in range(n_rand)]
        population.extend(self.create_heuristic_individual() for _ in range(n_heur))
        self.rng.shuffle(population)
        return population


def tournament_selection(
    results: list[EvalResult], k: int, rng: np.random.Generator
) -> int:
    n = len(results)
    sample_size = min(max(k, 1), n)
    candidates = rng.choice(n, size=sample_size, replace=False)
    best_idx = int(candidates[0])
    best_fit = results[best_idx].fitness
    for idx in candidates[1:]:
        idx_int = int(idx)
        fit = results[idx_int].fitness
        if fit < best_fit:
            best_fit = fit
            best_idx = idx_int
    return best_idx


def roulette_selection(
    results: list[EvalResult], rng: np.random.Generator
) -> int:
    fitnesses = np.array([r.fitness for r in results], dtype=np.float64)
    min_fit = float(np.min(fitnesses))
    span = max(float(np.median(fitnesses)) - min_fit, 1.0)
    weights = 1.0 / (1.0 + (fitnesses - min_fit) / span)
    total = float(np.sum(weights))
    if total <= 0.0 or not np.isfinite(total):
        return int(rng.integers(0, len(results)))
    probs = weights / total
    return int(rng.choice(len(results), p=probs))


def rank_selection(
    results: list[EvalResult],
    rng: np.random.Generator,
    selection_pressure: float = 1.7,
) -> int:
    n = len(results)
    if n <= 1:
        return 0
    order = np.argsort([r.fitness for r in results])
    sp = min(max(selection_pressure, 1.0), 2.0)
    ranks = np.arange(n, dtype=np.float64)
    probs_sorted = (sp - 2.0 * (sp - 1.0) * (ranks / (n - 1.0))) / n
    probs_sorted = np.maximum(probs_sorted, 0.0)
    probs_sorted /= np.sum(probs_sorted)
    chosen_rank = int(rng.choice(n, p=probs_sorted))
    return int(order[chosen_rank])


def select_parent(
    results: list[EvalResult],
    method: str,
    k: int,
    rng: np.random.Generator,
) -> int:
    if method == "tournament":
        return tournament_selection(results, k, rng)
    if method == "roulette":
        return roulette_selection(results, rng)
    if method == "rank":
        return rank_selection(results, rng)
    raise ValueError(f"Nieznana metoda selekcji: {method}")


def _apply_blx_power(
    parent_a: Chromosome,
    parent_b: Chromosome,
    child_1: Chromosome,
    child_2: Chromosome,
    r: int,
    c: int,
    catalog: FixtureCatalog,
    blx_alpha: float,
    rng: np.random.Generator,
) -> None:
    t_a = int(parent_a.t_grid[r, c])
    if t_a > 0 and t_a == int(parent_b.t_grid[r, c]):
        ua = float(parent_a.u_grid[r, c])
        ub = float(parent_b.u_grid[r, c])
        u_low = min(ua, ub)
        u_high = max(ua, ub)
        delta = u_high - u_low
        low = max(float(catalog.u_min_t[t_a]), u_low - blx_alpha * delta)
        high = min(1.0, u_high + blx_alpha * delta)
        child_1.u_grid[r, c] = np.float32(rng.uniform(low, high))
        child_2.u_grid[r, c] = np.float32(rng.uniform(low, high))


def spatial_crossover_2d(
    parent_a: Chromosome,
    parent_b: Chromosome,
    catalog: FixtureCatalog,
    blx_alpha: float,
    rng: np.random.Generator,
) -> tuple[Chromosome, Chromosome]:
    rows, cols = parent_a.t_grid.shape
    child_1 = parent_a.copy()
    child_2 = parent_b.copy()

    if rows <= 1 and cols <= 1:
        axis = -1
        cut = 0
    elif rows <= 1:
        axis = 1
        cut = int(rng.integers(1, cols))
    elif cols <= 1:
        axis = 0
        cut = int(rng.integers(1, rows))
    else:
        axis = int(rng.integers(0, 2))
        cut = int(rng.integers(1, rows if axis == 0 else cols))

    if axis == 0:
        child_1.t_grid[cut:, :] = parent_b.t_grid[cut:, :]
        child_1.u_grid[cut:, :] = parent_b.u_grid[cut:, :]
        child_2.t_grid[cut:, :] = parent_a.t_grid[cut:, :]
        child_2.u_grid[cut:, :] = parent_a.u_grid[cut:, :]
        boundary_rows = (cut - 1, cut)
        boundary_cols = range(cols)
    elif axis == 1:
        child_1.t_grid[:, cut:] = parent_b.t_grid[:, cut:]
        child_1.u_grid[:, cut:] = parent_b.u_grid[:, cut:]
        child_2.t_grid[:, cut:] = parent_a.t_grid[:, cut:]
        child_2.u_grid[:, cut:] = parent_a.u_grid[:, cut:]
        boundary_rows = range(rows)
        boundary_cols = (cut - 1, cut)
    else:
        boundary_rows = range(rows)
        boundary_cols = range(cols)

    for r in boundary_rows:
        for c in boundary_cols:
            _apply_blx_power(parent_a, parent_b, child_1, child_2, r, c, catalog, blx_alpha, rng)

    child_1.enforce_consistency(catalog)
    child_2.enforce_consistency(catalog)
    return child_1, child_2


def uniform_crossover(
    parent_a: Chromosome,
    parent_b: Chromosome,
    catalog: FixtureCatalog,
    blx_alpha: float,
    rng: np.random.Generator,
) -> tuple[Chromosome, Chromosome]:
    rows, cols = parent_a.t_grid.shape
    mask = rng.random((rows, cols)) < 0.5
    child_1 = parent_a.copy()
    child_2 = parent_b.copy()

    child_1.t_grid[mask] = parent_b.t_grid[mask]
    child_1.u_grid[mask] = parent_b.u_grid[mask]
    child_2.t_grid[mask] = parent_a.t_grid[mask]
    child_2.u_grid[mask] = parent_a.u_grid[mask]

    same_active = np.argwhere((parent_a.t_grid > 0) & (parent_a.t_grid == parent_b.t_grid))
    for r_raw, c_raw in same_active:
        _apply_blx_power(parent_a, parent_b, child_1, child_2, int(r_raw), int(c_raw), catalog, blx_alpha, rng)

    child_1.enforce_consistency(catalog)
    child_2.enforce_consistency(catalog)
    return child_1, child_2


def two_point_crossover(
    parent_a: Chromosome,
    parent_b: Chromosome,
    catalog: FixtureCatalog,
    blx_alpha: float,
    rng: np.random.Generator,
) -> tuple[Chromosome, Chromosome]:
    rows, cols = parent_a.t_grid.shape
    n = rows * cols
    child_1 = parent_a.copy()
    child_2 = parent_b.copy()
    if n < 2:
        return child_1.enforce_consistency(catalog), child_2.enforce_consistency(catalog)

    p1, p2 = sorted(int(x) for x in rng.choice(n, size=2, replace=False))
    c1_t, c1_u = child_1.t_grid.ravel(), child_1.u_grid.ravel()
    c2_t, c2_u = child_2.t_grid.ravel(), child_2.u_grid.ravel()
    pa_t, pa_u = parent_a.t_grid.ravel(), parent_a.u_grid.ravel()
    pb_t, pb_u = parent_b.t_grid.ravel(), parent_b.u_grid.ravel()

    c1_t[p1:p2] = pb_t[p1:p2]
    c1_u[p1:p2] = pb_u[p1:p2]
    c2_t[p1:p2] = pa_t[p1:p2]
    c2_u[p1:p2] = pa_u[p1:p2]

    for idx in {max(0, p1 - 1), p1, max(0, p2 - 1), min(n - 1, p2)}:
        r, c = divmod(idx, cols)
        _apply_blx_power(parent_a, parent_b, child_1, child_2, r, c, catalog, blx_alpha, rng)

    child_1.enforce_consistency(catalog)
    child_2.enforce_consistency(catalog)
    return child_1, child_2


def crossover(
    parent_a: Chromosome,
    parent_b: Chromosome,
    catalog: FixtureCatalog,
    method: str,
    blx_alpha: float,
    rng: np.random.Generator,
) -> tuple[Chromosome, Chromosome]:
    if method == "spatial_2d":
        return spatial_crossover_2d(parent_a, parent_b, catalog, blx_alpha, rng)
    if method == "uniform":
        return uniform_crossover(parent_a, parent_b, catalog, blx_alpha, rng)
    if method == "two_point":
        return two_point_crossover(parent_a, parent_b, catalog, blx_alpha, rng)
    raise ValueError(f"Nieznana metoda krzyzowania: {method}")


def repair_feasibility_with_stats(
    chrom: Chromosome, evaluator: LightingEvaluator, rng: np.random.Generator
) -> tuple[Chromosome, int]:
    catalog = evaluator.catalog
    hall = evaluator.hall
    photometry = evaluator.photometry

    repaired = chrom.copy().enforce_consistency(catalog)
    t_flat = repaired.t_grid.ravel()
    u_flat = repaired.u_grid.ravel()

    active_count = int(np.count_nonzero(t_flat))
    c_inv = float(np.sum(catalog.c_t[t_flat]))

    if active_count <= hall.p_max and c_inv <= hall.budget + 1e-6:
        return repaired, 0

    a_tpi = evaluator._a_tpi
    col_sums_tp = evaluator._col_sums_tp

    if a_tpi is not None:
        active_idx0 = np.flatnonzero(t_flat > 0)
        e_i = (a_tpi[t_flat[active_idx0], active_idx0].astype(np.float64) * u_flat[active_idx0, None]).sum(axis=0)
    else:
        e_i = np.zeros(photometry.num_i, dtype=np.float64)
        for t_raw in np.unique(t_flat):
            t = int(t_raw)
            if t == 0:
                continue
            u_t = np.where(t_flat == t, u_flat, 0.0).astype(np.float64)
            if np.any(u_t):
                e_i += photometry.a_by_type[t - 1].dot(u_t)

    max_cost = max(float(np.max(catalog.c_t)), 1.0)
    col_sums_cache: dict[int, np.ndarray] = {}
    removed = 0

    while active_count > hall.p_max or c_inv > hall.budget + 1e-6:
        active_idx = np.flatnonzero(t_flat > 0)
        if active_idx.size == 0:
            break

        excess_rel = (e_i - photometry.e_ref) / photometry.e_ref
        over_budget = c_inv > hall.budget + 1e-6
        active_types = t_flat[active_idx]

        if a_tpi is not None and col_sums_tp is not None:
            local_excess = (a_tpi[active_types, active_idx].astype(np.float64) @ excess_rel) / col_sums_tp[active_types, active_idx]
            if over_budget:
                scores = local_excess + 0.5 * (catalog.c_t[active_types].astype(np.float64) / max_cost)
            else:
                scores = local_excess
        else:
            scores = np.empty(active_idx.size, dtype=np.float64)
            for t in np.unique(active_types):
                t_int = int(t)
                local_mask = active_types == t_int
                p_indices = active_idx[local_mask]
                a_t = photometry.a_by_type[t_int - 1]
                if t_int not in col_sums_cache:
                    col_sums_cache[t_int] = np.maximum(np.asarray(a_t.sum(axis=0)).ravel(), 1e-9)
                local_excess = a_t.T.dot(excess_rel)[p_indices] / col_sums_cache[t_int][p_indices]
                if over_budget:
                    cost_bonus = 0.5 * (float(catalog.c_t[t_int]) / max_cost)
                    scores[local_mask] = local_excess + cost_bonus
                else:
                    scores[local_mask] = local_excess

        scores = scores + rng.uniform(0.0, 1e-6, size=scores.size)
        drop_pos = int(active_idx[int(np.argmax(scores))])
        drop_t = int(t_flat[drop_pos])
        drop_u = float(u_flat[drop_pos])

        if a_tpi is not None:
            e_i -= a_tpi[drop_t, drop_pos].astype(np.float64) * drop_u
        else:
            e_i -= photometry.a_by_type[drop_t - 1].getcol(drop_pos).toarray().ravel() * drop_u
        t_flat[drop_pos] = 0
        u_flat[drop_pos] = 0.0
        active_count -= 1
        c_inv -= float(catalog.c_t[drop_t])
        removed += 1

    return repaired.enforce_consistency(catalog), removed


def repair_feasibility(
    chrom: Chromosome, evaluator: LightingEvaluator, rng: np.random.Generator
) -> Chromosome:
    repaired, _ = repair_feasibility_with_stats(chrom, evaluator, rng)
    return repaired


def _mount_fixture(
    chrom: Chromosome,
    r: int,
    c: int,
    catalog: FixtureCatalog,
    zone_grid: np.ndarray,
    zone_preferred_types: dict[int, list[int]],
    rng: np.random.Generator,
) -> None:
    z_id = int(zone_grid[r, c])
    pref = zone_preferred_types.get(z_id)
    if pref and rng.random() < 0.80:
        t_new = int(rng.choice(pref))
    else:
        t_new = int(rng.integers(1, catalog.num_types + 1))
    u_min = float(catalog.u_min_t[t_new])
    chrom.t_grid[r, c] = np.uint8(t_new)
    chrom.u_grid[r, c] = np.float32(rng.uniform(u_min, 1.0))


def _pick_active_cell(
    chrom: Chromosome, r: int, c: int, rng: np.random.Generator
) -> tuple[int, int] | None:
    if chrom.t_grid[r, c] > 0:
        return r, c
    active_coords = np.argwhere(chrom.t_grid > 0)
    if active_coords.shape[0] == 0:
        return None
    choice = active_coords[int(rng.integers(0, active_coords.shape[0]))]
    return int(choice[0]), int(choice[1])


def mutate(
    chrom: Chromosome,
    catalog: FixtureCatalog,
    photometry: PhotometryModel,
    p_m: float,
    sigma: float,
    rng: np.random.Generator,
    zone_preferred_types: dict[int, list[int]] | None = None,
    op_weights: tuple[float, float, float, float] | None = None,
    op_counts: list[int] | None = None,
) -> Chromosome:
    mutated = chrom.copy()
    if p_m <= 0.0:
        return mutated.enforce_consistency(catalog)

    weights = (
        DEFAULT_MUTATION_WEIGHTS
        if op_weights is None
        else np.maximum(np.asarray(op_weights, dtype=np.float64), 0.0)
    )
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0.0:
        return mutated.enforce_consistency(catalog)
    probs = weights / weight_sum

    rows, cols = mutated.t_grid.shape
    zone_grid = photometry.zone_id_p.reshape(rows, cols)
    preferred = (
        zone_preferred_types
        if zone_preferred_types is not None
        else compute_zone_preferred_types(photometry, catalog)
    )

    mask = rng.random((rows, cols)) < p_m
    if not np.any(mask):
        mask[int(rng.integers(0, rows)), int(rng.integers(0, cols))] = True

    positions = np.argwhere(mask)
    ops = rng.choice(4, size=positions.shape[0], p=probs)

    for (r_raw, c_raw), op_raw in zip(positions, ops):
        r, c, op = int(r_raw), int(c_raw), int(op_raw)
        if op_counts is not None:
            op_counts[op] += 1

        if op == 0:
            if mutated.t_grid[r, c] > 0:
                mutated.t_grid[r, c] = 0
                mutated.u_grid[r, c] = 0.0
            else:
                _mount_fixture(mutated, r, c, catalog, zone_grid, preferred, rng)

        elif op == 1:
            target = _pick_active_cell(mutated, r, c, rng)
            if target is None:
                _mount_fixture(mutated, r, c, catalog, zone_grid, preferred, rng)
            elif catalog.num_types > 1:
                ar, ac = target
                curr_t = int(mutated.t_grid[ar, ac])
                z_id = int(zone_grid[ar, ac])
                pref_diff = [t for t in preferred.get(z_id, ()) if t != curr_t]
                if pref_diff and rng.random() < 0.65:
                    new_t = int(rng.choice(pref_diff))
                else:
                    candidates = [t for t in range(1, catalog.num_types + 1) if t != curr_t]
                    new_t = int(rng.choice(candidates))
                mutated.t_grid[ar, ac] = np.uint8(new_t)
                u_min = float(catalog.u_min_t[new_t])
                mutated.u_grid[ar, ac] = np.float32(np.clip(float(mutated.u_grid[ar, ac]), u_min, 1.0))

        elif op == 2:
            target = _pick_active_cell(mutated, r, c, rng)
            if target is None:
                _mount_fixture(mutated, r, c, catalog, zone_grid, preferred, rng)
            else:
                ar, ac = target
                curr_t = int(mutated.t_grid[ar, ac])
                u_min = float(catalog.u_min_t[curr_t])
                new_u = float(mutated.u_grid[ar, ac]) + float(rng.normal(0.0, sigma))
                mutated.u_grid[ar, ac] = np.float32(np.clip(new_u, u_min, 1.0))

        else:
            target = _pick_active_cell(mutated, r, c, rng)
            if target is None:
                continue
            ar, ac = target
            free_neighbors = [
                (nr, nc)
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if (dr != 0 or dc != 0)
                and 0 <= (nr := ar + dr) < rows
                and 0 <= (nc := ac + dc) < cols
                and mutated.t_grid[nr, nc] == 0
            ]
            if free_neighbors:
                nr, nc = free_neighbors[int(rng.integers(0, len(free_neighbors)))]
                mutated.t_grid[nr, nc] = mutated.t_grid[ar, ac]
                mutated.u_grid[nr, nc] = mutated.u_grid[ar, ac]
                mutated.t_grid[ar, ac] = 0
                mutated.u_grid[ar, ac] = 0.0

    return mutated.enforce_consistency(catalog)
