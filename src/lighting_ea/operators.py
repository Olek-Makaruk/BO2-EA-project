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

MUTATION_WEIGHTS = np.array([0.30, 0.20, 0.35, 0.15], dtype=np.float64)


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

        zone_by_id = {z.zone_id: z for z in self.hall.zones}
        candidates: list[tuple[int, int, int, float]] = []
        for r in range(rows):
            for c in range(cols):
                z_id = int(zone_grid[r, c])
                z_spec = zone_by_id[z_id]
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
            pref_list = self._zone_preferred_types[z_id]
            t_choice = pref_list[0] if len(pref_list) == 1 or self.rng.random() < 0.85 else int(self.rng.choice(pref_list))
            cost = float(self.catalog.c_t[t_choice])
            if total_cost + cost > self.hall.budget:
                continue
            chrom.t_grid[r, c] = np.uint8(t_choice)
            u_low = max(float(self.catalog.u_min_t[t_choice]), 0.70)
            chrom.u_grid[r, c] = np.float32(self.rng.uniform(u_low, 1.0))
            total_cost += cost
            placed += 1

        return chrom.enforce_consistency(self.catalog)

    def generate(self) -> list[Chromosome]:
        n_total = self.params.population_size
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


def _deb_key(res: EvalResult) -> tuple[int, float, float]:
    if res.constraints.is_feasible:
        return (0, res.objective, res.fitness)
    return (1, LightingEvaluator.total_violation(res.constraints), res.fitness)


def deb_tournament_selection(
    results: list[EvalResult], k: int, rng: np.random.Generator
) -> int:
    n = len(results)
    sample_size = min(max(k, 1), n)
    candidates = rng.choice(n, size=sample_size, replace=False)
    best_idx = int(candidates[0])
    best_key = _deb_key(results[best_idx])
    for idx in candidates[1:]:
        idx_int = int(idx)
        key = _deb_key(results[idx_int])
        if key < best_key:
            best_key = key
            best_idx = idx_int
    return best_idx


def rank_selection(
    results: list[EvalResult],
    rng: np.random.Generator,
    selection_pressure: float = 1.7,
) -> int:
    n = len(results)
    if n <= 1:
        return 0
    order = np.argsort([r.fitness for r in results])
    ranks = np.arange(n, dtype=np.float64)
    sp = float(np.clip(selection_pressure, 1.0, 2.0))
    probs = (sp - 2.0 * (sp - 1.0) * (ranks / (n - 1))) / n
    probs = np.maximum(probs, 0.0)
    probs /= probs.sum()
    chosen_rank = int(rng.choice(n, p=probs))
    return int(order[chosen_rank])


def uniform_crossover_2d(
    parent_a: Chromosome,
    parent_b: Chromosome,
    catalog: FixtureCatalog,
    blx_alpha: float,
    rng: np.random.Generator,
) -> tuple[Chromosome, Chromosome]:
    rows, cols = parent_a.t_grid.shape
    mask = rng.random((rows, cols)) < 0.5

    t1 = np.where(mask, parent_a.t_grid, parent_b.t_grid).astype(np.uint8)
    u1 = np.where(mask, parent_a.u_grid, parent_b.u_grid).astype(np.float32)
    t2 = np.where(mask, parent_b.t_grid, parent_a.t_grid).astype(np.uint8)
    u2 = np.where(mask, parent_b.u_grid, parent_a.u_grid).astype(np.float32)

    same_active = (parent_a.t_grid > 0) & (parent_a.t_grid == parent_b.t_grid)
    if np.any(same_active):
        ua = parent_a.u_grid[same_active].astype(np.float64)
        ub = parent_b.u_grid[same_active].astype(np.float64)
        u_low = np.minimum(ua, ub)
        u_high = np.maximum(ua, ub)
        delta = u_high - u_low
        u_mins = catalog.u_min_t[parent_a.t_grid[same_active]].astype(np.float64)
        low = np.maximum(u_mins, u_low - blx_alpha * delta)
        high = np.minimum(1.0, u_high + blx_alpha * delta)
        u1[same_active] = rng.uniform(low, high).astype(np.float32)
        u2[same_active] = rng.uniform(low, high).astype(np.float32)

    child_1 = Chromosome(t_grid=t1, u_grid=u1).enforce_consistency(catalog)
    child_2 = Chromosome(t_grid=t2, u_grid=u2).enforce_consistency(catalog)
    return child_1, child_2


def compute_population_diversity(
    population: list[Chromosome], num_types: int
) -> tuple[int, int, float]:
    n = len(population)
    if n <= 1:
        return n, 0, 0.0

    signatures = {
        (ind.t_grid.tobytes(), np.round(ind.u_grid, 2).tobytes())
        for ind in population
    }
    unique_count = len(signatures)
    duplicate_count = n - unique_count

    t_stack = np.stack([ind.t_grid.ravel() for ind in population], axis=0)
    n_cells = t_stack.shape[1]
    sum_sq = np.zeros(n_cells, dtype=np.float64)
    for t_val in range(num_types + 1):
        counts = np.sum(t_stack == t_val, axis=0, dtype=np.float64)
        sum_sq += counts * counts

    disagree_prob = (n * n - sum_sq) / (n * (n - 1))
    mean_hamming = float(np.mean(disagree_prob))
    return unique_count, duplicate_count, mean_hamming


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

    child_1.enforce_consistency(catalog)
    child_2.enforce_consistency(catalog)
    return child_1, child_2


def repair_feasibility(
    chrom: Chromosome, evaluator: LightingEvaluator, rng: np.random.Generator
) -> Chromosome:
    catalog = evaluator.catalog
    hall = evaluator.hall
    photometry = evaluator.photometry

    repaired = chrom.copy().enforce_consistency(catalog)
    t_flat = repaired.t_grid.ravel()
    u_flat = repaired.u_grid.ravel()

    active_count = int(np.count_nonzero(t_flat))
    c_inv = float(np.sum(catalog.c_t[t_flat]))

    if active_count <= hall.p_max and c_inv <= hall.budget + 1e-6:
        return repaired

    e_i = np.zeros(photometry.num_i, dtype=np.float64)
    for t in range(1, catalog.num_types + 1):
        u_t = np.where(t_flat == t, u_flat, 0.0).astype(np.float64)
        if np.any(u_t):
            e_i += photometry.a_by_type[t - 1].dot(u_t)

    max_cost = max(float(np.max(catalog.c_t)), 1.0)
    col_sums_by_type = evaluator.col_sums_by_type
    a_csc_by_type = evaluator.a_csc_by_type

    while active_count > hall.p_max or c_inv > hall.budget + 1e-6:
        active_idx = np.flatnonzero(t_flat > 0)
        if active_idx.size == 0:
            break

        excess_rel = (e_i - photometry.e_ref) / photometry.e_ref
        over_budget = c_inv > hall.budget + 1e-6

        scores = np.empty(active_idx.size, dtype=np.float64)
        active_types = t_flat[active_idx]

        for t in np.unique(active_types):
            t_int = int(t)
            local_mask = active_types == t_int
            p_indices = active_idx[local_mask]
            a_t = photometry.a_by_type[t_int - 1]
            local_excess = a_t.T.dot(excess_rel)[p_indices] / col_sums_by_type[t_int - 1][p_indices]
            if over_budget:
                cost_bonus = 0.5 * (float(catalog.c_t[t_int]) / max_cost)
                scores[local_mask] = local_excess + cost_bonus
            else:
                scores[local_mask] = local_excess

        scores += rng.uniform(0.0, 1e-6, size=scores.size)
        drop_pos = int(active_idx[int(np.argmax(scores))])
        drop_t = int(t_flat[drop_pos])
        drop_u = float(u_flat[drop_pos])

        a_csc = a_csc_by_type[drop_t - 1]
        start, end = a_csc.indptr[drop_pos], a_csc.indptr[drop_pos + 1]
        if end > start:
            e_i[a_csc.indices[start:end]] -= a_csc.data[start:end] * drop_u
        t_flat[drop_pos] = 0
        u_flat[drop_pos] = 0.0
        active_count -= 1
        c_inv -= float(catalog.c_t[drop_t])

    return repaired.enforce_consistency(catalog)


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
) -> Chromosome:
    mutated = chrom.copy()
    if p_m <= 0.0:
        return mutated.enforce_consistency(catalog)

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
    ops = rng.choice(4, size=positions.shape[0], p=MUTATION_WEIGHTS)

    for (r_raw, c_raw), op in zip(positions, ops):
        r, c = int(r_raw), int(c_raw)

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
