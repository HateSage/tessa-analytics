"""
Tessa-Analytics — scientific scan analysis on synthetic 2D grids.

Pipeline: synthetic scan generation -> Otsu threshold segmentation ->
connected-components cleanup -> landmark detection -> measurements ->
Dice validation against the known ground-truth mask.

Standard library only. Synthetic data only; not a medical device.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass


# ---------------------------------------------------------------- generation

@dataclass
class SyntheticScan:
    grid: list[list[float]]          # intensity values, rows x cols
    ground_truth: list[list[bool]]   # True where the embedded shape is
    pixel_spacing_mm: float = 0.5    # mm per pixel edge
    shape_name: str = "femur-like rod"


def generate_scan(rows: int = 64, cols: int = 64, seed: int = 42,
                  angle_deg: float = 18.0) -> SyntheticScan:
    """
    Embed a rotated, tapered rod (femur-like shaft with wider ends) in a
    noisy low-intensity background, plus a couple of small bright specks
    so connected-component cleanup has something real to remove.
    """
    rng = random.Random(seed)
    cx, cy = cols / 2.0, rows / 2.0
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    half_len = 23.0          # along principal axis
    grid: list[list[float]] = []
    truth: list[list[bool]] = []
    for r in range(rows):
        grow, trow = [], []
        for c in range(cols):
            dx, dy = c - cx, r - cy
            # coordinates in the shape's own frame: u along, v across
            u = dx * cos_t + dy * sin_t
            v = -dx * sin_t + dy * cos_t
            # tapered width: narrow shaft, flared ends
            flare = 3.2 + 3.4 * (abs(u) / half_len) ** 3
            inside = abs(u) <= half_len and abs(v) <= flare
            if inside:
                # bright, slightly textured interior
                value = 185.0 + 25.0 * math.cos(u / half_len * math.pi / 2)
                # partial-volume falloff near the boundary
                edge_dist = min(half_len - abs(u), flare - abs(v))
                if edge_dist < 2.0:
                    value -= (2.0 - edge_dist) * 48.0
                value += rng.gauss(0, 30)
            else:
                value = 28.0 + rng.gauss(0, 20)
            grow.append(max(0.0, min(255.0, value)))
            trow.append(inside)
        grid.append(grow)
        truth.append(trow)
    # small bright artefacts away from the shape (not in ground truth)
    for (ar, ac) in [(8, 10), (55, 52), (10, 54)]:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if 0 <= ar + dr < rows and 0 <= ac + dc < cols:
                    grid[ar + dr][ac + dc] = 210.0 + rng.gauss(0, 5)
    return SyntheticScan(grid=grid, ground_truth=truth)


# ---------------------------------------------------------------- segmentation

def otsu_threshold(grid: list[list[float]], bins: int = 256) -> float:
    """Otsu's method from scratch: maximise between-class variance."""
    hist = [0] * bins
    total = 0
    for row in grid:
        for v in row:
            hist[min(bins - 1, max(0, int(v)))] += 1
            total += 1
    sum_all = sum(i * h for i, h in enumerate(hist))
    sum_bg = 0.0
    weight_bg = 0
    best_var, best_t = -1.0, 0
    for t in range(bins):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_all - sum_bg) / weight_fg
        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if between > best_var:
            best_var, best_t = between, t
    return float(best_t)


def threshold_mask(grid: list[list[float]], threshold: float) -> list[list[bool]]:
    return [[v > threshold for v in row] for row in grid]


def connected_components(mask: list[list[bool]]) -> list[list[tuple[int, int]]]:
    """4-connectivity BFS labelling; returns components largest-first."""
    rows, cols = len(mask), len(mask[0]) if mask else 0
    seen = [[False] * cols for _ in range(rows)]
    components: list[list[tuple[int, int]]] = []
    for r in range(rows):
        for c in range(cols):
            if mask[r][c] and not seen[r][c]:
                comp: list[tuple[int, int]] = []
                queue = deque([(r, c)])
                seen[r][c] = True
                while queue:
                    cr, cc = queue.popleft()
                    comp.append((cr, cc))
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = cr + dr, cc + dc
                        if (0 <= nr < rows and 0 <= nc < cols
                                and mask[nr][nc] and not seen[nr][nc]):
                            seen[nr][nc] = True
                            queue.append((nr, nc))
                components.append(comp)
    components.sort(key=len, reverse=True)
    return components


def largest_component_mask(mask: list[list[bool]]) -> tuple[list[list[bool]], list[int]]:
    """Keep only the largest component; also return all component sizes."""
    comps = connected_components(mask)
    rows, cols = len(mask), len(mask[0]) if mask else 0
    cleaned = [[False] * cols for _ in range(rows)]
    if comps:
        for r, c in comps[0]:
            cleaned[r][c] = True
    return cleaned, [len(c) for c in comps]


def dice_coefficient(a: list[list[bool]], b: list[list[bool]]) -> float:
    inter = union_a = union_b = 0
    for row_a, row_b in zip(a, b):
        for va, vb in zip(row_a, row_b):
            inter += 1 if (va and vb) else 0
            union_a += 1 if va else 0
            union_b += 1 if vb else 0
    if union_a + union_b == 0:
        return 1.0
    return 2.0 * inter / (union_a + union_b)


# ---------------------------------------------------------------- landmarks

@dataclass
class Landmarks:
    topmost: tuple[int, int]
    bottommost: tuple[int, int]
    leftmost: tuple[int, int]
    rightmost: tuple[int, int]
    centroid: tuple[float, float]        # (row, col)
    principal_axis_deg: float            # angle of major axis, degrees
    axis_vector: tuple[float, float]     # unit vector (drow, dcol)


def mask_points(mask: list[list[bool]]) -> list[tuple[int, int]]:
    return [(r, c) for r, row in enumerate(mask)
            for c, v in enumerate(row) if v]


def detect_landmarks(mask: list[list[bool]]) -> Landmarks:
    pts = mask_points(mask)
    if not pts:
        raise ValueError("empty mask: no landmarks to detect")
    n = len(pts)
    mean_r = sum(p[0] for p in pts) / n
    mean_c = sum(p[1] for p in pts) / n
    # covariance of mask coordinates -> principal axis (closed-form 2x2 eigen)
    s_rr = sum((p[0] - mean_r) ** 2 for p in pts) / n
    s_cc = sum((p[1] - mean_c) ** 2 for p in pts) / n
    s_rc = sum((p[0] - mean_r) * (p[1] - mean_c) for p in pts) / n
    # major eigenvector of [[s_rr, s_rc], [s_rc, s_cc]]
    trace, det = s_rr + s_cc, s_rr * s_cc - s_rc ** 2
    disc = math.sqrt(max(0.0, (trace / 2) ** 2 - det))
    lam = trace / 2 + disc
    if abs(s_rc) > 1e-9:
        vr, vc = s_rc, lam - s_rr
    else:
        vr, vc = (1.0, 0.0) if s_rr >= s_cc else (0.0, 1.0)
    norm = math.hypot(vr, vc) or 1.0
    vr, vc = vr / norm, vc / norm
    angle = math.degrees(math.atan2(vr, vc))  # 0 = pointing right (+col)
    return Landmarks(
        topmost=min(pts, key=lambda p: (p[0], p[1])),
        bottommost=max(pts, key=lambda p: (p[0], p[1])),
        leftmost=min(pts, key=lambda p: (p[1], p[0])),
        rightmost=max(pts, key=lambda p: (p[1], p[0])),
        centroid=(mean_r, mean_c),
        principal_axis_deg=angle,
        axis_vector=(vr, vc),
    )


# ---------------------------------------------------------------- measurements

@dataclass
class Measurements:
    area_px: int
    area_mm2: float
    length_mm: float       # extent projected on principal axis
    width_mm: float        # extent projected on perpendicular axis
    aspect_ratio: float
    mean_inside: float
    mean_outside: float
    contrast: float        # mean_inside - mean_outside


def measure(scan: SyntheticScan, mask: list[list[bool]],
            landmarks: Landmarks) -> Measurements:
    pts = mask_points(mask)
    if not pts:
        raise ValueError("empty mask: nothing to measure")
    spacing = scan.pixel_spacing_mm
    vr, vc = landmarks.axis_vector
    pr, pc = -vc, vr  # perpendicular
    cr, cc = landmarks.centroid
    along = [(r - cr) * vr + (c - cc) * vc for r, c in pts]
    across = [(r - cr) * pr + (c - cc) * pc for r, c in pts]
    length_px = max(along) - min(along) + 1
    width_px = max(across) - min(across) + 1
    inside_vals, outside_vals = [], []
    for r, row in enumerate(scan.grid):
        for c, v in enumerate(row):
            (inside_vals if mask[r][c] else outside_vals).append(v)
    mean_in = sum(inside_vals) / len(inside_vals)
    mean_out = sum(outside_vals) / len(outside_vals) if outside_vals else 0.0
    return Measurements(
        area_px=len(pts),
        area_mm2=len(pts) * spacing ** 2,
        length_mm=length_px * spacing,
        width_mm=width_px * spacing,
        aspect_ratio=length_px / width_px if width_px else 0.0,
        mean_inside=mean_in,
        mean_outside=mean_out,
        contrast=mean_in - mean_out,
    )


# ---------------------------------------------------------------- pipeline

@dataclass
class AnalysisResult:
    threshold: float
    component_sizes: list[int]
    landmarks: Landmarks
    measurements: Measurements
    dice: float
    checks: dict[str, bool]

    @property
    def all_checks_pass(self) -> bool:
        return all(self.checks.values())


def analyse(scan: SyntheticScan) -> AnalysisResult:
    threshold = otsu_threshold(scan.grid)
    raw = threshold_mask(scan.grid, threshold)
    mask, sizes = largest_component_mask(raw)
    landmarks = detect_landmarks(mask)
    m = measure(scan, mask, landmarks)
    dice = dice_coefficient(mask, scan.ground_truth)
    total_px = len(scan.grid) * len(scan.grid[0])
    checks = {
        "single_dominant_component": bool(sizes) and (
            len(sizes) == 1 or sizes[0] >= 10 * sizes[1]),
        "area_within_expected_range": 0.02 * total_px <= m.area_px <= 0.40 * total_px,
        "elongated_shape": m.aspect_ratio >= 2.0,
        "strong_contrast": m.contrast >= 60.0,
        "dice_above_0_90": dice >= 0.90,
    }
    return AnalysisResult(threshold, sizes, landmarks, m, dice, checks)


def render_ascii(scan: SyntheticScan, mask: list[list[bool]] | None = None,
                 step: int = 2) -> str:
    """Down-sampled ASCII view: '#' segmented, '+' ground truth only, '.' bg."""
    lines = []
    for r in range(0, len(scan.grid), step):
        chars = []
        for c in range(0, len(scan.grid[0]), step):
            if mask is not None and mask[r][c]:
                chars.append("#")
            elif scan.ground_truth[r][c]:
                chars.append("+")
            else:
                chars.append(".")
        lines.append("".join(chars))
    return "\n".join(lines)


def main() -> None:
    scan = generate_scan(seed=42)
    result = analyse(scan)
    # re-derive cleaned mask for display
    mask, _ = largest_component_mask(threshold_mask(scan.grid, result.threshold))
    lm, m = result.landmarks, result.measurements

    print("Tessa-Analytics — synthetic scan analysis (research/education only)")
    print(f"Scan: 64x64 synthetic grid, {scan.shape_name}, "
          f"pixel spacing {scan.pixel_spacing_mm} mm/px")
    print(render_ascii(scan, mask))
    print(f"\nOtsu threshold: {result.threshold:.0f}  "
          f"(components found: {result.component_sizes}, kept largest)")
    print("\nLandmarks (row, col):")
    print(f"  topmost    {lm.topmost}")
    print(f"  bottommost {lm.bottommost}")
    print(f"  leftmost   {lm.leftmost}")
    print(f"  rightmost  {lm.rightmost}")
    print(f"  centroid   ({lm.centroid[0]:.1f}, {lm.centroid[1]:.1f})")
    print(f"  principal axis angle: {lm.principal_axis_deg:.1f} degrees")
    print("\nMeasurements:")
    print(f"  area          {m.area_px} px  = {m.area_mm2:.1f} mm^2")
    print(f"  length        {m.length_mm:.1f} mm (along principal axis)")
    print(f"  width         {m.width_mm:.1f} mm (perpendicular)")
    print(f"  aspect ratio  {m.aspect_ratio:.2f}")
    print(f"  mean intensity inside {m.mean_inside:.1f} vs "
          f"outside {m.mean_outside:.1f} (contrast {m.contrast:.1f})")
    print(f"\nValidation vs ground truth: Dice = {result.dice:.3f}")
    for name, ok in result.checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\nAll sanity checks pass: {result.all_checks_pass}")
    print("Note: synthetic data only — not a medical device, not for diagnosis.")


if __name__ == "__main__":
    main()
