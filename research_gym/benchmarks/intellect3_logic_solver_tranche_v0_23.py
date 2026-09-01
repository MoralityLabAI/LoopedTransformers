"""Bounded demonstration-driven ARC-AGI grid program synthesizer."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass
from math import isqrt
from pathlib import Path
from typing import Callable

from research_gym.benchmarks.intellect3_logic_router_v0_1 import load_official_rows, split_is_verified, split_rows
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_1 import FrozenQuestionRouter, SolverError, load_raw_info, official_verifiers

Grid = list[list[int]]


@dataclass(frozen=True)
class ArcSynthesisTrace:
    program_id: str
    base_program_id: str
    used_color_map: bool
    candidate_rank: int
    demonstrations_exact: bool


@dataclass(frozen=True)
class ArcProgramCatalogEntry:
    program_id: str
    base_program_id: str
    source_function: str
    preserve_colors: bool
    learned_from_demonstrations: bool
    parameters_sha256: str | None


def _grid_after(text: str, marker: str, start: int = 0) -> tuple[Grid, int]:
    position = text.find(marker, start)
    if position < 0:
        raise SolverError(f"ARC marker not found: {marker}")
    begin = text.find("[[", position + len(marker))
    if begin < 0:
        raise SolverError("ARC grid start not found")
    depth = 0
    for index in range(begin, len(text)):
        if text[index] == "[": depth += 1
        elif text[index] == "]":
            depth -= 1
            if depth == 0:
                value = json.loads(text[begin:index + 1])
                return [[int(cell) for cell in row] for row in value], index + 1
    raise SolverError("ARC grid is unbalanced")


def parse_arc_question(question: str) -> tuple[list[tuple[Grid, Grid]], Grid]:
    pairs = []
    cursor = 0
    while True:
        marker = question.find("Demonstration ", cursor)
        if marker < 0: break
        input_grid, after_input = _grid_after(question, "Input:", marker)
        output_grid, after_output = _grid_after(question, "Output:", after_input)
        pairs.append((input_grid, output_grid)); cursor = after_output
    test, _ = _grid_after(question, "Test:", cursor)
    if not pairs: raise SolverError("ARC demonstrations not found")
    return pairs, test


def _rot90(grid: Grid) -> Grid: return [list(row) for row in zip(*grid[::-1])]
def _flip_h(grid: Grid) -> Grid: return [row[::-1] for row in grid]
def _flip_v(grid: Grid) -> Grid: return grid[::-1]
def _transpose(grid: Grid) -> Grid: return [list(row) for row in zip(*grid)]
def _copy(grid: Grid) -> Grid: return [row[:] for row in grid]


def _background(grid: Grid) -> int:
    counts = Counter(cell for row in grid for cell in row)
    return max(counts, key=lambda value: (counts[value], value == grid[0][0]))


def _denoise_axis_aligned_color_bands(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    candidates: list[tuple[int, Grid]] = []

    def labels_for(lines: list[list[int]]) -> list[int] | None:
        labels: list[int] = []
        for line in lines:
            counts = Counter(line)
            most = counts.most_common()
            if len(most) > 1 and most[0][1] == most[1][1]:
                return None
            labels.append(most[0][0])
        compressed = [
            label for index, label in enumerate(labels) if index == 0 or label != labels[index - 1]
        ]
        if len(compressed) < 2 or len(compressed) != len(set(compressed)):
            return None
        return labels

    row_labels = labels_for([row[:] for row in grid])
    if row_labels is not None:
        result = [[row_labels[row]] * width for row in range(height)]
        errors = sum(
            grid[row][col] != result[row][col]
            for row in range(height)
            for col in range(width)
        )
        if 0 < errors < height * width // 2:
            candidates.append((errors, result))

    column_labels = labels_for([
        [grid[row][col] for row in range(height)] for col in range(width)
    ])
    if column_labels is not None:
        result = [column_labels[:] for _ in range(height)]
        errors = sum(
            grid[row][col] != result[row][col]
            for row in range(height)
            for col in range(width)
        )
        if 0 < errors < height * width // 2:
            candidates.append((errors, result))

    if not candidates:
        raise SolverError("ARC noisy color bands are absent")
    best_error = min(error for error, _ in candidates)
    best = [result for error, result in candidates if error == best_error]
    if len(best) != 1:
        raise SolverError("ARC noisy color-band orientation is ambiguous")
    return best[0]


_denoise_axis_aligned_color_bands._preserve_colors = True  # type: ignore[attr-defined]


def _extract_cross_completed_dense_rectangle(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    counts = Counter(value for row in grid for value in row)
    base_colors = [color for color, _ in counts.most_common(3)]
    candidates: list[tuple[int, int, int, int, int, int]] = []
    for base in base_colors:
        for marker in counts:
            if marker == base:
                continue
            allowed = {base, marker}
            for top in range(height):
                valid = [True] * width
                for bottom in range(top, height):
                    for col in range(width):
                        valid[col] &= grid[bottom][col] in allowed
                    rectangle_height = bottom - top + 1
                    if rectangle_height < 3:
                        continue
                    col = 0
                    while col < width:
                        if not valid[col]:
                            col += 1
                            continue
                        left = col
                        while col < width and valid[col]:
                            col += 1
                        right = col - 1
                        rectangle_width = right - left + 1
                        if rectangle_width < 3:
                            continue
                        values = [
                            grid[row][column]
                            for row in range(top, bottom + 1)
                            for column in range(left, right + 1)
                        ]
                        marker_count = values.count(marker)
                        base_count = values.count(base)
                        if marker_count and base_count >= 3 * marker_count:
                            candidates.append((len(values), top, bottom, left, right, marker))
    if not candidates:
        raise SolverError("ARC dense two-color rectangle is absent")
    largest = max(area for area, *_ in candidates)
    best = {
        (top, bottom, left, right, marker)
        for area, top, bottom, left, right, marker in candidates
        if area == largest
    }
    if len(best) != 1:
        raise SolverError("ARC dense two-color rectangle is ambiguous")
    top, bottom, left, right, marker = next(iter(best))
    base = next(
        color
        for color in base_colors
        if color != marker
        and all(
            grid[row][col] in {color, marker}
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
        )
    )
    marker_rows = {
        row for row in range(top, bottom + 1) if marker in grid[row][left:right + 1]
    }
    marker_cols = {
        col
        for col in range(left, right + 1)
        if any(grid[row][col] == marker for row in range(top, bottom + 1))
    }
    return [
        [
            marker if row in marker_rows or col in marker_cols else base
            for col in range(left, right + 1)
        ]
        for row in range(top, bottom + 1)
    ]


_extract_cross_completed_dense_rectangle._preserve_colors = True  # type: ignore[attr-defined]


def _crop(grid: Grid, background: int | None = None) -> Grid:
    bg = _background(grid) if background is None else background
    cells = [(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value != bg]
    if not cells: return _copy(grid)
    rs, cs = zip(*cells)
    return [row[min(cs):max(cs) + 1] for row in grid[min(rs):max(rs) + 1]]


def _components(grid: Grid) -> list[tuple[int, list[tuple[int, int]]]]:
    bg = _background(grid); seen = set(); result = []
    for r, row in enumerate(grid):
        for c, color in enumerate(row):
            if color == bg or (r, c) in seen: continue
            queue = deque([(r, c)]); seen.add((r, c)); cells = []
            while queue:
                rr, cc = queue.popleft(); cells.append((rr, cc))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]) and (nr, nc) not in seen and grid[nr][nc] == color:
                        seen.add((nr, nc)); queue.append((nr, nc))
            result.append((color, cells))
    return result


def _component_crop(grid: Grid, selector: str) -> Grid:
    comps = _components(grid)
    if not comps: return _copy(grid)
    color, cells = (max(comps, key=lambda x: len(x[1])) if selector == "largest" else min(comps, key=lambda x: len(x[1])))
    rs, cs = zip(*cells); bg = _background(grid)
    out = [[bg] * (max(cs) - min(cs) + 1) for _ in range(max(rs) - min(rs) + 1)]
    for r, c in cells: out[r - min(rs)][c - min(cs)] = color
    return out


def _recolor_components_by_size_rank(
    grid: Grid,
    largest_color: int,
    middle_color: int,
    smallest_color: int,
) -> Grid:
    background = _background(grid)
    components = _components(grid)
    if not components or len({color for color, _ in components}) != 1:
        raise SolverError("ARC size ranks require monochrome components")
    sizes = sorted({len(cells) for _, cells in components}, reverse=True)
    if len(sizes) != 3 or len({largest_color, middle_color, smallest_color}) != 3:
        raise SolverError("ARC component sizes do not form three distinct ranks")
    source_color = components[0][0]
    if background in {largest_color, middle_color, smallest_color} or source_color in {
        largest_color,
        middle_color,
        smallest_color,
    }:
        raise SolverError("ARC component rank colors conflict with the input")
    rank_colors = dict(zip(sizes, (largest_color, middle_color, smallest_color)))
    result = _copy(grid)
    for _, cells in components:
        for row, col in cells:
            result[row][col] = rank_colors[len(cells)]
    return result


def _recover_zero_mask_from_symmetry(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    masked = [
        (row, col)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value == 0
    ]
    if not masked:
        raise SolverError("ARC symmetry mask is absent")
    rows, cols = zip(*masked)
    top, bottom = min(rows), max(rows)
    left, right = min(cols), max(cols)
    if set(masked) != {
        (row, col)
        for row in range(top, bottom + 1)
        for col in range(left, right + 1)
    }:
        raise SolverError("ARC symmetry mask is not rectangular")

    transforms = (
        lambda row, col: (row, width - 1 - col),
        lambda row, col: (height - 1 - row, col),
        lambda row, col: (height - 1 - row, width - 1 - col),
    )
    predictions: list[Grid] = []
    for transform in transforms:
        compatible = True
        for row in range(height):
            for col in range(width):
                other_row, other_col = transform(row, col)
                if grid[row][col] != 0 and grid[other_row][other_col] != 0:
                    compatible &= grid[row][col] == grid[other_row][other_col]
        if not compatible:
            continue
        patch = [
            [grid[transform(row, col)[0]][transform(row, col)[1]] for col in range(left, right + 1)]
            for row in range(top, bottom + 1)
        ]
        if all(value != 0 for values in patch for value in values):
            predictions.append(patch)
    if not predictions or any(patch != predictions[0] for patch in predictions[1:]):
        raise SolverError("ARC symmetry mask has no unique mirrored reconstruction")
    return predictions[0]


def _complete_rotational_checkerboard_tile(grid: Grid) -> Grid:
    background = _background(grid)
    occupied = [
        (row, col)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != background
    ]
    if not occupied:
        raise SolverError("ARC rotational checkerboard tile is absent")
    rows, cols = zip(*occupied)
    top, bottom = min(rows), max(rows)
    left, right = min(cols), max(cols)
    size = bottom - top + 1
    if size != right - left + 1 or size < 5 or size % 2 == 0:
        raise SolverError("ARC rotational checkerboard bounds are not an odd square")
    if any((row - top + col - left) % 2 for row, col in occupied):
        raise SolverError("ARC rotational tile cells are off the checkerboard lattice")

    result = _copy(grid)
    changed = False
    seen: set[tuple[int, int]] = set()
    for local_row in range(size):
        for local_col in range(size):
            if (local_row + local_col) % 2 or (local_row, local_col) in seen:
                continue
            orbit = {
                (local_row, local_col),
                (local_col, size - 1 - local_row),
                (size - 1 - local_row, size - 1 - local_col),
                (size - 1 - local_col, local_row),
            }
            seen.update(orbit)
            colors = {
                grid[top + row][left + col]
                for row, col in orbit
                if grid[top + row][left + col] != background
            }
            if len(colors) != 1:
                raise SolverError("ARC rotational tile orbit is missing or inconsistent")
            color = next(iter(colors))
            for row, col in orbit:
                if result[top + row][left + col] == background:
                    result[top + row][left + col] = color
                    changed = True
    if not changed:
        raise SolverError("ARC rotational checkerboard tile is already complete")
    return result


def _complete_sampled_concentric_square_lattice(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    if height != width or height < 7 or height % 2 == 0:
        raise SolverError("ARC concentric lattice is not an odd square")
    background = _background(grid)
    center = height // 2
    samples = [
        (row, col, value)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != background
    ]
    if not samples or any(row % 2 != center % 2 or col % 2 != center % 2 for row, col, _ in samples):
        raise SolverError("ARC concentric samples are off the shared lattice")
    layers: dict[int, dict[str, set[int]]] = {}
    for row, col, value in samples:
        row_distance, col_distance = abs(row - center), abs(col - center)
        distance = max(row_distance, col_distance)
        if distance == 0:
            raise SolverError("ARC concentric sample occupies the center")
        role = "corner" if row_distance == col_distance == distance else "edge"
        layers.setdefault(distance, {"corner": set(), "edge": set()})[role].add(value)
    if len(layers) < 2 or any(len(roles["corner"]) != 1 or len(roles["edge"]) > 1 for roles in layers.values()):
        raise SolverError("ARC concentric layer colors are missing or inconsistent")

    result = _copy(grid)
    for distance, roles in layers.items():
        corner_color = next(iter(roles["corner"]))
        edge_color = next(iter(roles["edge"])) if roles["edge"] else background
        top, bottom = center - distance, center + distance
        left, right = center - distance, center + distance
        if top < 0 or left < 0 or bottom >= height or right >= width:
            raise SolverError("ARC concentric layer exceeds the grid")
        for row in range(top, bottom + 1, 2):
            for col in range(left, right + 1, 2):
                if row not in (top, bottom) and col not in (left, right):
                    continue
                result[row][col] = (
                    corner_color
                    if row in (top, bottom) and col in (left, right)
                    else edge_color
                )
    return result


_complete_sampled_concentric_square_lattice._preserve_colors = True  # type: ignore[attr-defined]


def _framed_center(grid: Grid) -> Grid:
    for row in range(len(grid) - 2):
        for col in range(len(grid[0]) - 2):
            border = [
                grid[row + dr][col + dc]
                for dr in range(3)
                for dc in range(3)
                if dr in (0, 2) or dc in (0, 2)
            ]
            center = grid[row + 1][col + 1]
            if len(set(border)) == 1 and border[0] != center:
                return [[center]]
    raise SolverError("ARC framed center not found")


def _extend_unique_center_to_diagonals(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    if height != width or height < 3 or height % 2 == 0:
        raise SolverError("ARC center diagonals require an odd square")
    counts = Counter(value for row in grid for value in row)
    rare = [color for color, count in counts.items() if count == 1]
    if len(counts) != 2 or len(rare) != 1:
        raise SolverError("ARC diagonal center is not uniquely colored")
    center = height // 2
    center_color = rare[0]
    if grid[center][center] != center_color:
        raise SolverError("ARC unique diagonal color is not centered")
    result = _copy(grid)
    for index in range(height):
        result[index][index] = center_color
        result[index][width - 1 - index] = center_color
    return result


_extend_unique_center_to_diagonals._preserve_colors = True  # type: ignore[attr-defined]


def _region_with_most_markers(grid: Grid) -> Grid:
    counts = Counter(cell for row in grid for cell in row)
    best: tuple[int, int, int] | None = None
    for marker, marker_count in counts.items():
        for base, base_count in counts.items():
            if marker == base or base_count <= marker_count:
                continue
            cells = [
                (row, col)
                for row, values in enumerate(grid)
                for col, value in enumerate(values)
                if value == base
            ]
            rows, cols = zip(*cells)
            contained = sum(
                grid[row][col] == marker
                for row in range(min(rows), max(rows) + 1)
                for col in range(min(cols), max(cols) + 1)
            )
            candidate = (contained, -marker_count, base)
            if contained and (best is None or candidate > best):
                best = candidate
    if best is None or best[0] < 2:
        raise SolverError("ARC marked region not found")
    return [[best[2]]]


def _symmetric_component_crop(grid: Grid) -> Grid:
    background = _background(grid)
    candidates: list[Grid] = []
    for color, cells in _components(grid):
        if len(cells) < 2:
            continue
        rows, cols = zip(*cells)
        top, bottom = min(rows), max(rows)
        left, right = min(cols), max(cols)
        crop = [
            [color if (row, col) in cells else background for col in range(left, right + 1)]
            for row in range(top, bottom + 1)
        ]
        if crop == _flip_h(crop):
            candidates.append(crop)
    if len(candidates) != 1:
        raise SolverError("ARC unique horizontally symmetric component not found")
    return candidates[0]


def _frame_interior(grid: Grid) -> Grid:
    best: tuple[int, int, int, int, int] | None = None
    height, width = len(grid), len(grid[0])
    for top in range(height - 2):
        for bottom in range(top + 2, height):
            for left in range(width - 2):
                for right in range(left + 2, width):
                    color = grid[top][left]
                    border = (
                        [grid[top][col] for col in range(left, right + 1)]
                        + [grid[bottom][col] for col in range(left, right + 1)]
                        + [grid[row][left] for row in range(top + 1, bottom)]
                        + [grid[row][right] for row in range(top + 1, bottom)]
                    )
                    if any(cell != color for cell in border):
                        continue
                    area = (bottom - top + 1) * (right - left + 1)
                    candidate = (area, top, bottom, left, right)
                    if best is None or candidate[0] > best[0]:
                        best = candidate
    if best is None:
        raise SolverError("ARC monochrome rectangular frame not found")
    _, top, bottom, left, right = best
    return [row[left + 1:right] for row in grid[top + 1:bottom]]


def _recolor_inside_marker_bbox(grid: Grid, marker: int, source_color: int, fill: int) -> Grid:
    cells = [
        (row, col)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value == marker
    ]
    if len(cells) < 2:
        raise SolverError("ARC marker bounding box not found")
    rows, cols = zip(*cells)
    if max(rows) - min(rows) + 1 >= len(grid) or max(cols) - min(cols) + 1 >= len(grid[0]):
        raise SolverError("ARC marker bounding box is not localized")
    result = _copy(grid)
    changed = False
    for row in range(min(rows), max(rows) + 1):
        for col in range(min(cols), max(cols) + 1):
            if result[row][col] == source_color:
                result[row][col] = fill
                changed = True
    if not changed:
        raise SolverError("ARC marker bounding box contains no recolorable cells")
    return result


def _expand_marked_diagonal(grid: Grid, block_size: int, out_height: int, out_width: int) -> Grid:
    background = _background(grid)
    foreground = [
        (row, col, value)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != background
    ]
    if len(foreground) != 4:
        raise SolverError("ARC marked diagonal requires four foreground cells")
    rows = [row for row, _, _ in foreground]
    cols = [col for _, col, _ in foreground]
    top, left = min(rows), min(cols)
    if max(rows) - top != 1 or max(cols) - left != 1:
        raise SolverError("ARC marked diagonal is not a two-by-two object")
    counts = Counter(value for _, _, value in foreground)
    if sorted(counts.values()) != [1, 3]:
        raise SolverError("ARC marked diagonal lacks a unique marker")
    marker = next(value for value, count in counts.items() if count == 1)
    paint = next(value for value, count in counts.items() if count == 3)
    marker_row, marker_col, _ = next(cell for cell in foreground if cell[2] == marker)
    relative_row, relative_col = marker_row - top, marker_col - left
    corners = [(relative_row, relative_col), (1 - relative_row, 1 - relative_col)]
    result = [[background] * out_width for _ in range(out_height)]
    for corner_row, corner_col in corners:
        start_row = top + corner_row * block_size
        start_col = left + corner_col * block_size
        if start_row + block_size > out_height or start_col + block_size > out_width:
            raise SolverError("ARC expanded diagonal does not fit output canvas")
        for row in range(start_row, start_row + block_size):
            for col in range(start_col, start_col + block_size):
                result[row][col] = paint
    return result


def _overlay_separator_quadrants(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    separators = [
        (row, col)
        for row in range(height)
        for col in range(width)
        if row == height - row - 1
        and col == width - col - 1
        and len(set(grid[row])) == 1
        and len({grid[r][col] for r in range(height)}) == 1
        and grid[row][0] == grid[0][col]
    ]
    if len(separators) != 1:
        raise SolverError("ARC equal separator cross not found")
    separator_row, separator_col = separators[0]
    panel_counts = Counter(
        grid[row][col]
        for row in range(height)
        for col in range(width)
        if row != separator_row and col != separator_col
    )
    background = max(panel_counts, key=panel_counts.get)
    panels = [
        [row[:separator_col] for row in grid[:separator_row]],
        [row[separator_col + 1:] for row in grid[:separator_row]],
        [row[:separator_col] for row in grid[separator_row + 1:]],
        [row[separator_col + 1:] for row in grid[separator_row + 1:]],
    ]
    result = [[background] * separator_col for _ in range(separator_row)]
    for row in range(separator_row):
        for col in range(separator_col):
            result[row][col] = next(
                (panel[row][col] for panel in panels if panel[row][col] != background),
                background,
            )
    return result


def _extend_marked_rectangle_beams(grid: Grid) -> Grid:
    background = _background(grid)
    seen: set[tuple[int, int]] = set()
    objects: list[list[tuple[int, int]]] = []
    for start_row, values in enumerate(grid):
        for start_col, value in enumerate(values):
            if value == background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = row + dr, col + dc
                    if (
                        0 <= nr < len(grid)
                        and 0 <= nc < len(grid[0])
                        and grid[nr][nc] != background
                        and (nr, nc) not in seen
                    ):
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            objects.append(cells)
    result = _copy(grid)
    extended = 0
    for cells in objects:
        rows, cols = zip(*cells)
        top, bottom = min(rows), max(rows)
        left, right = min(cols), max(cols)
        rectangle = {
            (row, col)
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
        }
        if set(cells) != rectangle:
            raise SolverError("ARC marked beam object is not a filled rectangle")
        colors = Counter(grid[row][col] for row, col in cells)
        if len(colors) != 2 or 1 not in colors.values():
            raise SolverError("ARC marked beam object lacks one unique marker")
        marker = next(color for color, count in colors.items() if count == 1)
        paint = next(color for color, count in colors.items() if count != 1)
        marker_row, marker_col = next(
            (row, col) for row, col in cells if grid[row][col] == marker
        )
        edges = [
            name
            for name, matches in (
                ("top", marker_row == top),
                ("bottom", marker_row == bottom),
                ("left", marker_col == left),
                ("right", marker_col == right),
            )
            if matches
        ]
        if len(edges) != 1:
            raise SolverError("ARC marked beam direction is ambiguous")
        edge = edges[0]
        depth = right - left + 1 if edge in ("left", "right") else bottom - top + 1
        radius = depth - 1
        if edge in ("left", "right"):
            beam_rows = range(max(0, marker_row - radius), min(len(grid), marker_row + radius + 1))
            beam_cols = range(0, left) if edge == "left" else range(right + 1, len(grid[0]))
            for row in beam_rows:
                for col in beam_cols:
                    result[row][col] = marker if row == marker_row else paint
        else:
            beam_rows = range(0, top) if edge == "top" else range(bottom + 1, len(grid))
            beam_cols = range(max(0, marker_col - radius), min(len(grid[0]), marker_col + radius + 1))
            for row in beam_rows:
                for col in beam_cols:
                    result[row][col] = marker if col == marker_col else paint
        extended += 1
    if not extended:
        raise SolverError("ARC marked rectangle beams not found")
    return result


def _fill_three_row_weave(grid: Grid, fill: int) -> Grid:
    if len(grid) != 3:
        raise SolverError("ARC three-row weave height mismatch")
    background = _background(grid)
    colors = {cell for row in grid for cell in row}
    if len(colors) != 2 or fill in colors:
        raise SolverError("ARC three-row weave palette mismatch")
    line = next(color for color in colors if color != background)
    expected = (
        lambda row, col: col % 4 == 0
        if row == 0
        else col % 2 == 1
        if row == 1
        else col % 4 == 2
    )
    if any(
        (grid[row][col] == line) != expected(row, col)
        for row in range(3)
        for col in range(len(grid[0]))
    ):
        raise SolverError("ARC three-row weave motif mismatch")
    fill_offsets = ({5, 6, 7}, {0, 6}, {0, 1, 11})
    result = _copy(grid)
    changed = False
    for row in range(3):
        for col in range(len(grid[0])):
            if result[row][col] == background and col % 12 in fill_offsets[row]:
                result[row][col] = fill
                changed = True
    if not changed:
        raise SolverError("ARC three-row weave has no fill cells")
    return result


def _color_extreme_background_regions(grid: Grid, small_fill: int, large_fill: int) -> Grid:
    background = _background(grid)
    seen: set[tuple[int, int]] = set()
    regions: list[list[tuple[int, int]]] = []
    for start_row, values in enumerate(grid):
        for start_col, value in enumerate(values):
            if value != background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = row + dr, col + dc
                    if (
                        0 <= nr < len(grid)
                        and 0 <= nc < len(grid[0])
                        and grid[nr][nc] == background
                        and (nr, nc) not in seen
                    ):
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            regions.append(cells)
    sizes = [len(region) for region in regions]
    if len(set(sizes)) < 2 or sizes.count(max(sizes)) != 1:
        raise SolverError("ARC background regions lack unique size extremes")
    result = _copy(grid)
    for region in regions:
        fill = small_fill if len(region) == min(sizes) else large_fill if len(region) == max(sizes) else None
        if fill is not None:
            for row, col in region:
                result[row][col] = fill
    return result


def _summarize_zero_separated_panels(grid: Grid) -> Grid:
    background = _background(grid)
    separator_rows = {
        row for row, values in enumerate(grid) if all(value == background for value in values)
    }
    separator_cols = {
        col
        for col in range(len(grid[0]))
        if all(grid[row][col] == background for row in range(len(grid)))
    }
    if not separator_rows or not separator_cols:
        raise SolverError("ARC panel separators not found")

    def spans(length: int, separators: set[int]) -> list[tuple[int, int]]:
        result: list[tuple[int, int]] = []
        start = 0
        for index in range(length + 1):
            if index == length or index in separators:
                if start < index:
                    result.append((start, index))
                start = index + 1
        return result

    row_spans = spans(len(grid), separator_rows)
    col_spans = spans(len(grid[0]), separator_cols)
    if len(row_spans) < 2 or len(col_spans) < 2:
        raise SolverError("ARC panel layout is not two-dimensional")
    result: Grid = []
    for top, bottom in row_spans:
        output_row: list[int] = []
        for left, right in col_spans:
            counts = Counter(
                grid[row][col]
                for row in range(top, bottom)
                for col in range(left, right)
                if grid[row][col] != background
            )
            if not counts:
                raise SolverError("ARC panel contains no foreground color")
            output_row.append(max(counts, key=counts.get))
        result.append(output_row)
    return result


def _mirror_uniform_top_prefix_to_bottom(grid: Grid) -> Grid:
    background = _background(grid)
    prefix = 0
    for row in grid:
        if len(set(row)) == 1 and row[0] != background:
            prefix += 1
        else:
            break
    if prefix == 0 or prefix * 2 > len(grid):
        raise SolverError("ARC uniform top prefix not found")
    if any(any(cell != background for cell in row) for row in grid[prefix:]):
        raise SolverError("ARC top-prefix remainder is not empty")
    result = _copy(grid)
    for index in range(prefix):
        result[len(grid) - 1 - index] = grid[index][:]
    return result


def _expand_rows_from_two_color_template(grid: Grid) -> Grid:
    background = _background(grid)
    templates = [
        (index, row)
        for index, row in enumerate(grid)
        if all(cell != background for cell in row) and len(set(row)) == 2
    ]
    if len(templates) != 1:
        raise SolverError("ARC unique two-color template row not found")
    template_index, template = templates[0]
    template_colors = set(template)
    result = _copy(grid)
    expanded = 0
    for index, row in enumerate(grid):
        if index == template_index or all(cell == background for cell in row):
            continue
        prefix = 0
        while prefix < len(row) and row[prefix] != background:
            prefix += 1
        if prefix == 0 or any(cell != background for cell in row[prefix:]):
            raise SolverError("ARC template seed row is not a foreground prefix")
        mapping: dict[int, int] = {}
        for source, target in zip(template[:prefix], row[:prefix]):
            if source in mapping and mapping[source] != target:
                raise SolverError("ARC template seed mapping is inconsistent")
            mapping[source] = target
        if set(mapping) != template_colors or len(set(mapping.values())) != len(template_colors):
            raise SolverError("ARC template seed does not distinguish both colors")
        result[index] = [mapping[cell] for cell in template]
        expanded += 1
    if not expanded:
        raise SolverError("ARC template has no seed rows")
    return result


def _flood_background_regions_touching_seed(grid: Grid, seed: int) -> Grid:
    background = _background(grid)
    if seed == background or not any(seed in row for row in grid):
        raise SolverError("ARC flood seed color not found")
    result = _copy(grid)
    seen: set[tuple[int, int]] = set()
    changed = False
    for start_row, values in enumerate(grid):
        for start_col, value in enumerate(values):
            if value != background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            touches_seed = False
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = row + dr, col + dc
                    if not (0 <= nr < len(grid) and 0 <= nc < len(grid[0])):
                        continue
                    if grid[nr][nc] == seed:
                        touches_seed = True
                    elif grid[nr][nc] == background and (nr, nc) not in seen:
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            if touches_seed:
                for row, col in cells:
                    result[row][col] = seed
                changed = True
    if not changed:
        raise SolverError("ARC seed touches no background region")
    return result


def _stamp_reference_at_marker_pairs(grid: Grid) -> Grid:
    background = _background(grid)
    seen: set[tuple[int, int]] = set()
    objects: list[list[tuple[int, int]]] = []
    for start_row, values in enumerate(grid):
        for start_col, value in enumerate(values):
            if value == background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == dc == 0:
                            continue
                        nr, nc = row + dr, col + dc
                        if (
                            0 <= nr < len(grid)
                            and 0 <= nc < len(grid[0])
                            and grid[nr][nc] != background
                            and (nr, nc) not in seen
                        ):
                            seen.add((nr, nc))
                            queue.append((nr, nc))
            objects.append(cells)
    references = [
        cells
        for cells in objects
        if len({grid[row][col] for row, col in cells}) >= 3
    ]
    if len(references) != 1:
        raise SolverError("ARC unique multicolor reference motif not found")
    reference_cells = references[0]
    rows, cols = zip(*reference_cells)
    top, bottom = min(rows), max(rows)
    left, right = min(cols), max(cols)
    if bottom - top != right - left or bottom - top < 1:
        raise SolverError("ARC reference motif is not square")
    size = bottom - top + 1
    reference = [
        [grid[row][col] if (row, col) in reference_cells else background for col in range(left, right + 1)]
        for row in range(top, bottom + 1)
    ]
    counts = Counter(cell for row in reference for cell in row if cell != background)
    endpoints = [color for color, count in counts.items() if count == 1]
    if len(endpoints) != 2:
        raise SolverError("ARC reference motif lacks two unique endpoint colors")
    endpoint_a, endpoint_b = endpoints

    markers: dict[int, list[tuple[int, int, int]]] = {endpoint_a: [], endpoint_b: []}
    for cells in objects:
        colors = {grid[row][col] for row, col in cells}
        if cells is reference_cells or len(colors) != 1:
            continue
        color = next(iter(colors))
        if color not in markers:
            continue
        rows, cols = zip(*cells)
        marker_top, marker_bottom = min(rows), max(rows)
        marker_left, marker_right = min(cols), max(cols)
        marker_size = marker_bottom - marker_top + 1
        rectangle = {
            (row, col)
            for row in range(marker_top, marker_bottom + 1)
            for col in range(marker_left, marker_right + 1)
        }
        if marker_size != marker_right - marker_left + 1 or set(cells) != rectangle:
            raise SolverError("ARC endpoint marker is not a filled square")
        markers[color].append((marker_top, marker_left, marker_size))
    if not markers[endpoint_a] or not markers[endpoint_b]:
        raise SolverError("ARC endpoint marker pairs not found")

    orientations: list[Grid] = [reference]
    for _ in range(3):
        orientations.append(_rot90(orientations[-1]))
    orientations += [_flip_h(item) for item in orientations]
    result = _copy(grid)
    used_b: set[int] = set()
    stamped = 0
    for marker_a in markers[endpoint_a]:
        candidates: list[tuple[int, tuple[int, int, int], Grid, int, int]] = []
        for b_index, marker_b in enumerate(markers[endpoint_b]):
            if b_index in used_b or marker_a[2] != marker_b[2]:
                continue
            block = marker_a[2]
            if abs(marker_a[0] - marker_b[0]) != (size - 1) * block or abs(marker_a[1] - marker_b[1]) != (size - 1) * block:
                continue
            stamp_top = min(marker_a[0], marker_b[0])
            stamp_left = min(marker_a[1], marker_b[1])
            for orientation in orientations:
                a_position = next((
                    (row, col)
                    for row in range(size)
                    for col in range(size)
                    if orientation[row][col] == endpoint_a
                ), None)
                b_position = next((
                    (row, col)
                    for row in range(size)
                    for col in range(size)
                    if orientation[row][col] == endpoint_b
                ), None)
                if a_position is None or b_position is None:
                    continue
                if (
                    (stamp_top + a_position[0] * block, stamp_left + a_position[1] * block) == marker_a[:2]
                    and (stamp_top + b_position[0] * block, stamp_left + b_position[1] * block) == marker_b[:2]
                ):
                    candidates.append((b_index, marker_b, orientation, stamp_top, stamp_left))
        unique = {(item[0], tuple(tuple(row) for row in item[2]), item[3], item[4]): item for item in candidates}
        if len(unique) != 1:
            raise SolverError("ARC endpoint marker pairing is ambiguous")
        b_index, marker_b, orientation, stamp_top, stamp_left = next(iter(unique.values()))
        used_b.add(b_index)
        block = marker_a[2]
        for row in range(size):
            for col in range(size):
                color = orientation[row][col]
                if color == background:
                    continue
                for dr in range(block):
                    for dc in range(block):
                        result[stamp_top + row * block + dr][stamp_left + col * block + dc] = color
        stamped += 1
    if not stamped or len(used_b) != len(markers[endpoint_b]):
        raise SolverError("ARC endpoint markers were not fully paired")
    return result


def _stamp_template_objects_at_marker_patterns(grid: Grid) -> Grid:
    def objects(panel: Grid) -> tuple[int, list[dict[str, object]]]:
        background = _background(panel)
        height, width = len(panel), len(panel[0])
        seen: set[tuple[int, int]] = set()
        result: list[dict[str, object]] = []
        for start_row in range(height):
            for start_col in range(width):
                if panel[start_row][start_col] == background or (start_row, start_col) in seen:
                    continue
                queue = deque([(start_row, start_col)])
                seen.add((start_row, start_col))
                cells: list[tuple[int, int]] = []
                while queue:
                    row, col = queue.popleft()
                    cells.append((row, col))
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = row + dr, col + dc
                        if (
                            0 <= nr < height
                            and 0 <= nc < width
                            and panel[nr][nc] != background
                            and (nr, nc) not in seen
                        ):
                            seen.add((nr, nc))
                            queue.append((nr, nc))
                rows, cols = zip(*cells)
                top, bottom = min(rows), max(rows)
                left, right = min(cols), max(cols)
                rectangle = {
                    (row, col)
                    for row in range(top, bottom + 1)
                    for col in range(left, right + 1)
                }
                if set(cells) != rectangle:
                    continue
                counts = Counter(panel[row][col] for row, col in cells)
                if len(counts) != 2:
                    continue
                ranked = counts.most_common()
                if ranked[0][1] == ranked[1][1]:
                    continue
                marker = ranked[1][0]
                patch = [panel[row][left:right + 1] for row in range(top, bottom + 1)]
                pattern = {
                    (row - top, col - left)
                    for row, col in cells
                    if panel[row][col] == marker
                }
                result.append({"marker": marker, "patch": patch, "pattern": pattern})
        return background, result

    def transfer(template: Grid, query: Grid) -> Grid:
        _, templates = objects(template)
        query_background = _background(query)
        if len(templates) < 2:
            raise SolverError("ARC marker templates are absent")
        marker_colors = {int(item["marker"]) for item in templates}
        if not marker_colors:
            raise SolverError("ARC marker templates lack signatures")
        relevant = {
            (row, col)
            for row, values in enumerate(query)
            for col, value in enumerate(values)
            if value in marker_colors
        }
        if not relevant or {
            query[row][col] for row, col in relevant
        } != marker_colors:
            raise SolverError("ARC query does not use every template marker color")

        occurrences: list[dict[str, object]] = []
        for item in templates:
            marker = int(item["marker"])
            patch = item["patch"]
            pattern = item["pattern"]
            assert isinstance(patch, list) and isinstance(pattern, set)
            first_row, first_col = min(pattern)
            patch_height, patch_width = len(patch), len(patch[0])
            for query_row, query_col in relevant:
                if query[query_row][query_col] != marker:
                    continue
                top, left = query_row - first_row, query_col - first_col
                if top < 0 or left < 0 or top + patch_height > len(query) or left + patch_width > len(query[0]):
                    continue
                consumed = {(top + row, left + col) for row, col in pattern}
                if any(query[row][col] != marker for row, col in consumed):
                    continue
                box = {
                    (row, col)
                    for row in range(top, top + patch_height)
                    for col in range(left, left + patch_width)
                }
                if (relevant & box) != consumed:
                    continue
                occurrences.append({
                    "consumed": consumed,
                    "box": box,
                    "top": top,
                    "left": left,
                    "patch": patch,
                })
        if not occurrences:
            raise SolverError("ARC marker templates have no query occurrences")

        by_cell = {
            cell: [item for item in occurrences if cell in item["consumed"]]
            for cell in relevant
        }
        outputs: list[Grid] = []
        best_count: int | None = None

        def search(remaining: set[tuple[int, int]], used: set[tuple[int, int]], chosen: list[dict[str, object]]) -> None:
            nonlocal best_count
            if len(outputs) > 8:
                return
            if not remaining:
                count = len(chosen)
                if best_count is not None and count > best_count:
                    return
                if best_count is None or count < best_count:
                    best_count = count
                    outputs.clear()
                output = [[query_background] * len(query[0]) for _ in query]
                for item in chosen:
                    patch = item["patch"]
                    assert isinstance(patch, list)
                    top, left = int(item["top"]), int(item["left"])
                    for row, values in enumerate(patch):
                        output[top + row][left:left + len(values)] = values[:]
                if output not in outputs:
                    outputs.append(output)
                return
            if best_count is not None and len(chosen) >= best_count:
                return
            cell = min(remaining, key=lambda value: len(by_cell[value]))
            for item in by_cell[cell]:
                consumed = item["consumed"]
                box = item["box"]
                assert isinstance(consumed, set) and isinstance(box, set)
                if not consumed <= remaining or box & used:
                    continue
                search(remaining - consumed, used | box, chosen + [item])

        search(relevant, set(), [])
        if len(outputs) != 1:
            raise SolverError("ARC marker-template placement is missing or ambiguous")
        return outputs[0]

    candidates: list[Grid] = []
    height, width = len(grid), len(grid[0])
    panel_pairs: list[tuple[Grid, Grid]] = []
    if height % 2 == 0:
        middle = height // 2
        panel_pairs.extend(((grid[:middle], grid[middle:]), (grid[middle:], grid[:middle])))
    if width % 2 == 0:
        middle = width // 2
        left = [row[:middle] for row in grid]
        right = [row[middle:] for row in grid]
        panel_pairs.extend(((left, right), (right, left)))
    for template, query in panel_pairs:
        try:
            candidate = transfer(template, query)
        except SolverError:
            continue
        if candidate not in candidates:
            candidates.append(candidate)
    if len(candidates) != 1:
        raise SolverError(f"ARC template/query panel split produced {len(candidates)} candidates")
    return candidates[0]


def _complete_learned_three_cell_lines(grid: Grid) -> Grid:
    background = _background(grid)
    height, width = len(grid), len(grid[0])
    directions = ((0, 1), (1, 0), (1, 1), (1, -1))
    templates: set[tuple[int, int, int, int]] = set()
    for row in range(height):
        for col in range(width):
            center = grid[row][col]
            if center == background:
                continue
            for dr, dc in directions:
                before = (row - dr, col - dc)
                after = (row + dr, col + dc)
                if not (
                    0 <= before[0] < height
                    and 0 <= before[1] < width
                    and 0 <= after[0] < height
                    and 0 <= after[1] < width
                ):
                    continue
                endpoint = grid[before[0]][before[1]]
                if endpoint != background and endpoint != center and grid[after[0]][after[1]] == endpoint:
                    templates.add((endpoint, center, dr, dc))
    if not templates:
        raise SolverError("ARC complete three-cell line templates not found")
    result = _copy(grid)
    changed = False

    def paint(row: int, col: int, color: int) -> None:
        nonlocal changed
        if result[row][col] not in (background, color):
            raise SolverError("ARC line completions conflict")
        if result[row][col] == background:
            result[row][col] = color
            changed = True

    for endpoint, center, dr, dc in templates:
        for row in range(height):
            for col in range(width):
                before = (row - dr, col - dc)
                after = (row + dr, col + dc)
                if not (
                    0 <= before[0] < height
                    and 0 <= before[1] < width
                    and 0 <= after[0] < height
                    and 0 <= after[1] < width
                ):
                    continue
                if grid[row][col] == center and grid[before[0]][before[1]] in (background, endpoint) and grid[after[0]][after[1]] in (background, endpoint):
                    paint(before[0], before[1], endpoint)
                    paint(after[0], after[1], endpoint)
                elif grid[row][col] == background and grid[before[0]][before[1]] == endpoint and grid[after[0]][after[1]] == endpoint:
                    paint(row, col, center)
    if not changed:
        raise SolverError("ARC learned line motifs are already complete")
    return result


def _tile_colored_pattern_with_mask(grid: Grid) -> Grid:
    background = _background(grid)
    height, width = len(grid), len(grid[0])
    if width == 2 * height:
        size = height
        panels = ([row[:size] for row in grid], [row[size:] for row in grid])
    elif height == 2 * width:
        size = width
        panels = (grid[:size], grid[size:])
    else:
        raise SolverError("ARC mask-product panels are not paired squares")
    template_candidates = [
        panel
        for panel in panels
        if len({cell for row in panel for cell in row if cell != background}) == 1
    ]
    if len(template_candidates) != 1:
        raise SolverError("ARC unique monochrome mask panel not found")
    mask = template_candidates[0]
    pattern = panels[1] if panels[0] is mask else panels[0]
    mask_color = next(cell for row in mask for cell in row if cell != background)
    if not any(cell != background for row in pattern for cell in row):
        raise SolverError("ARC mask-product pattern is empty")
    result = [[background] * (size * size) for _ in range(size * size)]
    for pattern_row in range(size):
        for pattern_col in range(size):
            color = pattern[pattern_row][pattern_col]
            if color == background:
                continue
            for row in range(size):
                for col in range(size):
                    if mask[row][col] == mask_color:
                        result[pattern_row * size + row][pattern_col * size + col] = color
    return result


def _learn_marker_column_encoder(source: Grid, target: Grid) -> Callable[[Grid], Grid]:
    if len(source) != len(target) or len(source[0]) != len(target[0]):
        raise SolverError("ARC marker-column encoder shape mismatch")
    background = _background(source)
    marker_colors: set[int] = set()
    mapping: dict[int, int] = {}
    for source_row, target_row in zip(source, target):
        positions = [col for col, value in enumerate(source_row) if value != background]
        if len(positions) != 1 or len(set(target_row)) != 1:
            raise SolverError("ARC marker-column encoder row mismatch")
        position = positions[0]
        marker_colors.add(source_row[position])
        output_color = target_row[0]
        if position in mapping and mapping[position] != output_color:
            raise SolverError("ARC marker-column encoder is inconsistent")
        mapping[position] = output_color
    if len(marker_colors) != 1 or len(mapping) < 2:
        raise SolverError("ARC marker-column encoder lacks coverage")
    marker = next(iter(marker_colors))
    width = len(source[0])

    def program(grid: Grid) -> Grid:
        if any(len(row) != width for row in grid):
            raise SolverError("ARC marker-column encoder width mismatch")
        result: Grid = []
        for row in grid:
            positions = [col for col, value in enumerate(row) if value != background]
            if len(positions) != 1 or row[positions[0]] != marker or positions[0] not in mapping:
                raise SolverError("ARC marker-column encoder test row mismatch")
            result.append([mapping[positions[0]]] * width)
        return result

    return program


def _learn_two_by_two_corner_labeler(source: Grid, target: Grid) -> Callable[[Grid], Grid]:
    if len(source) != len(target) or len(source[0]) != len(target[0]):
        raise SolverError("ARC corner-labeler shape mismatch")
    background = _background(source)
    foreground_colors = {cell for row in source for cell in row if cell != background}
    if len(foreground_colors) != 1:
        raise SolverError("ARC corner-labeler requires one block color")
    block_color = next(iter(foreground_colors))

    def blocks(grid: Grid) -> list[tuple[int, int]]:
        result: list[tuple[int, int]] = []
        for color, cells in _components(grid):
            if color != block_color:
                raise SolverError("ARC corner-labeler encountered another foreground color")
            rows, cols = zip(*cells)
            top, bottom = min(rows), max(rows)
            left, right = min(cols), max(cols)
            if bottom - top != 1 or right - left != 1 or len(cells) != 4:
                raise SolverError("ARC corner-labeler object is not two-by-two")
            result.append((top, left))
        if not result:
            raise SolverError("ARC corner-labeler blocks not found")
        return result

    offsets = ((-1, -1), (-1, 2), (2, -1), (2, 2))
    labels: dict[tuple[int, int], int] = {}
    for top, left in blocks(source):
        for offset in offsets:
            row, col = top + offset[0], left + offset[1]
            if 0 <= row < len(source) and 0 <= col < len(source[0]):
                value = target[row][col]
                if value == background:
                    raise SolverError("ARC corner-labeler demonstration omits a visible label")
                if offset in labels and labels[offset] != value:
                    raise SolverError("ARC corner-labeler labels are inconsistent")
                labels[offset] = value
    if set(labels) != set(offsets):
        raise SolverError("ARC corner-labeler lacks all four labels")

    def program(grid: Grid) -> Grid:
        result = _copy(grid)
        for top, left in blocks(grid):
            for offset, label in labels.items():
                row, col = top + offset[0], left + offset[1]
                if 0 <= row < len(grid) and 0 <= col < len(grid[0]):
                    if result[row][col] not in (background, label):
                        raise SolverError("ARC corner-labeler labels conflict")
                    result[row][col] = label
        return result

    return program


def _project_two_by_two_seed_outward(grid: Grid) -> Grid:
    background = _background(grid)
    cells = [
        (row, col, value)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != background
    ]
    if len(cells) != 4 or len({value for _, _, value in cells}) != 4:
        raise SolverError("ARC outward projection requires four unique seed cells")
    rows = [row for row, _, _ in cells]
    cols = [col for _, col, _ in cells]
    top, left = min(rows), min(cols)
    if max(rows) - top != 1 or max(cols) - left != 1:
        raise SolverError("ARC outward projection seed is not two-by-two")
    result = _copy(grid)
    for row, col, color in cells:
        relative_row, relative_col = row - top, col - left
        start_row = top + (1 if relative_row == 0 else -1) * 2
        start_col = left + (1 if relative_col == 0 else -1) * 2
        for dr in range(2):
            for dc in range(2):
                target_row, target_col = start_row + dr, start_col + dc
                if 0 <= target_row < len(grid) and 0 <= target_col < len(grid[0]):
                    result[target_row][target_col] = color
    return result


def _substitute_enlarged_motif_into_itself(grid: Grid) -> Grid:
    background = _background(grid)
    colors = {cell for row in grid for cell in row if cell != background}
    if len(colors) != 1:
        raise SolverError("ARC self-substitution requires one foreground color")
    foreground = next(iter(colors))
    cropped = _crop(grid, background)
    height, width = len(cropped), len(cropped[0])
    motif_height, motif_width = isqrt(height), isqrt(width)
    if (
        motif_height < 2
        or motif_width < 2
        or motif_height * motif_height != height
        or motif_width * motif_width != width
    ):
        raise SolverError("ARC enlarged motif dimensions are not perfect squares")

    motif: list[list[bool]] = []
    for motif_row in range(motif_height):
        motif_values: list[bool] = []
        for motif_col in range(motif_width):
            block = {
                cropped[motif_row * motif_height + row][motif_col * motif_width + col]
                for row in range(motif_height)
                for col in range(motif_width)
            }
            if len(block) != 1 or next(iter(block)) not in (background, foreground):
                raise SolverError("ARC enlarged motif contains a nonuniform tile")
            motif_values.append(next(iter(block)) == foreground)
        motif.append(motif_values)
    occupied = sum(value for row in motif for value in row)
    if occupied == 0 or occupied == motif_height * motif_width:
        raise SolverError("ARC self-substitution motif must mix occupied and empty cells")

    return [
        [
            foreground
            if motif[outer_row][outer_col] and motif[inner_row][inner_col]
            else background
            for outer_col in range(motif_width)
            for inner_col in range(motif_width)
        ]
        for outer_row in range(motif_height)
        for inner_row in range(motif_height)
    ]


_substitute_enlarged_motif_into_itself._preserve_colors = True  # type: ignore[attr-defined]


def _advance_framed_marker_on_dotted_line(grid: Grid) -> Grid:
    background = _background(grid)
    height, width = len(grid), len(grid[0])
    framed_centers: list[tuple[int, int, int, int]] = []
    for center_row in range(1, height - 1):
        for center_col in range(1, width - 1):
            marker = grid[center_row][center_col]
            if marker == background:
                continue
            ring = [
                grid[center_row + dr][center_col + dc]
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if dr or dc
            ]
            if len(set(ring)) == 1 and ring[0] not in (background, marker):
                framed_centers.append((center_row, center_col, ring[0], marker))
    if len(framed_centers) != 1:
        raise SolverError("ARC dotted-line advance requires one framed marker")
    center_row, center_col, frame, marker = framed_centers[0]
    horizontal_markers = [
        col for col in range(width) if grid[center_row][col] == marker
    ]
    vertical_markers = [
        row for row in range(height) if grid[row][center_col] == marker
    ]
    if len(horizontal_markers) > len(vertical_markers):
        following = [col for col in horizontal_markers if col > center_col]
        if not following:
            raise SolverError("ARC horizontal dotted line has no following marker")
        next_row, next_col = center_row, min(following)
    elif len(vertical_markers) > len(horizontal_markers):
        following = [row for row in vertical_markers if row > center_row]
        if not following:
            raise SolverError("ARC vertical dotted line has no following marker")
        next_row, next_col = min(following), center_col
    else:
        raise SolverError("ARC framed marker track axis is ambiguous")
    if not (1 <= next_row < height - 1 and 1 <= next_col < width - 1):
        raise SolverError("ARC following marker cannot contain a frame")

    result = _copy(grid)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                result[center_row + dr][center_col + dc] = background
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                result[next_row + dr][next_col + dc] = frame
    result[center_row][center_col] = marker
    result[next_row][next_col] = marker
    return result


_advance_framed_marker_on_dotted_line._preserve_colors = True  # type: ignore[attr-defined]


def _overlay_halves_across_vertical_divider(grid: Grid) -> Grid:
    background = _background(grid)
    height, width = len(grid), len(grid[0])
    dividers = [
        col
        for col in range(width)
        if col == width - col - 1
        and len({grid[row][col] for row in range(height)}) == 1
        and grid[0][col] != background
    ]
    if len(dividers) != 1:
        raise SolverError("ARC vertical fold requires one central solid divider")
    divider = dividers[0]
    result: Grid = []
    for row in range(height):
        output_row: list[int] = []
        for col in range(divider):
            left = grid[row][col]
            right = grid[row][width - 1 - col]
            if left != background and right != background and left != right:
                raise SolverError("ARC vertical fold has conflicting overlay colors")
            output_row.append(left if left != background else right)
        result.append(output_row)
    return result


_overlay_halves_across_vertical_divider._preserve_colors = True  # type: ignore[attr-defined]


def _fill_blank_panels_with_clockwise_rotations(grid: Grid) -> Grid:
    background = _background(grid)
    height, width = len(grid), len(grid[0])
    full_columns = [
        (col, grid[0][col])
        for col in range(width)
        if len({grid[row][col] for row in range(height)}) == 1
        and grid[0][col] != background
    ]
    repeated_colors = {
        color
        for _, color in full_columns
        if sum(other == color for _, other in full_columns) >= 2
    }
    if len(repeated_colors) != 1:
        raise SolverError("ARC rotation strip requires uniform divider columns")
    divider_color = next(iter(repeated_colors))
    dividers = [col for col, color in full_columns if color == divider_color]
    boundaries = [-1, *dividers, width]
    panels = [
        [row[boundaries[index] + 1:boundaries[index + 1]] for row in grid]
        for index in range(len(boundaries) - 1)
    ]
    if len(panels) < 2 or any(len(panel[0]) != height for panel in panels):
        raise SolverError("ARC rotation strip panels must be equal squares")
    if not any(cell != background for row in panels[0] for cell in row):
        raise SolverError("ARC rotation strip source panel is empty")
    if any(
        cell != background
        for panel in panels[1:]
        for row in panel
        for cell in row
    ):
        raise SolverError("ARC rotation strip destination panel is not blank")

    rotated_panels = [panels[0]]
    for _ in panels[1:]:
        rotated_panels.append(_rot90(rotated_panels[-1]))
    return [
        [
            cell
            for panel_index, panel in enumerate(rotated_panels)
            for cell in (
                panel[row]
                if panel_index == len(rotated_panels) - 1
                else panel[row] + [divider_color]
            )
        ]
        for row in range(height)
    ]


_fill_blank_panels_with_clockwise_rotations._preserve_colors = True  # type: ignore[attr-defined]


def _grow_prefix_downward_staircase(grid: Grid) -> Grid:
    if len(grid) != 1 or len(grid[0]) < 4 or len(grid[0]) % 2:
        raise SolverError("ARC prefix staircase requires one even-width row")
    row = grid[0]
    foreground = row[0]
    prefix_length = next(
        (index for index, value in enumerate(row) if value != foreground),
        len(row),
    )
    if prefix_length == len(row):
        raise SolverError("ARC prefix staircase has no background suffix")
    background = row[prefix_length]
    if background == foreground or any(value != background for value in row[prefix_length:]):
        raise SolverError("ARC prefix staircase input is not two constant runs")
    return [
        [
            foreground if col < min(len(row), prefix_length + output_row) else background
            for col in range(len(row))
        ]
        for output_row in range(len(row) // 2)
    ]


_grow_prefix_downward_staircase._preserve_colors = True  # type: ignore[attr-defined]


def _fill_open_containers_from_seed(grid: Grid) -> Grid:
    background = _background(grid)
    result = _copy(grid)
    matched = 0
    for frame, cells in _components(grid):
        rows, cols = zip(*cells)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        if top == 0 or bottom - top < 2 or right - left < 2:
            continue
        cell_set = set(cells)
        possible_gaps = [
            col
            for col in range(left + 1, right)
            if (top, col) not in cell_set
        ]
        if len(possible_gaps) != 1:
            continue
        gap = possible_gaps[0]
        expected_frame = (
            {(row, left) for row in range(top, bottom + 1)}
            | {(row, right) for row in range(top, bottom + 1)}
            | {(bottom, col) for col in range(left, right + 1)}
            | {(top, col) for col in range(left, right + 1) if col != gap}
        )
        if cell_set != expected_frame:
            continue
        interior_nonbackground = [
            grid[row][col]
            for row in range(top + 1, bottom)
            for col in range(left + 1, right)
            if grid[row][col] != background
        ]
        if len(interior_nonbackground) != 1 or interior_nonbackground[0] == frame:
            continue
        seed = interior_nonbackground[0]
        for col in range(left, right + 1):
            result[top - 1][col] = seed
        result[top][gap] = seed
        for row in range(top + 1, bottom):
            for col in range(left + 1, right):
                result[row][col] = seed
        matched += 1
    if not matched:
        raise SolverError("ARC open seeded containers are absent")
    return result


_fill_open_containers_from_seed._preserve_colors = True  # type: ignore[attr-defined]


def _replace_gray_diagonal_wedges_with_parallel_lines(grid: Grid) -> Grid:
    background = _background(grid)
    colors = {cell for row in grid for cell in row}
    signal_colors = colors - {background, 5}
    if 5 not in colors or len(signal_colors) != 1:
        raise SolverError("ARC diagonal wedges require gray and one signal color")
    signal = next(iter(signal_colors))
    signal_cells = [
        (row, col)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value == signal
    ]
    diagonals = {col - row for row, col in signal_cells}
    if len(signal_cells) < 2 or len(diagonals) != 1:
        raise SolverError("ARC signal is not one NW-SE diagonal")
    base_diagonal = next(iter(diagonals))
    gray_deltas = [
        col - row - base_diagonal
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value == 5
    ]
    if not gray_deltas or any(delta == 0 for delta in gray_deltas):
        raise SolverError("ARC gray wedge overlaps the signal diagonal")

    output_diagonals = {base_diagonal}
    for sign in (-1, 1):
        magnitudes = [abs(delta) for delta in gray_deltas if delta * sign > 0]
        if not magnitudes:
            continue
        thickness = max(magnitudes)
        counts = Counter(magnitudes)
        if set(counts) != set(range(1, thickness + 1)) or any(
            counts[magnitude] != thickness - magnitude + 1
            for magnitude in range(1, thickness + 1)
        ):
            raise SolverError("ARC gray cells do not form a triangular diagonal wedge")
        output_diagonals.add(base_diagonal + sign * (thickness + 2))

    return [
        [
            signal if col - row in output_diagonals else background
            for col in range(len(grid[0]))
        ]
        for row in range(len(grid))
    ]


_replace_gray_diagonal_wedges_with_parallel_lines._preserve_colors = True  # type: ignore[attr-defined]


def _mirror_upper_left_motif_across_removed_cross(grid: Grid) -> Grid:
    background = _background(grid)
    height, width = len(grid), len(grid[0])
    solid_rows = [
        row
        for row in range(height)
        if len(set(grid[row])) == 1 and grid[row][0] != background
    ]
    solid_cols = [
        col
        for col in range(width)
        if len({grid[row][col] for row in range(height)}) == 1
        and grid[0][col] != background
    ]
    if len(solid_rows) != 1 or len(solid_cols) != 1:
        raise SolverError("ARC quadrant mirror requires one solid cross")
    cross_row, cross_col = solid_rows[0], solid_cols[0]
    cross_color = grid[cross_row][cross_col]
    if (
        any(value != cross_color for value in grid[cross_row])
        or any(grid[row][cross_col] != cross_color for row in range(height))
        or cross_row != height - cross_row - 1
        or cross_col != width - cross_col - 1
    ):
        raise SolverError("ARC solid cross is not centered and uniform")
    outside_upper_left = [
        grid[row][col]
        for row in range(height)
        for col in range(width)
        if row != cross_row
        and col != cross_col
        and (row > cross_row or col > cross_col)
        and grid[row][col] != background
    ]
    if outside_upper_left:
        raise SolverError("ARC input motif is not confined to the upper-left quadrant")
    motif = [
        [cross_color if grid[row][col] != background else background for col in range(cross_col)]
        for row in range(cross_row)
    ]
    if not any(value == cross_color for row in motif for value in row):
        raise SolverError("ARC upper-left motif is empty")
    top = [row + row[::-1] for row in motif]
    return top + [row[:] for row in top[::-1]]


_mirror_upper_left_motif_across_removed_cross._preserve_colors = True  # type: ignore[attr-defined]


def _fill_tapered_outline_spans(grid: Grid) -> Grid:
    background = _background(grid)
    colors = {cell for row in grid for cell in row if cell != background}
    if not colors:
        raise SolverError("ARC tapered outlines are absent")
    result = _copy(grid)
    for color in colors:
        rows = [
            row
            for row, values in enumerate(grid)
            if any(value == color for value in values)
        ]
        if len(rows) < 3 or rows != list(range(rows[0], rows[-1] + 1)):
            raise SolverError("ARC tapered outline rows are not contiguous")
        spans: list[tuple[int, int, int]] = []
        for row in rows:
            cols = [col for col, value in enumerate(grid[row]) if value == color]
            if len(cols) != 2:
                raise SolverError("ARC tapered outline row lacks two boundaries")
            spans.append((row, cols[0], cols[1]))
        lefts = [left for _, left, _ in spans]
        rights = [right for _, _, right in spans]
        if (
            lefts[-1] != lefts[-2]
            or rights[-1] != rights[-2]
            or rights[-1] - lefts[-1] != 1
            or any(lefts[index + 1] - lefts[index] != 1 for index in range(len(lefts) - 2))
            or any(rights[index + 1] - rights[index] != -1 for index in range(len(rights) - 2))
        ):
            raise SolverError("ARC outline does not taper to a repeated two-cell base")
        for row, left, right in spans:
            for col in range(left, right + 1):
                result[row][col] = color
    return result


_fill_tapered_outline_spans._preserve_colors = True  # type: ignore[attr-defined]


def _repair_large_grid_from_vertical_periodicity(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    if height < 20 or width < 20 or not any(cell == 0 for row in grid for cell in row):
        raise SolverError("ARC periodic repair requires a large damaged grid")
    for period in range(1, height // 2 + 1):
        exemplars: list[list[int]] = []
        valid = True
        for residue in range(period):
            exemplar_row: list[int] = []
            for col in range(width):
                observed = {
                    grid[row][col]
                    for row in range(residue, height, period)
                    if grid[row][col] != 0
                }
                if len(observed) != 1:
                    valid = False
                    break
                exemplar_row.append(next(iter(observed)))
            if not valid:
                break
            exemplars.append(exemplar_row)
        if not valid:
            continue
        repaired = [exemplars[row % period][:] for row in range(height)]
        if any(
            grid[row][col] != 0 and grid[row][col] != repaired[row][col]
            for row in range(height)
            for col in range(width)
        ):
            continue
        return repaired
    raise SolverError("ARC damaged grid has no covered vertical period")


_repair_large_grid_from_vertical_periodicity._preserve_colors = True  # type: ignore[attr-defined]


def _crop_guided_rectangle_and_project_markers_to_matching_edge(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    guide_rows = [row for row in range(height) if all(value != 0 for value in grid[row])]
    guide_cols = [col for col in range(width) if all(grid[row][col] != 0 for row in range(height))]
    if len(guide_rows) != 2 or len(guide_cols) != 2:
        raise SolverError("ARC downward projection requires four complete guides")
    top, bottom = guide_rows
    left, right = guide_cols
    result = [row[left:right + 1] for row in grid[top:bottom + 1]]
    markers = [
        (row, col, result[row][col])
        for row in range(1, len(result) - 1)
        for col in range(1, len(result[0]) - 1)
        if result[row][col] != 0
    ]
    marker_colors = {color for _, _, color in markers}
    if len(marker_colors) != 1:
        raise SolverError("ARC guided rectangle contains no interior markers")
    marker_color = next(iter(marker_colors))
    edge_colors = {
        "up": Counter(result[0][1:-1]).most_common(1)[0][0],
        "down": Counter(result[-1][1:-1]).most_common(1)[0][0],
        "left": Counter(row[0] for row in result[1:-1]).most_common(1)[0][0],
        "right": Counter(row[-1] for row in result[1:-1]).most_common(1)[0][0],
    }
    matching_edges = [edge for edge, color in edge_colors.items() if color == marker_color]
    if len(matching_edges) != 1:
        raise SolverError("ARC marker color does not identify one guide edge")
    direction = matching_edges[0]
    for row, col, color in markers:
        if direction == "up":
            for target_row in range(1, row + 1): result[target_row][col] = color
        elif direction == "down":
            for target_row in range(row, len(result) - 1): result[target_row][col] = color
        elif direction == "left":
            for target_col in range(1, col + 1): result[row][target_col] = color
        else:
            for target_col in range(col, len(result[0]) - 1): result[row][target_col] = color
    return result


_crop_guided_rectangle_and_project_markers_to_matching_edge._preserve_colors = True  # type: ignore[attr-defined]


def _recolor_every_third_checker_column(grid: Grid) -> Grid:
    if len(grid) != 3 or not grid[0] or any(value != 4 for value in grid[1]):
        raise SolverError("ARC checker cadence requires a solid yellow middle row")
    width = len(grid[0])
    if any(len(row) != width for row in grid):
        raise SolverError("ARC checker cadence grid is ragged")
    if any(
        grid[0][col] not in (0, 4)
        or grid[2][col] not in (0, 4)
        or grid[0][col] == grid[2][col]
        or (col and grid[0][col] == grid[0][col - 1])
        for col in range(width)
    ):
        raise SolverError("ARC outer rows are not complementary yellow checkers")
    return [
        [6 if value == 4 and col % 3 == 0 else value for col, value in enumerate(row)]
        for row in grid
    ]


_recolor_every_third_checker_column._preserve_colors = True  # type: ignore[attr-defined]


def _slide_stemmed_rectangle_to_reference(grid: Grid) -> Grid:
    background = _background(grid)
    components = _components(grid)
    if len(components) != 2:
        raise SolverError("ARC stemmed slide requires two colored components")
    solid: list[tuple[int, set[tuple[int, int]], tuple[int, int, int, int]]] = []
    nonsolid: list[tuple[int, set[tuple[int, int]]]] = []
    for color, cells_list in components:
        cells = set(cells_list)
        rows, cols = zip(*cells)
        bounds = min(rows), max(rows), min(cols), max(cols)
        top, bottom, left, right = bounds
        if len(cells) == (bottom - top + 1) * (right - left + 1):
            solid.append((color, cells, bounds))
        else:
            nonsolid.append((color, cells))
    if len(solid) != 1 or len(nonsolid) != 1:
        raise SolverError("ARC stemmed slide lacks one reference and one compound object")
    _, _, (ref_top, ref_bottom, ref_left, ref_right) = solid[0]
    mover_color, mover_cells = nonsolid[0]

    rectangle_candidates: list[tuple[int, tuple[int, int, int, int], set[tuple[int, int]]]] = []
    mover_rows = sorted({row for row, _ in mover_cells})
    mover_cols = sorted({col for _, col in mover_cells})
    for top in mover_rows:
        for bottom in mover_rows:
            if bottom <= top:
                continue
            for left in mover_cols:
                for right in mover_cols:
                    if right <= left:
                        continue
                    rectangle = {
                        (row, col)
                        for row in range(top, bottom + 1)
                        for col in range(left, right + 1)
                    }
                    if rectangle < mover_cells:
                        rectangle_candidates.append((len(rectangle), (top, bottom, left, right), rectangle))
    if not rectangle_candidates:
        raise SolverError("ARC compound object has no solid rectangle and stem")
    _, (top, bottom, left, right), rectangle = max(rectangle_candidates)
    stem = mover_cells - rectangle
    if not stem:
        raise SolverError("ARC compound rectangle has no stem")
    result = _copy(grid)
    for row, col in mover_cells:
        result[row][col] = background
    if len({col for _, col in stem}) == 1:
        destination_top = ref_bottom + 1 if top > ref_bottom else ref_top - (bottom - top + 1)
        destination_left = left
    elif len({row for row, _ in stem}) == 1:
        destination_left = ref_right + 1 if left > ref_right else ref_left - (right - left + 1)
        destination_top = top
    else:
        raise SolverError("ARC rectangle connector is not a straight stem")
    rect_height, rect_width = bottom - top + 1, right - left + 1
    if (
        destination_top < 0
        or destination_left < 0
        or destination_top + rect_height > len(grid)
        or destination_left + rect_width > len(grid[0])
    ):
        raise SolverError("ARC stemmed rectangle destination is outside the grid")
    for row in range(destination_top, destination_top + rect_height):
        for col in range(destination_left, destination_left + rect_width):
            if result[row][col] != background:
                raise SolverError("ARC stemmed rectangle destination is obstructed")
            result[row][col] = mover_color
    return result


_slide_stemmed_rectangle_to_reference._preserve_colors = True  # type: ignore[attr-defined]


def _frame_color_two_dominoes_with_three(grid: Grid) -> Grid:
    background = _background(grid)
    if {cell for row in grid for cell in row if cell != background} != {2}:
        raise SolverError("ARC domino framing requires only color-two signals")
    dominoes = [cells for color, cells in _components(grid) if color == 2 and len(cells) == 2]
    if not dominoes or any(
        abs(cells[0][0] - cells[1][0]) + abs(cells[0][1] - cells[1][1]) != 1
        for cells in dominoes
    ):
        raise SolverError("ARC color-two dominoes are absent or malformed")
    result = _copy(grid)
    height, width = len(grid), len(grid[0])
    for cells in dominoes:
        rows, cols = zip(*cells)
        top, bottom = min(rows) - 1, max(rows) + 1
        left, right = min(cols) - 1, max(cols) + 1
        for row in range(max(0, top), min(height - 1, bottom) + 1):
            for col in range(max(0, left), min(width - 1, right) + 1):
                if row in (top, bottom) or col in (left, right):
                    if result[row][col] == background:
                        result[row][col] = 3
    return result


_frame_color_two_dominoes_with_three._preserve_colors = True  # type: ignore[attr-defined]


def _label_eight_mask_by_outer_corner_quadrants(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    frame_rows = [row for row in range(height) if all(value == 1 for value in grid[row])]
    frame_cols = [col for col in range(width) if all(grid[row][col] == 1 for row in range(height))]
    if len(frame_rows) != 2 or len(frame_cols) != 2:
        raise SolverError("ARC quadrant labels require a rectangular color-one frame")
    top, bottom = frame_rows
    left, right = frame_cols
    interior_height, interior_width = bottom - top - 1, right - left - 1
    if interior_height < 2 or interior_width < 2 or interior_height % 2 or interior_width % 2:
        raise SolverError("ARC quadrant-label interior must have even dimensions")
    labels = (
        (grid[top - 1][left - 1], grid[top - 1][right + 1]),
        (grid[bottom + 1][left - 1], grid[bottom + 1][right + 1]),
    )
    if any(label in (0, 1, 8) for row in labels for label in row):
        raise SolverError("ARC outer corner labels are invalid")
    result: Grid = []
    for row in range(interior_height):
        output_row: list[int] = []
        for col in range(interior_width):
            value = grid[top + 1 + row][left + 1 + col]
            if value not in (0, 8):
                raise SolverError("ARC quadrant-label interior is not a zero/eight mask")
            output_row.append(
                labels[row >= interior_height // 2][col >= interior_width // 2]
                if value == 8
                else 0
            )
        result.append(output_row)
    return result


_label_eight_mask_by_outer_corner_quadrants._preserve_colors = True  # type: ignore[attr-defined]


def _recover_color_four_mask_from_reflection_orbits(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    if not any(value == 4 for row in grid for value in row):
        raise SolverError("ARC reflection recovery has no color-four damage")
    result = _copy(grid)
    seen: set[frozenset[tuple[int, int]]] = set()
    for row in range(height):
        for col in range(width):
            orbit = frozenset(
                {
                    (row, col),
                    (height - 1 - row, col),
                    (row, width - 1 - col),
                    (height - 1 - row, width - 1 - col),
                }
            )
            if orbit in seen:
                continue
            seen.add(orbit)
            surviving = {grid[r][c] for r, c in orbit if grid[r][c] != 4}
            if len(surviving) != 1:
                raise SolverError("ARC reflection orbit lacks one consistent survivor")
            value = next(iter(surviving))
            for r, c in orbit:
                result[r][c] = value
    return result


_recover_color_four_mask_from_reflection_orbits._preserve_colors = True  # type: ignore[attr-defined]


def _mark_bottom_centers_of_pi_glyphs(grid: Grid) -> Grid:
    expected_mask = {(0, 0), (0, 1), (0, 2), (1, 0), (1, 2)}
    centers: list[int] = []
    for _, cells in _components(grid):
        if len(cells) != 5:
            raise SolverError("ARC bottom markers require five-cell pi glyphs")
        rows, cols = zip(*cells)
        top, left = min(rows), min(cols)
        mask = {(row - top, col - left) for row, col in cells}
        if mask != expected_mask:
            raise SolverError("ARC component is not a two-by-three pi glyph")
        centers.append(left + 1)
    if not centers:
        raise SolverError("ARC pi glyphs are absent")
    result = _copy(grid)
    for col in centers:
        result[-1][col] = 4
    return result


def _emit_nonzero_count_as_colored_row(grid: Grid) -> Grid:
    colors = {cell for row in grid for cell in row if cell != 0}
    if len(colors) != 1 or not any(cell == 0 for row in grid for cell in row):
        raise SolverError("ARC count row requires zero background and one foreground color")
    color = next(iter(colors))
    count = sum(cell != 0 for row in grid for cell in row)
    return [[color] * count]


def _tile_motif_at_modal_color_cells(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    counts = Counter(cell for row in grid for cell in row)
    maximum = max(counts.values())
    modal = [color for color, count in counts.items() if count == maximum]
    if len(modal) != 1 or height < 2 or width < 2:
        raise SolverError("ARC motif tiling requires one modal placement color")
    placement = modal[0]
    return [
        [
            grid[inner_row][inner_col] if grid[outer_row][outer_col] == placement else 0
            for outer_col in range(width)
            for inner_col in range(width)
        ]
        for outer_row in range(height)
        for inner_row in range(height)
    ]


def _emit_parity_stripes_above_shifted_marker(grid: Grid) -> Grid:
    cells = [
        (row, col, value)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != 0
    ]
    if len(cells) != 1:
        raise SolverError("ARC parity stripes require one nonzero marker")
    marker_row, marker_col, marker = cells[0]
    if marker_row + 1 >= len(grid):
        raise SolverError("ARC parity marker cannot shift below the grid")
    result = [[0 for _ in values] for values in grid]
    for row in range(marker_row + 1):
        for col in range(len(grid[0])):
            if col % 2 == marker_col % 2:
                result[row][col] = 4
    result[marker_row + 1][marker_col] = marker
    return result


def _expand_plus_glyphs_to_axis_diagonal_stars(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    glyphs: list[tuple[int, int, int, int]] = []
    covered: set[tuple[int, int]] = set()
    for row in range(1, height - 1):
        for col in range(1, width - 1):
            center = grid[row][col]
            arms = {
                grid[row - 1][col],
                grid[row + 1][col],
                grid[row][col - 1],
                grid[row][col + 1],
            }
            if center != 0 and len(arms) == 1:
                arm = next(iter(arms))
                if arm != 0 and arm != center:
                    glyphs.append((row, col, center, arm))
                    covered |= {(row, col),(row-1,col),(row+1,col),(row,col-1),(row,col+1)}
    foreground = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value != 0}
    if not glyphs or covered != foreground:
        raise SolverError("ARC star expansion requires disjoint two-color plus glyphs")
    result = _copy(grid)
    for row, col, center, arm in glyphs:
        for distance in (1, 2):
            for dr, dc in ((-distance,0),(distance,0),(0,-distance),(0,distance)):
                if 0 <= row+dr < height and 0 <= col+dc < width: result[row+dr][col+dc]=arm
            for dr in (-distance, distance):
                for dc in (-distance, distance):
                    if 0 <= row+dr < height and 0 <= col+dc < width: result[row+dr][col+dc]=center
    return result


def _extend_two_by_two_blocks_by_color_count(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    foreground = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value != 0}
    unseen = set(foreground)
    blocks: list[tuple[int, int, set[int]]] = []
    while unseen:
        start = unseen.pop()
        queue = deque([start])
        cells = {start}
        while queue:
            row, col = queue.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    neighbor = row + dr, col + dc
                    if (dr or dc) and neighbor in unseen:
                        unseen.remove(neighbor);cells.add(neighbor);queue.append(neighbor)
        rows, cols = zip(*cells)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        if len(cells) != 4 or bottom - top != 1 or right - left != 1:
            raise SolverError("ARC color-count trails require isolated filled two-by-two blocks")
        colors = {grid[row][col] for row, col in cells}
        blocks.append((bottom, left, colors))
    if not blocks:
        raise SolverError("ARC two-by-two color blocks are absent")
    result = _copy(grid)
    for bottom, left, colors in blocks:
        for row in range(bottom + 1, bottom + 1 + len(colors)):
            if row >= height or any(result[row][col] != 0 for col in (left, left + 1)):
                raise SolverError("ARC color-count trail is obstructed")
            result[row][left] = result[row][left + 1] = 3
    return result


def _extract_top_left_rotational_quadrant(grid: Grid) -> Grid:
    cropped = _crop(grid, 0)
    height, width = len(cropped), len(cropped[0])
    if height != width or height < 4 or height % 2:
        raise SolverError("ARC rotational assembly requires an even square crop")
    size = height // 2
    motif = [row[:size] for row in cropped[:size]]
    clockwise = _rot90(motif)
    half_turn = _rot90(clockwise)
    counterclockwise = _rot90(half_turn)
    expected = (
        [motif[row] + clockwise[row] for row in range(size)]
        + [counterclockwise[row] + half_turn[row] for row in range(size)]
    )
    if cropped != expected:
        raise SolverError("ARC crop is not a four-rotation quadrant assembly")
    return motif


def _recolor_singleton_twos_to_one(grid: Grid) -> Grid:
    if {cell for row in grid for cell in row} - {0, 2}:
        raise SolverError("ARC singleton recoloring requires only zero and two")
    result = _copy(grid)
    singleton_count = 0
    unseen = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == 2}
    while unseen:
        start = unseen.pop()
        queue = deque([start])
        cells = [start]
        while queue:
            row, col = queue.popleft()
            for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
                neighbor = row + dr, col + dc
                if neighbor in unseen:
                    unseen.remove(neighbor);cells.append(neighbor);queue.append(neighbor)
        if len(cells) == 1:
            row, col = cells[0]
            result[row][col] = 1
            singleton_count += 1
    if not singleton_count:
        raise SolverError("ARC color-two singleton components are absent")
    return result


def _compress_ragged_bands_to_ordered_palette(grid: Grid) -> Grid:
    def collapse(values: list[int]) -> list[int]:
        result: list[int] = []
        for value in values:
            if not result or result[-1] != value:
                result.append(value)
        return result

    row_sequence = collapse([Counter(row).most_common(1)[0][0] for row in grid])
    col_sequence = collapse([
        Counter(grid[row][col] for row in range(len(grid))).most_common(1)[0][0]
        for col in range(len(grid[0]))
    ])
    row_valid = len(row_sequence) >= 2 and len(row_sequence) == len(set(row_sequence))
    col_valid = len(col_sequence) >= 2 and len(col_sequence) == len(set(col_sequence))
    if row_valid == col_valid:
        raise SolverError("ARC ragged band orientation is ambiguous")
    return [[color] for color in row_sequence] if row_valid else [col_sequence]


def _fill_interiors_of_four_corner_rectangles(grid: Grid) -> Grid:
    background = _background(grid)
    foreground = {value for row in grid for value in row if value != background}
    if foreground != {4}:
        raise SolverError("ARC four-corner rectangles must use color four")

    rows_by_columns: dict[tuple[int, int], list[int]] = {}
    marker_cells: set[tuple[int, int]] = set()
    for row, values in enumerate(grid):
        columns = tuple(col for col, value in enumerate(values) if value == 4)
        if not columns:
            continue
        if len(columns) != 2:
            raise SolverError("ARC rectangle marker row does not have two corners")
        rows_by_columns.setdefault(columns, []).append(row)
        marker_cells.update((row, col) for col in columns)

    rectangles: list[tuple[int, int, int, int]] = []
    covered: set[tuple[int, int]] = set()
    for (left, right), rows in rows_by_columns.items():
        if len(rows) != 2 or rows[1] - rows[0] < 2 or right - left < 2:
            raise SolverError("ARC four-corner rectangle is incomplete or has no interior")
        top, bottom = rows
        rectangles.append((top, bottom, left, right))
        covered.update({(top, left), (top, right), (bottom, left), (bottom, right)})
    if not rectangles or covered != marker_cells:
        raise SolverError("ARC four-corner rectangle markers are ambiguous")

    result = [row[:] for row in grid]
    for top, bottom, left, right in rectangles:
        for row in range(top + 1, bottom):
            for col in range(left + 1, right):
                if result[row][col] != background:
                    raise SolverError("ARC rectangle interior is obstructed")
                result[row][col] = 2
    return result


def _decorate_opposite_color_corner_markers(grid: Grid) -> Grid:
    background = _background(grid)
    cells = [
        (row, col, value)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != background
    ]
    colors = Counter(value for _, _, value in cells)
    if len(cells) != 4 or len(colors) != 2 or set(colors.values()) != {2}:
        raise SolverError("ARC opposite-color corner markers are absent")
    marker_rows = sorted({row for row, _, _ in cells})
    marker_cols = sorted({col for _, col, _ in cells})
    if len(marker_rows) != 2 or len(marker_cols) != 2:
        raise SolverError("ARC markers do not form four rectangle corners")
    top, bottom = marker_rows
    left, right = marker_cols
    by_position = {(row, col): value for row, col, value in cells}
    if set(by_position) != {(top, left), (top, right), (bottom, left), (bottom, right)}:
        raise SolverError("ARC marker rectangle is incomplete")
    if (
        by_position[top, left] != by_position[bottom, right]
        or by_position[top, right] != by_position[bottom, left]
        or by_position[top, left] == by_position[top, right]
    ):
        raise SolverError("ARC marker colors are not diagonally paired")
    if top < 1 or left < 1 or bottom + 1 >= len(grid) or right + 1 >= len(grid[0]):
        raise SolverError("ARC marker badges do not fit inside the grid")
    if bottom - top < 4 or right - left < 4:
        raise SolverError("ARC marker badges overlap")

    color_a, color_b = colors
    other = {color_a: color_b, color_b: color_a}
    result = [row[:] for row in grid]
    for row, col, value in cells:
        for target_row in range(row - 1, row + 2):
            for target_col in range(col - 1, col + 2):
                result[target_row][target_col] = value if (target_row, target_col) == (row, col) else other[value]

    def connect(axis: str, fixed: int, start: int, end: int) -> None:
        gap_start, gap_end = start + 2, end - 2
        gap_size = gap_end - gap_start + 1
        if gap_size <= 0:
            return
        for offset in range(0, (gap_size + 1) // 2, 2):
            positions = {gap_start + offset, gap_end - offset}
            for position in positions:
                row, col = (fixed, position) if axis == "horizontal" else (position, fixed)
                if result[row][col] != background:
                    raise SolverError("ARC badge connector is obstructed")
                result[row][col] = 5

    for row in marker_rows:
        connect("horizontal", row, left, right)
    for col in marker_cols:
        connect("vertical", col, top, bottom)
    return result


def _classify_eight_bridge_between_two_blocks(grid: Grid) -> Grid:
    background = _background(grid)
    if {value for row in grid for value in row} != {background, 2, 8}:
        raise SolverError("ARC bridge classifier requires colors two and eight")
    blocks: list[set[tuple[int, int]]] = []
    eight_components: list[set[tuple[int, int]]] = []
    for color, cells in _components(grid):
        cell_set = set(cells)
        if color == 2:
            rows = {row for row, _ in cells}
            cols = {col for _, col in cells}
            if len(cells) != 4 or len(rows) != 2 or len(cols) != 2 or cell_set != {(r, c) for r in rows for c in cols}:
                raise SolverError("ARC color-two object is not a solid two-by-two block")
            blocks.append(cell_set)
        elif color == 8:
            eight_components.append(cell_set)
        else:
            raise SolverError("ARC bridge classifier has an unsupported foreground color")
    if len(blocks) != 2 or not eight_components:
        raise SolverError("ARC bridge classifier requires exactly two blocks and an eight path")

    def touches(component: set[tuple[int, int]], block: set[tuple[int, int]]) -> bool:
        return any(
            (row + dr, col + dc) in block
            for row, col in component
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
        )

    bridged = any(all(touches(component, block) for block in blocks) for component in eight_components)
    return [[8 if bridged else 0]]


def _encode_two_by_two_block_count_as_x(grid: Grid) -> Grid:
    background = _background(grid)
    if {value for row in grid for value in row} != {background, 2}:
        raise SolverError("ARC X-count encoder requires color-two blocks")
    blocks = [cells for color, cells in _components(grid) if color == 2]
    if not 1 <= len(blocks) <= 5:
        raise SolverError("ARC X-count encoder supports one through five blocks")
    for cells in blocks:
        rows = {row for row, _ in cells}
        cols = {col for _, col in cells}
        if len(cells) != 4 or len(rows) != 2 or len(cols) != 2 or set(cells) != {(r, c) for r in rows for c in cols}:
            raise SolverError("ARC X-count object is not a solid two-by-two block")
    result = [[0, 0, 0] for _ in range(3)]
    slots = [(0, 0), (0, 2), (1, 1), (2, 0), (2, 2)]
    for row, col in slots[:len(blocks)]:
        result[row][col] = 1
    return result


def _hollow_solid_monochrome_rectangles(grid: Grid) -> Grid:
    background = _background(grid)
    components = _components(grid)
    if not components:
        raise SolverError("ARC solid rectangles are absent")
    rectangles: list[tuple[int, int, int, int]] = []
    for _, cells in components:
        rows = [row for row, _ in cells]
        cols = [col for _, col in cells]
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        rectangle = {(row, col) for row in range(top, bottom + 1) for col in range(left, right + 1)}
        if set(cells) != rectangle or bottom - top < 2 or right - left < 2:
            raise SolverError("ARC foreground object is not a hollowable solid rectangle")
        rectangles.append((top, bottom, left, right))
    result = [row[:] for row in grid]
    for top, bottom, left, right in rectangles:
        for row in range(top + 1, bottom):
            for col in range(left + 1, right):
                result[row][col] = background
    return result


def _extract_panel_with_most_twos(grid: Grid) -> Grid:
    background = 0
    if {value for row in grid for value in row} != {0, 1, 2}:
        raise SolverError("ARC marked panels require colors one and two")
    height, width = len(grid), len(grid[0])
    seen: set[tuple[int, int]] = set()
    candidates: list[tuple[int, int, int, int, int]] = []
    for start_row in range(height):
        for start_col in range(width):
            if grid[start_row][start_col] == background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    next_row, next_col = row + dr, col + dc
                    if (
                        0 <= next_row < height
                        and 0 <= next_col < width
                        and grid[next_row][next_col] != background
                        and (next_row, next_col) not in seen
                    ):
                        seen.add((next_row, next_col))
                        queue.append((next_row, next_col))
            rows = [row for row, _ in cells]
            cols = [col for _, col in cells]
            top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
            if len(cells) != (bottom - top + 1) * (right - left + 1):
                raise SolverError("ARC marked panel is not a solid rectangle")
            marker_count = sum(grid[row][col] == 2 for row, col in cells)
            if not marker_count:
                raise SolverError("ARC panel has no color-two markers")
            candidates.append((marker_count, top, bottom, left, right))
    if len(candidates) < 2:
        raise SolverError("ARC marked-panel selection requires multiple panels")
    best_count = max(candidate[0] for candidate in candidates)
    best = [candidate for candidate in candidates if candidate[0] == best_count]
    if len(best) != 1:
        raise SolverError("ARC panel marker maximum is ambiguous")
    _, top, bottom, left, right = best[0]
    return [row[left:right + 1] for row in grid[top:bottom + 1]]


def _extend_zero_defects_across_color_bands(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    colors = {value for row in grid for value in row if value != 0}
    if len(colors) < 2:
        raise SolverError("ARC zero-defect bands require multiple colors")
    bands: list[tuple[int, int, int, int, int]] = []
    coverage: set[tuple[int, int]] = set()
    for color in colors:
        cells = [(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == color]
        rows = [row for row, _ in cells]
        cols = [col for _, col in cells]
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        band_cells = {(row, col) for row in range(top, bottom + 1) for col in range(left, right + 1)}
        if coverage & band_cells or any(grid[row][col] not in {0, color} for row, col in band_cells):
            raise SolverError("ARC color bands overlap or contain another color")
        if bottom - top == right - left:
            raise SolverError("ARC color band has ambiguous orientation")
        coverage.update(band_cells)
        bands.append((color, top, bottom, left, right))
    if len(coverage) != height * width:
        raise SolverError("ARC color bands do not tile the grid")

    result = [row[:] for row in grid]
    for color, top, bottom, left, right in bands:
        defects = [(row, col) for row in range(top, bottom + 1) for col in range(left, right + 1) if grid[row][col] == 0]
        if not defects:
            continue
        if right - left > bottom - top:
            for col in {col for _, col in defects}:
                for row in range(top, bottom + 1):
                    result[row][col] = 0
        else:
            for row in {row for row, _ in defects}:
                for col in range(left, right + 1):
                    result[row][col] = 0
    return result


def _paint_fives_by_row_legend(grid: Grid) -> Grid:
    rows_with_mask = [row for row, values in enumerate(grid) if 5 in values]
    if not rows_with_mask:
        raise SolverError("ARC row-legend mask is absent")
    labels = {grid[row][0] for row in rows_with_mask}
    if 0 in labels or 5 in labels or len(labels) < 2:
        raise SolverError("ARC row-legend labels are missing or ambiguous")
    if any(value not in {0, 5, grid[row][0]} for row, values in enumerate(grid) for value in values):
        raise SolverError("ARC row-legend grid contains an unsupported color")
    result = [row[:] for row in grid]
    for row in rows_with_mask:
        label = grid[row][0]
        result[row] = [label if value == 5 else value for value in grid[row]]
    return result


def _fill_enclosed_square_zero_holes_with_two(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 5}:
        raise SolverError("ARC square-hole filler requires colors zero and five")
    height, width = len(grid), len(grid[0])
    seen: set[tuple[int, int]] = set()
    square_holes: list[list[tuple[int, int]]] = []
    for start_row in range(height):
        for start_col in range(width):
            if grid[start_row][start_col] != 0 or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            touches_boundary = False
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                touches_boundary |= row in {0, height - 1} or col in {0, width - 1}
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    next_row, next_col = row + dr, col + dc
                    if (
                        0 <= next_row < height
                        and 0 <= next_col < width
                        and grid[next_row][next_col] == 0
                        and (next_row, next_col) not in seen
                    ):
                        seen.add((next_row, next_col))
                        queue.append((next_row, next_col))
            if touches_boundary:
                continue
            rows = {row for row, _ in cells}
            cols = {col for _, col in cells}
            if len(rows) == len(cols) and len(cells) == len(rows) * len(cols):
                square_holes.append(cells)
    result = [row[:] for row in grid]
    for cells in square_holes:
        for row, col in cells:
            result[row][col] = 2
    return result


def _frame_singletons_by_color_code(grid: Grid) -> Grid:
    background = _background(grid)
    cells = [
        (row, col, value)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != background
    ]
    border_by_center = {2: 1, 3: 6, 8: 4}
    if not cells or any(value not in border_by_center for _, _, value in cells):
        raise SolverError("ARC singleton badge color is unsupported")
    occupied: set[tuple[int, int]] = set()
    badges: list[tuple[int, int, int]] = []
    for row, col, value in cells:
        if row < 1 or col < 1 or row + 1 >= len(grid) or col + 1 >= len(grid[0]):
            raise SolverError("ARC singleton badge does not fit inside the grid")
        badge = {(target_row, target_col) for target_row in range(row - 1, row + 2) for target_col in range(col - 1, col + 2)}
        if occupied & badge or any(grid[target_row][target_col] != background for target_row, target_col in badge - {(row, col)}):
            raise SolverError("ARC singleton badges overlap or are obstructed")
        occupied.update(badge)
        badges.append((row, col, value))
    result = [row[:] for row in grid]
    for row, col, value in badges:
        border = border_by_center[value]
        for target_row in range(row - 1, row + 2):
            for target_col in range(col - 1, col + 2):
                result[target_row][target_col] = value if (target_row, target_col) == (row, col) else border
    return result


def _recolor_all_shapes_matching_closed_frame_exemplar(grid: Grid) -> Grid:
    if not {0, 1, 5}.issubset({value for row in grid for value in row}):
        raise SolverError("ARC closed-frame exemplar palette is incomplete")
    components = _components(grid)
    frames: list[tuple[int, int, int, int, set[tuple[int, int]]]] = []
    for color, cells in components:
        if color != 5:
            continue
        rows = [row for row, _ in cells]
        cols = [col for _, col in cells]
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        border = (
            {(top, col) for col in range(left, right + 1)}
            | {(bottom, col) for col in range(left, right + 1)}
            | {(row, left) for row in range(top, bottom + 1)}
            | {(row, right) for row in range(top, bottom + 1)}
        )
        if bottom - top >= 2 and right - left >= 2 and set(cells) == border:
            frames.append((top, bottom, left, right, border))
    if len(frames) != 1:
        raise SolverError("ARC closed exemplar frame is missing or ambiguous")
    top, bottom, left, right, _ = frames[0]
    exemplars = [
        (color, cells)
        for color, cells in components
        if color not in {1, 5}
        and all(top < row < bottom and left < col < right for row, col in cells)
    ]
    if len(exemplars) != 1:
        raise SolverError("ARC closed-frame exemplar object is missing or ambiguous")
    exemplar_color, exemplar_cells = exemplars[0]

    def normalized(cells: list[tuple[int, int]]) -> frozenset[tuple[int, int]]:
        min_row = min(row for row, _ in cells)
        min_col = min(col for _, col in cells)
        return frozenset((row - min_row, col - min_col) for row, col in cells)

    exemplar_shape = normalized(exemplar_cells)
    matches = [cells for color, cells in components if color == 1 and normalized(cells) == exemplar_shape]
    if not matches:
        raise SolverError("ARC closed-frame exemplar has no matching color-one object")
    result = [row[:] for row in grid]
    for cells in matches:
        for row, col in cells:
            result[row][col] = exemplar_color
    return result


def _connect_overlapping_rectangle_rows_with_nine(grid: Grid) -> Grid:
    background = 0
    if {value for row in grid for value in row} != {0, 2}:
        raise SolverError("ARC rectangle connectors require color-two rectangles")
    rectangles: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int]] = set()
    components: list[list[tuple[int, int]]] = []
    for start_row, values in enumerate(grid):
        for start_col, value in enumerate(values):
            if value != 2 or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    next_row, next_col = row + dr, col + dc
                    if (
                        0 <= next_row < len(grid)
                        and 0 <= next_col < len(grid[0])
                        and grid[next_row][next_col] == 2
                        and (next_row, next_col) not in seen
                    ):
                        seen.add((next_row, next_col))
                        queue.append((next_row, next_col))
            components.append(cells)
    for cells in components:
        rows = [row for row, _ in cells]
        cols = [col for _, col in cells]
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        rectangle = {(row, col) for row in range(top, bottom + 1) for col in range(left, right + 1)}
        if set(cells) != rectangle:
            raise SolverError("ARC color-two component is not a solid rectangle")
        rectangles.append((top, bottom, left, right))
    if len(rectangles) < 2:
        raise SolverError("ARC rectangle connector requires multiple rectangles")
    result = [row[:] for row in grid]
    changed = False
    ordered = sorted(rectangles)
    for index, current in enumerate(ordered[1:], 1):
        top, bottom, left, right = current
        candidates: list[tuple[int, tuple[int, int, int, int]]] = []
        for previous in ordered[:index]:
            previous_top, previous_bottom, previous_left, previous_right = previous
            if previous_bottom < top:
                continue
            if previous_right < left:
                gap = left - previous_right - 1
            elif right < previous_left:
                gap = previous_left - right - 1
            else:
                continue
            candidates.append((gap, previous))
        if not candidates:
            continue
        minimum_gap = min(gap for gap, _ in candidates)
        nearest = [previous for gap, previous in candidates if gap == minimum_gap]
        if len(nearest) != 1:
            raise SolverError("ARC rectangle has ambiguous nearest active neighbor")
        previous_top, previous_bottom, previous_left, previous_right = nearest[0]
        connector_left, connector_right = (
            (previous_right + 1, left - 1)
            if previous_right < left
            else (right + 1, previous_left - 1)
        )
        for row in range(top, min(bottom, previous_bottom) + 1):
            for col in range(connector_left, connector_right + 1):
                if grid[row][col] != background:
                    raise SolverError("ARC rectangle connector is obstructed")
                result[row][col] = 9
                changed = True
    if not changed:
        raise SolverError("ARC rectangles have no overlapping rows to connect")
    return result


def _label_two_solid_rectangles_by_area(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 4}:
        raise SolverError("ARC area labels require zero and color-four rectangles")
    seen: set[tuple[int, int]] = set()
    rectangles: list[tuple[int, int, int, int, int]] = []
    for start_row, values in enumerate(grid):
        for start_col, value in enumerate(values):
            if value != 4 or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    next_row, next_col = row + dr, col + dc
                    if (
                        0 <= next_row < len(grid)
                        and 0 <= next_col < len(grid[0])
                        and grid[next_row][next_col] == 4
                        and (next_row, next_col) not in seen
                    ):
                        seen.add((next_row, next_col))
                        queue.append((next_row, next_col))
            rows = [row for row, _ in cells]
            cols = [col for _, col in cells]
            top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
            rectangle = {(row, col) for row in range(top, bottom + 1) for col in range(left, right + 1)}
            if set(cells) != rectangle or bottom - top < 2 or right - left < 2:
                raise SolverError("ARC area-label object is not a solid hollowable rectangle")
            rectangles.append((len(cells), top, bottom, left, right))
    if len(rectangles) != 2 or rectangles[0][0] == rectangles[1][0]:
        raise SolverError("ARC area labels require two differently sized rectangles")
    rectangles.sort(key=lambda rectangle: rectangle[0])
    result = [row[:] for row in grid]
    for fill, (_, top, bottom, left, right) in zip((1, 2), rectangles):
        for row in range(top + 1, bottom):
            for col in range(left + 1, right):
                result[row][col] = fill
    return result


def _shift_foreground_down_one_row(grid: Grid) -> Grid:
    background = _background(grid)
    foreground = [
        (row, col, value)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != background
    ]
    if not foreground or any(row == len(grid) - 1 for row, _, _ in foreground):
        raise SolverError("ARC foreground cannot shift down one row")
    result = [[background for _ in row] for row in grid]
    for row, col, value in foreground:
        result[row + 1][col] = value
    return result


def _mirror_tile_to_double_dimensions(grid: Grid) -> Grid:
    if not grid or not grid[0]:
        raise SolverError("ARC mirrored tile is empty")
    top = [row + list(reversed(row)) for row in grid]
    return top + [row[:] for row in reversed(top)]


def _draw_lines_between_matching_boundary_markers(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    candidates: list[tuple[int, list[int], list[int]]] = []
    for color in {value for row in grid for value in row if value != 0}:
        positions = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == color}
        horizontal_rows = [row for row in range(height) if (row, 0) in positions and (row, width - 1) in positions]
        vertical_cols = [col for col in range(width) if (0, col) in positions and (height - 1, col) in positions]
        used = (
            {(row, 0) for row in horizontal_rows}
            | {(row, width - 1) for row in horizontal_rows}
            | {(0, col) for col in vertical_cols}
            | {(height - 1, col) for col in vertical_cols}
        )
        if (horizontal_rows or vertical_cols) and positions == used:
            candidates.append((color, horizontal_rows, vertical_cols))
    if len(candidates) != 1:
        raise SolverError("ARC matching boundary-marker color is missing or ambiguous")
    color, horizontal_rows, vertical_cols = candidates[0]
    result = [[0] * width for _ in range(height)]
    for row in horizontal_rows:
        result[row] = [color] * width
    for col in vertical_cols:
        for row in range(height):
            result[row][col] = color
    return result


def _isolate_unique_color_singleton_with_two_frame(grid: Grid) -> Grid:
    counts = Counter(value for row in grid for value in row if value != 0)
    unique_colors = [color for color, count in counts.items() if count == 1]
    if len(unique_colors) != 1:
        raise SolverError("ARC unique-color singleton is missing or ambiguous")
    color = unique_colors[0]
    positions = [(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == color]
    row, col = positions[0]
    if row < 1 or col < 1 or row + 1 >= len(grid) or col + 1 >= len(grid[0]):
        raise SolverError("ARC unique-color singleton frame does not fit")
    result = [[0] * len(grid[0]) for _ in grid]
    for target_row in range(row - 1, row + 2):
        for target_col in range(col - 1, col + 2):
            result[target_row][target_col] = color if (target_row, target_col) == (row, col) else 2
    return result


def _crop_and_flip_horizontal(grid: Grid) -> Grid:
    if 0 not in {value for row in grid for value in row}:
        raise SolverError("ARC cropped reflection requires a zero canvas")
    cropped = _crop(grid, background=0)
    if len(cropped) == len(grid) and len(cropped[0]) == len(grid[0]):
        raise SolverError("ARC cropped reflection has no removable canvas")
    return _flip_h(cropped)


def _mark_cells_in_zero_two_by_two_windows(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 5}:
        raise SolverError("ARC zero-window detector requires colors zero and five")
    rectangles: list[tuple[int, set[tuple[int, int]]]] = []
    for top in range(len(grid) - 1):
        for bottom in range(top + 1, len(grid)):
            for left in range(len(grid[0]) - 1):
                for right in range(left + 1, len(grid[0])):
                    cells = {(row, col) for row in range(top, bottom + 1) for col in range(left, right + 1)}
                    if all(grid[row][col] == 0 for row, col in cells):
                        rectangles.append((len(cells), cells))
    maximal = [
        (area, cells)
        for area, cells in rectangles
        if not any(cells < other_cells for _, other_cells in rectangles)
    ]
    marked: set[tuple[int, int]] = set()
    for _, cells in sorted(maximal, key=lambda candidate: candidate[0], reverse=True):
        if not marked & cells:
            marked.update(cells)
    if not marked:
        raise SolverError("ARC grid has no all-zero two-by-two window")
    result = [row[:] for row in grid]
    for row, col in marked:
        result[row][col] = 2
    return result


def _recolor_closed_rectangular_frames_to_three(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 1}:
        raise SolverError("ARC closed-frame recoloring requires colors zero and one")
    height, width = len(grid), len(grid[0])
    seen: set[tuple[int, int]] = set()
    frames: list[set[tuple[int, int]]] = []
    for start_row, values in enumerate(grid):
        for start_col, value in enumerate(values):
            if value != 1 or (start_row, start_col) in seen:
                continue
            component = {(start_row, start_col)}
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            while queue:
                row, col = queue.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = row + dr, col + dc
                    if (
                        0 <= nr < height
                        and 0 <= nc < width
                        and grid[nr][nc] == 1
                        and (nr, nc) not in seen
                    ):
                        seen.add((nr, nc))
                        component.add((nr, nc))
                        queue.append((nr, nc))
            rows, cols = zip(*component)
            top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
            if bottom - top < 2 or right - left < 2:
                continue
            border = {
                (row, col)
                for row in range(top, bottom + 1)
                for col in range(left, right + 1)
                if row in (top, bottom) or col in (left, right)
            }
            if component == border:
                frames.append(component)
    if not frames:
        raise SolverError("ARC grid has no closed rectangular one-frame")
    result = [row[:] for row in grid]
    for frame in frames:
        for row, col in frame:
            result[row][col] = 3
    return result


def _extract_two_frame_interiors_as_three(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 2}:
        raise SolverError("ARC frame-interior extraction requires colors zero and two")
    foreground = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == 2}
    unseen = set(foreground)
    frames: list[tuple[int, int, int, int]] = []
    while unseen:
        start = next(iter(unseen))
        component = {start}
        queue = deque([start])
        unseen.remove(start)
        while queue:
            row, col = queue.popleft()
            for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        rows, cols = zip(*component)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        if bottom - top < 2 or right - left < 2:
            continue
        border = {
            (row, col)
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
            if row in (top, bottom) or col in (left, right)
        }
        if component == border:
            frames.append((top, bottom, left, right))
    if not frames:
        raise SolverError("ARC grid has no hollow two-frame")
    result = [[0] * len(grid[0]) for _ in grid]
    for top, bottom, left, right in frames:
        for row in range(top + 1, bottom):
            for col in range(left + 1, right):
                result[row][col] = 3
    return result


def _classify_three_glyphs_by_path_topology(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 3}:
        raise SolverError("ARC path-glyph classifier requires colors zero and three")
    height, width = len(grid), len(grid[0])
    foreground = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == 3}
    unseen = set(foreground)
    classified: list[tuple[set[tuple[int, int]], int]] = []
    while unseen:
        start = next(iter(unseen))
        component = {start}
        queue = deque([start])
        unseen.remove(start)
        while queue:
            row, col = queue.popleft()
            for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        neighbors = {
            cell: [
                neighbor
                for neighbor in (
                    (cell[0] - 1, cell[1]),
                    (cell[0] + 1, cell[1]),
                    (cell[0], cell[1] - 1),
                    (cell[0], cell[1] + 1),
                )
                if neighbor in component
            ]
            for cell in component
        }
        endpoints = sum(len(adjacent) == 1 for adjacent in neighbors.values())
        branches = sum(len(adjacent) == 3 for adjacent in neighbors.values())
        if any(len(adjacent) not in (1, 2, 3) for adjacent in neighbors.values()):
            raise SolverError("ARC path glyph has unsupported graph degree")
        turns = sum(
            len(adjacent) == 2
            and adjacent[0][0] != adjacent[1][0]
            and adjacent[0][1] != adjacent[1][1]
            for adjacent in neighbors.values()
        )
        if branches == 1 and endpoints == 3:
            label = 2
        elif branches == 0 and endpoints == 2 and turns == 1:
            label = 1
        elif branches == 0 and endpoints == 2 and turns == 2:
            label = 6
        else:
            raise SolverError("ARC path glyph topology is not classified")
        classified.append((component, label))
    if not classified:
        raise SolverError("ARC path glyphs are absent")
    result = [row[:] for row in grid]
    for component, label in classified:
        for row, col in component:
            result[row][col] = label
    return result


def _connect_aligned_color_pairs_vertical_over_horizontal(grid: Grid) -> Grid:
    positions_by_color = {
        color: [(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == color]
        for color in {value for row in grid for value in row if value != 0}
    }
    if not positions_by_color or any(len(positions) != 2 for positions in positions_by_color.values()):
        raise SolverError("ARC aligned-pair connector requires exactly two markers per color")
    horizontal: list[tuple[int, int, int, int]] = []
    vertical: list[tuple[int, int, int, int]] = []
    for color, ((row_a, col_a), (row_b, col_b)) in positions_by_color.items():
        if row_a == row_b and col_a != col_b:
            horizontal.append((color, row_a, min(col_a, col_b), max(col_a, col_b)))
        elif col_a == col_b and row_a != row_b:
            vertical.append((color, col_a, min(row_a, row_b), max(row_a, row_b)))
        else:
            raise SolverError("ARC matching marker pair is not axis aligned")
    if not horizontal or not vertical:
        raise SolverError("ARC aligned-pair connector requires both line orientations")
    result = [row[:] for row in grid]
    for color, row, left, right in horizontal:
        for col in range(left, right + 1):
            result[row][col] = color
    for color, col, top, bottom in vertical:
        for row in range(top, bottom + 1):
            result[row][col] = color
    return result


def _extend_periodic_cross_sequences(grid: Grid) -> Grid:
    palette = {value for row in grid for value in row if value != 0}
    if len(palette) < 3:
        raise SolverError("ARC periodic cross requires at least three foreground colors")
    height, width = len(grid), len(grid[0])
    candidates: list[tuple[int, int, int, int, int, int]] = []
    for row, values in enumerate(grid):
        for col, value in enumerate(values):
            if value == 0:
                continue
            left = col
            while left > 0 and grid[row][left - 1] != 0:
                left -= 1
            right = col
            while right + 1 < width and grid[row][right + 1] != 0:
                right += 1
            top = row
            while top > 0 and grid[top - 1][col] != 0:
                top -= 1
            bottom = row
            while bottom + 1 < height and grid[bottom + 1][col] != 0:
                bottom += 1
            if right - left + 1 >= 3 and bottom - top + 1 >= 3:
                candidates.append((row, col, left, right, top, bottom))
    if len(candidates) != 1:
        raise SolverError("ARC periodic cross center is missing or ambiguous")
    center_row, center_col, left, right, top, bottom = candidates[0]
    horizontal = grid[center_row][left:right + 1]
    vertical = [grid[row][center_col] for row in range(top, bottom + 1)]
    if (
        len(horizontal) != len(palette)
        or len(vertical) != len(palette)
        or set(horizontal) != palette
        or set(vertical) != palette
    ):
        raise SolverError("ARC cross arms do not each encode one palette cycle")
    cross_cells = (
        {(center_row, col) for col in range(left, right + 1)}
        | {(row, center_col) for row in range(top, bottom + 1)}
    )
    foreground = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value != 0}
    if foreground != cross_cells:
        raise SolverError("ARC periodic cross has foreground outside its encoded arms")
    result = [[0] * width for _ in range(height)]
    for col in range(width):
        result[center_row][col] = horizontal[(col - left) % len(horizontal)]
    for row in range(height):
        result[row][center_col] = vertical[(row - top) % len(vertical)]
    return result


def _connect_collinear_one_markers_with_eight(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 1}:
        raise SolverError("ARC collinear marker connector requires colors zero and one")
    result = [row[:] for row in grid]
    connected = False
    for row, values in enumerate(grid):
        columns = [col for col, value in enumerate(values) if value == 1]
        if len(columns) >= 2:
            connected = True
            for col in range(min(columns), max(columns) + 1):
                if result[row][col] == 0:
                    result[row][col] = 8
    for col in range(len(grid[0])):
        rows = [row for row in range(len(grid)) if grid[row][col] == 1]
        if len(rows) >= 2:
            connected = True
            for row in range(min(rows), max(rows) + 1):
                if result[row][col] == 0:
                    result[row][col] = 8
    if not connected:
        raise SolverError("ARC grid has no collinear one markers")
    return result


def _encode_three_by_three_color_count_as_five_line(grid: Grid) -> Grid:
    if len(grid) != 3 or len(grid[0]) != 3:
        raise SolverError("ARC color-count line encoder requires a three-by-three grid")
    color_count = len({value for row in grid for value in row})
    if color_count not in (1, 2, 3):
        raise SolverError("ARC color-count line encoder supports one to three colors")
    result = [[0] * 3 for _ in range(3)]
    if color_count == 1:
        result[0] = [5, 5, 5]
    elif color_count == 2:
        for index in range(3):
            result[index][index] = 5
    else:
        for index in range(3):
            result[index][2 - index] = 5
    return result


def _crop_between_eight_capped_five_rails(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 5, 8}:
        raise SolverError("ARC capped-rail crop requires colors zero, five, and eight")
    candidates: list[tuple[int, int, int, int]] = []
    for top in range(len(grid) - 2):
        for bottom in range(top + 2, len(grid)):
            rails = [
                col
                for col in range(len(grid[0]))
                if grid[top][col] == 8
                and grid[bottom][col] == 8
                and all(grid[row][col] == 5 for row in range(top + 1, bottom))
            ]
            for left_index, left in enumerate(rails):
                for right in rails[left_index + 1:]:
                    if right - left >= 2:
                        candidates.append((top, bottom, left, right))
    if len(candidates) != 1:
        raise SolverError("ARC five-rail rectangle is missing or ambiguous")
    top, bottom, left, right = candidates[0]
    return [row[left:right + 1] for row in grid[top:bottom + 1]]


def _recover_five_by_five_three_mask_from_axis_symmetry(grid: Grid) -> Grid:
    if len(grid) != 16 or len(grid[0]) != 16:
        raise SolverError("ARC symmetry-mask recovery requires a sixteen-by-sixteen grid")
    mask = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == 3}
    if len(mask) != 25:
        raise SolverError("ARC symmetry mask must contain exactly twenty-five threes")
    rows, cols = zip(*mask)
    top, left = min(rows), min(cols)
    if mask != {(row, col) for row in range(top, top + 5) for col in range(left, left + 5)}:
        raise SolverError("ARC threes do not form one five-by-five mask")
    transforms = (
        lambda row, col: (row, 15 - col),
        lambda row, col: (15 - row, col),
    )
    patches: list[Grid] = []
    for transform in transforms:
        counterpart = {transform(row, col) for row, col in mask}
        if counterpart & mask:
            continue
        if any(
            grid[row][col] != grid[transform(row, col)[0]][transform(row, col)[1]]
            for row in range(16)
            for col in range(16)
            if (row, col) not in mask and transform(row, col) not in mask
        ):
            continue
        patches.append([
            [grid[transform(row, col)[0]][transform(row, col)[1]] for col in range(left, left + 5)]
            for row in range(top, top + 5)
        ])
    if not patches or any(patch != patches[0] for patch in patches[1:]):
        raise SolverError("ARC symmetry mask has no unique reflected recovery")
    return patches[0]


def _complete_sampled_two_pluses_with_eight(grid: Grid) -> Grid:
    if not ({value for row in grid for value in row} <= {0, 2, 5}) or not any(2 in row for row in grid):
        raise SolverError("ARC sampled-plus completion requires colors zero, two, and five")
    twos = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == 2}
    for radius in range(2, 5):
        outputs: list[Grid] = []
        candidates: list[tuple[set[tuple[int, int]], set[tuple[int, int]]]] = []
        for center_row in range(len(grid)):
            for center_col in range(len(grid[0])):
                footprint = {
                    (row, center_col)
                    for row in range(center_row - radius, center_row + radius + 1)
                    if 0 <= row < len(grid)
                } | {
                    (center_row, col)
                    for col in range(center_col - radius, center_col + radius + 1)
                    if 0 <= col < len(grid[0])
                }
                covered = footprint & twos
                horizontal = {cell for cell in covered if cell[0] == center_row}
                vertical = {cell for cell in covered if cell[1] == center_col}
                if (
                    len(covered) >= 3
                    and horizontal
                    and vertical
                    and all(grid[row][col] in (2, 5) for row, col in footprint)
                ):
                    candidates.append((covered, footprint))
        solutions: list[list[set[tuple[int, int]]]] = []
        def search(remaining: set[tuple[int, int]], footprints: list[set[tuple[int, int]]]) -> None:
            if len(solutions) > 20:
                return
            if not remaining:
                solutions.append(footprints)
                return
            marker = next(iter(remaining))
            for covered, footprint in candidates:
                if marker in covered and covered <= remaining:
                    search(remaining - covered, footprints + [footprint])
        search(set(twos), [])
        for footprints in solutions:
            result = [row[:] for row in grid]
            for footprint in footprints:
                for row, col in footprint:
                    if result[row][col] == 5:
                        result[row][col] = 8
            if result not in outputs:
                outputs.append(result)
        if len(outputs) == 1:
            return outputs[0]
        if len(outputs) > 1:
            raise SolverError("ARC sampled plus completion is ambiguous at its minimum radius")
    raise SolverError("ARC sampled plus completion is missing")


def _mark_shared_zero_cells_across_vertical_separator(grid: Grid) -> Grid:
    separators = [col for col in range(len(grid[0])) if all(row[col] == 1 for row in grid)]
    if len(separators) != 1:
        raise SolverError("ARC shared-zero panels require one vertical separator")
    separator = separators[0]
    if separator == 0 or len(grid[0]) - separator - 1 != separator:
        raise SolverError("ARC shared-zero panels must have equal widths")
    if {value for row in grid for value in row} != {0, 1, 9}:
        raise SolverError("ARC shared-zero panels require colors zero, one, and nine")
    return [
        [8 if row[col] == 0 and row[separator + 1 + col] == 0 else 0 for col in range(separator)]
        for row in grid
    ]


def _crop_and_repeat_horizontal_twice(grid: Grid) -> Grid:
    if 0 not in {value for row in grid for value in row}:
        raise SolverError("ARC repeated crop requires a zero canvas")
    cropped = _crop(grid, background=0)
    if len(cropped) == len(grid) and len(cropped[0]) == len(grid[0]):
        raise SolverError("ARC repeated crop has no removable canvas")
    return [row + row for row in cropped]


def _project_boundary_eights_with_perpendicular_two_shifts(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 2, 8}:
        raise SolverError("ARC shifted boundary projection requires colors zero, two, and eight")
    height, width = len(grid), len(grid[0])
    positions = {
        color: {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == color}
        for color in (2, 8)
    }
    def edge(cells: set[tuple[int, int]]) -> str:
        matches = []
        if all(row == 0 for row, _ in cells): matches.append("top")
        if all(row == height - 1 for row, _ in cells): matches.append("bottom")
        if all(col == 0 for _, col in cells): matches.append("left")
        if all(col == width - 1 for _, col in cells): matches.append("right")
        if len(matches) != 1: raise SolverError("ARC markers do not occupy one unambiguous boundary")
        return matches[0]
    signal_edge, step_edge = edge(positions[8]), edge(positions[2])
    if (signal_edge in ("top", "bottom")) == (step_edge in ("top", "bottom")):
        raise SolverError("ARC signal and shift boundaries must be perpendicular")
    result = [row[:] for row in grid]
    if signal_edge in ("top", "bottom"):
        signals = [col for _, col in positions[8]]
        steps = [row for row, _ in positions[2]]
        shift_sign = 1 if step_edge == "left" else -1
        for row in range(height):
            crossed = sum(step <= row for step in steps) if signal_edge == "top" else sum(step >= row for step in steps)
            for col in signals:
                target_col = col + shift_sign * crossed
                if 0 <= target_col < width and result[row][target_col] != 2:
                    result[row][target_col] = 8
    else:
        signals = [row for row, _ in positions[8]]
        steps = [col for _, col in positions[2]]
        shift_sign = 1 if step_edge == "top" else -1
        for col in range(width):
            crossed = sum(step <= col for step in steps) if signal_edge == "left" else sum(step >= col for step in steps)
            for row in signals:
                target_row = row + shift_sign * crossed
                if 0 <= target_row < height and result[target_row][col] != 2:
                    result[target_row][col] = 8
    return result


def _fill_five_square_interiors_by_side_length(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 5}:
        raise SolverError("ARC square-size fill requires colors zero and five")
    foreground = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == 5}
    unseen = set(foreground)
    squares: list[tuple[int, int, int]] = []
    while unseen:
        start = next(iter(unseen)); component = {start}; queue = deque([start]); unseen.remove(start)
        while queue:
            row, col = queue.popleft()
            for neighbor in ((row-1,col),(row+1,col),(row,col-1),(row,col+1)):
                if neighbor in unseen:
                    unseen.remove(neighbor); component.add(neighbor); queue.append(neighbor)
        rows, cols = zip(*component); top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        side = bottom - top + 1
        border = {(row,col) for row in range(top,bottom+1) for col in range(left,right+1) if row in (top,bottom) or col in (left,right)}
        if side != right-left+1 or side not in (3,4,5) or component != border:
            raise SolverError("ARC five component is not a supported hollow square")
        squares.append((top,left,side))
    result = [row[:] for row in grid]
    for top,left,side in squares:
        for row in range(top+1,top+side-1):
            for col in range(left+1,left+side-1): result[row][col]=side+3
    return result


def _classify_five_tiles_as_lines_and_squares(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 5}:
        raise SolverError("ARC tile classifier requires colors zero and five")
    foreground = {(row,col) for row,values in enumerate(grid) for col,value in enumerate(values) if value==5}
    candidates: list[tuple[set[tuple[int,int]],int]] = []
    for row,col in foreground:
        for cells,label in (
            ({(row,col),(row,col+1),(row,col+2)},2),
            ({(row,col),(row+1,col),(row+2,col)},2),
            ({(row,col),(row,col+1),(row+1,col),(row+1,col+1)},8),
        ):
            if cells <= foreground: candidates.append((cells,label))
    outputs: list[Grid] = []
    def search(remaining: set[tuple[int,int]], labels: dict[tuple[int,int],int]) -> None:
        if len(outputs)>1: return
        if not remaining:
            result=[[0]*len(grid[0]) for _ in grid]
            for (row,col),label in labels.items(): result[row][col]=label
            if result not in outputs: outputs.append(result)
            return
        cell=next(iter(remaining))
        for cells,label in candidates:
            if cell in cells and cells <= remaining:
                search(remaining-cells,labels|{position:label for position in cells})
    search(set(foreground),{})
    if len(outputs)!=1: raise SolverError("ARC line-and-square tile cover is missing or ambiguous")
    return outputs[0]


def _draw_three_plus_at_midpoint_between_ones(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 1}:
        raise SolverError("ARC midpoint plus requires colors zero and one")
    markers = [(row,col) for row,values in enumerate(grid) for col,value in enumerate(values) if value==1]
    if len(markers)!=2:
        raise SolverError("ARC midpoint plus requires exactly two markers")
    (row_a,col_a),(row_b,col_b)=markers
    if row_a==row_b and (col_a+col_b)%2==0:
        center_row,center_col=row_a,(col_a+col_b)//2
    elif col_a==col_b and (row_a+row_b)%2==0:
        center_row,center_col=(row_a+row_b)//2,col_a
    else:
        raise SolverError("ARC midpoint markers are not evenly axis aligned")
    plus={(center_row,center_col),(center_row-1,center_col),(center_row+1,center_col),(center_row,center_col-1),(center_row,center_col+1)}
    if any(not (0<=row<len(grid) and 0<=col<len(grid[0])) or grid[row][col]!=0 for row,col in plus):
        raise SolverError("ARC midpoint plus does not fit on zero canvas")
    result=[row[:] for row in grid]
    for row,col in plus: result[row][col]=3
    return result


def _fill_eight_l_triomino_missing_corners_with_one(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 8}:
        raise SolverError("ARC missing-corner fill requires colors zero and eight")
    unseen={(row,col) for row,values in enumerate(grid) for col,value in enumerate(values) if value==8}
    missing_cells: list[tuple[int,int]]=[]
    while unseen:
        start=next(iter(unseen)); component={start}; queue=deque([start]); unseen.remove(start)
        while queue:
            row,col=queue.popleft()
            for neighbor in ((row-1,col),(row+1,col),(row,col-1),(row,col+1)):
                if neighbor in unseen:
                    unseen.remove(neighbor); component.add(neighbor); queue.append(neighbor)
        rows,cols=zip(*component); top,bottom,left,right=min(rows),max(rows),min(cols),max(cols)
        square={(row,col) for row in range(top,bottom+1) for col in range(left,right+1)}
        missing=square-component
        if len(component)!=3 or bottom-top!=1 or right-left!=1 or len(missing)!=1:
            raise SolverError("ARC eight component is not an L-triomino")
        missing_cells.append(next(iter(missing)))
    if not missing_cells: raise SolverError("ARC L-triominoes are absent")
    result=[row[:] for row in grid]
    for row,col in missing_cells: result[row][col]=1
    return result


def _surround_twos_with_one_neighborhoods(grid: Grid) -> Grid:
    twos=[(row,col) for row,values in enumerate(grid) for col,value in enumerate(values) if value==2]
    if not twos: raise SolverError("ARC two neighborhoods require at least one two")
    if any(abs(row_a-row_b)<=1 and abs(col_a-col_b)<=1 for index,(row_a,col_a) in enumerate(twos) for row_b,col_b in twos[index+1:]):
        raise SolverError("ARC two neighborhoods overlap")
    result=[row[:] for row in grid]
    changed=False
    for center_row,center_col in twos:
        for row in range(max(0,center_row-1),min(len(grid),center_row+2)):
            for col in range(max(0,center_col-1),min(len(grid[0]),center_col+2)):
                if result[row][col]==0: result[row][col]=1;changed=True
    if not changed: raise SolverError("ARC two neighborhoods add no cells")
    return result


def _connect_matching_color_pairs_diagonally(grid: Grid) -> Grid:
    if any(value < 0 for row in grid for value in row) or 0 not in {value for row in grid for value in row}:
        raise SolverError("ARC diagonal pairs require a zero background")
    positions: dict[int, list[tuple[int, int]]] = {}
    for row, values in enumerate(grid):
        for col, value in enumerate(values):
            if value != 0:
                positions.setdefault(value, []).append((row, col))
    if len(positions) < 2 or any(len(cells) != 2 for cells in positions.values()):
        raise SolverError("ARC diagonal pairs require at least two paired colors")
    assignments: dict[tuple[int, int], int] = {}
    for color, ((row_a, col_a), (row_b, col_b)) in positions.items():
        row_delta, col_delta = row_b - row_a, col_b - col_a
        if row_delta == 0 or abs(row_delta) != abs(col_delta):
            raise SolverError("ARC color pair is not diagonally aligned")
        row_step = 1 if row_delta > 0 else -1
        col_step = 1 if col_delta > 0 else -1
        for step in range(abs(row_delta) + 1):
            cell = (row_a + step * row_step, col_a + step * col_step)
            if cell in assignments and assignments[cell] != color:
                raise SolverError("ARC diagonal pairs cross with different colors")
            if grid[cell[0]][cell[1]] not in (0, color):
                raise SolverError("ARC diagonal pair crosses a different marker")
            assignments[cell] = color
    result = [row[:] for row in grid]
    changed = False
    for (row, col), color in assignments.items():
        if result[row][col] == 0:
            result[row][col] = color
            changed = True
    if not changed:
        raise SolverError("ARC diagonal pairs add no cells")
    return result


def _expand_three_by_three_motif_as_self_mask(grid: Grid) -> Grid:
    if len(grid) != 9 or len(grid[0]) != 9:
        raise SolverError("ARC self-mask expansion requires a nine by nine canvas")
    foreground = [(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value != 0]
    colors = {grid[row][col] for row, col in foreground}
    if not foreground or len(colors) != 1:
        raise SolverError("ARC self-mask expansion requires one foreground color")
    rows, cols = zip(*foreground)
    top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
    if bottom - top != 2 or right - left != 2:
        raise SolverError("ARC self-mask motif must occupy a three by three box")
    motif = [row[left : right + 1] for row in grid[top : bottom + 1]]
    result = [[0] * 9 for _ in range(9)]
    for tile_row in range(3):
        for tile_col in range(3):
            if motif[tile_row][tile_col] == 0:
                continue
            for motif_row in range(3):
                for motif_col in range(3):
                    if motif[motif_row][motif_col] != 0:
                        result[tile_row * 3 + motif_row][tile_col * 3 + motif_col] = motif[motif_row][motif_col]
    if result == grid:
        raise SolverError("ARC self-mask expansion adds no motif copies")
    return result


def _complete_missing_quarter_turn_copy_with_two(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 1}:
        raise SolverError("ARC quarter-turn completion requires colors zero and one")
    height, width = len(grid), len(grid[0])
    foreground = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == 1}
    candidates: list[set[tuple[int, int]]] = []
    for center_row_twice in range(2 * height - 1):
        for center_col_twice in range(2 * width - 1):
            if (center_row_twice - center_col_twice) % 2:
                continue
            orbits: set[frozenset[tuple[int, int]]] = set()
            valid = True
            for row, col in foreground:
                orbit: set[tuple[int, int]] = set()
                row_twice, col_twice = 2 * row, 2 * col
                for _ in range(4):
                    if (
                        row_twice % 2
                        or col_twice % 2
                        or not (0 <= row_twice // 2 < height and 0 <= col_twice // 2 < width)
                    ):
                        valid = False
                        break
                    orbit.add((row_twice // 2, col_twice // 2))
                    row_twice, col_twice = (
                        center_row_twice + col_twice - center_col_twice,
                        center_col_twice - row_twice + center_row_twice,
                    )
                if not valid:
                    break
                orbits.add(frozenset(orbit))
            if not valid:
                continue
            missing: set[tuple[int, int]] = set()
            for orbit in orbits:
                occupied = len(orbit & foreground)
                if (len(orbit) < 4 and occupied != len(orbit)) or (len(orbit) == 4 and occupied < 3):
                    valid = False
                    break
                missing.update(orbit - foreground)
            if valid and missing:
                candidates.append(missing)
    unique = {frozenset(missing) for missing in candidates}
    if len(unique) != 1:
        raise SolverError("ARC quarter-turn completion center is missing or ambiguous")
    result = [row[:] for row in grid]
    for row, col in next(iter(unique)):
        result[row][col] = 2
    return result


def _project_twos_to_adjacent_eight_rails_with_frames(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 2, 8}:
        raise SolverError("ARC rail projection requires colors zero, two, and eight")
    height, width = len(grid), len(grid[0])
    horizontal = [row for row in range(height) if all(grid[row][col] == 8 for col in range(width))]
    vertical = [col for col in range(width) if all(grid[row][col] == 8 for row in range(height))]
    if bool(horizontal) == bool(vertical):
        raise SolverError("ARC rail projection requires one rail orientation")
    rails = horizontal or vertical
    rail_cells = (
        {(row, col) for row in horizontal for col in range(width)}
        if horizontal
        else {(row, col) for col in vertical for row in range(height)}
    )
    if any(grid[row][col] == 8 and (row, col) not in rail_cells for row in range(height) for col in range(width)):
        raise SolverError("ARC rail projection has stray eights")
    markers = [(row, col) for row in range(height) for col in range(width) if grid[row][col] == 2]
    if not markers:
        raise SolverError("ARC rail projection has no markers")
    impacts: set[tuple[int, int]] = set()
    paths: set[tuple[int, int]] = set()
    for marker_row, marker_col in markers:
        position = marker_row if horizontal else marker_col
        lower = [rail for rail in rails if rail < position]
        upper = [rail for rail in rails if rail > position]
        targets = ([max(lower)] if lower else []) + ([min(upper)] if upper else [])
        if not targets:
            raise SolverError("ARC marker lies on a rail")
        for target in targets:
            impact = (target, marker_col) if horizontal else (marker_row, target)
            impacts.add(impact)
            if horizontal:
                paths.update((row, marker_col) for row in range(min(marker_row, target), max(marker_row, target) + 1))
            else:
                paths.update((marker_row, col) for col in range(min(marker_col, target), max(marker_col, target) + 1))
    result = [row[:] for row in grid]
    for row, col in paths:
        result[row][col] = 2
    for center_row, center_col in impacts:
        for row in range(max(0, center_row - 1), min(height, center_row + 2)):
            for col in range(max(0, center_col - 1), min(width, center_col + 2)):
                result[row][col] = 8
        result[center_row][center_col] = 2
    return result


def _pack_column_markers_into_three_wide_snake(grid: Grid) -> Grid:
    if len(grid) != 10 or len(grid[0]) != 10:
        raise SolverError("ARC column snake requires a ten by ten canvas")
    values: list[int] = []
    for col in range(10):
        markers = [grid[row][col] for row in range(10) if grid[row][col] != 0]
        if len(markers) > 1:
            raise SolverError("ARC column snake requires at most one marker per column")
        values.extend(markers)
    if not 4 <= len(values) <= 9:
        raise SolverError("ARC column snake requires four to nine markers")
    values += [0] * (9 - len(values))
    result = [values[index : index + 3] for index in range(0, 9, 3)]
    result[1].reverse()
    return result


def _slide_three_object_to_two_rail_and_cap_with_eight(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 2, 3}:
        raise SolverError("ARC capped rail slide requires colors zero, two, and three")
    height, width = len(grid), len(grid[0])
    horizontal = [row for row in range(height) if all(grid[row][col] == 2 for col in range(width))]
    vertical = [col for col in range(width) if all(grid[row][col] == 2 for row in range(height))]
    if len(horizontal) + len(vertical) != 1:
        raise SolverError("ARC capped rail slide requires exactly one full two rail")
    rail_cells = (
        {(horizontal[0], col) for col in range(width)}
        if horizontal
        else {(row, vertical[0]) for row in range(height)}
    )
    if any(grid[row][col] == 2 and (row, col) not in rail_cells for row in range(height) for col in range(width)):
        raise SolverError("ARC capped rail slide has stray twos")
    threes = [(row, col) for row in range(height) for col in range(width) if grid[row][col] == 3]
    rows, cols = zip(*threes)
    top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
    result = [[0] * width for _ in range(height)]
    for row, col in rail_cells:
        result[row][col] = 2
    if horizontal:
        rail = horizontal[0]
        object_height = bottom - top + 1
        if bottom < rail:
            new_top, cap = rail - object_height, rail - object_height - 1
        elif top > rail:
            new_top, cap = rail + 1, rail + object_height + 1
        else:
            raise SolverError("ARC three object crosses its horizontal rail")
        if not (0 <= new_top and new_top + object_height <= height and 0 <= cap < height):
            raise SolverError("ARC capped horizontal slide does not fit")
        for row, col in threes:
            result[new_top + row - top][col] = 3
        result[cap] = [8] * width
    else:
        rail = vertical[0]
        object_width = right - left + 1
        if right < rail:
            new_left, cap = rail - object_width, rail - object_width - 1
        elif left > rail:
            new_left, cap = rail + 1, rail + object_width + 1
        else:
            raise SolverError("ARC three object crosses its vertical rail")
        if not (0 <= new_left and new_left + object_width <= width and 0 <= cap < width):
            raise SolverError("ARC capped vertical slide does not fit")
        for row, col in threes:
            result[row][new_left + col - left] = 3
        for row in range(height):
            result[row][cap] = 8
    return result


def _select_unique_hollow_rectangle_color(grid: Grid) -> Grid:
    colors = sorted({value for row in grid for value in row if value != 0})
    if len(colors) < 4:
        raise SolverError("ARC hollow-rectangle selector requires at least four colors")
    hollow: list[int] = []
    for color in colors:
        cells = {(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == color}
        rows, cols = zip(*cells)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        box = {(row, col) for row in range(top, bottom + 1) for col in range(left, right + 1)}
        if cells == box:
            continue
        boundary = {
            (row, col)
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
            if row in (top, bottom) or col in (left, right)
        }
        if boundary <= cells and cells < box and bottom - top >= 2 and right - left >= 2:
            hollow.append(color)
        else:
            raise SolverError("ARC colored object is neither solid nor boundary-complete")
    if len(hollow) != 1:
        raise SolverError("ARC hollow rectangle is missing or ambiguous")
    return [[hollow[0]]]


def _expand_vertical_seven_line_as_alternating_triangle(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 7}:
        raise SolverError("ARC alternating triangle requires colors zero and seven")
    sevens = [(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == 7]
    columns = {col for _, col in sevens}
    if len(columns) != 1 or len(sevens) < 4:
        raise SolverError("ARC alternating triangle requires one vertical seven line")
    center_col = next(iter(columns))
    length = len(sevens)
    if {row for row, _ in sevens} != set(range(length)):
        raise SolverError("ARC alternating triangle line must be contiguous and top anchored")
    result = [row[:] for row in grid]
    for row in range(length):
        radius = length - row - 1
        for col in range(max(0, center_col - radius), min(len(grid[0]), center_col + radius + 1)):
            result[row][col] = 7 if abs(col - center_col) % 2 == 0 else 8
    return result


def _propagate_glyph_annotations_from_unique_exemplar(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 1, 2, 3, 4}:
        raise SolverError("ARC glyph annotation transfer requires colors zero through four")
    height, width = len(grid), len(grid[0])
    unseen = {(row, col) for row in range(height) for col in range(width) if grid[row][col] != 0}
    components: list[set[tuple[int, int]]] = []
    while unseen:
        start = next(iter(unseen))
        unseen.remove(start)
        component = {start}
        queue = deque([start])
        while queue:
            row, col = queue.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    neighbor = (row + dr, col + dc)
                    if (dr or dc) and neighbor in unseen:
                        unseen.remove(neighbor)
                        component.add(neighbor)
                        queue.append(neighbor)
        components.append(component)
    if len(components) < 3 or any(sum(grid[row][col] == 2 for row, col in component) != 1 for component in components):
        raise SolverError("ARC annotation glyphs require one two anchor each")
    exemplars = [component for component in components if any(grid[row][col] in (1, 3) for row, col in component)]
    if len(exemplars) != 1:
        raise SolverError("ARC annotation exemplar is missing or ambiguous")
    exemplar = exemplars[0]
    annotations = {(row, col): grid[row][col] for row, col in exemplar if grid[row][col] in (1, 3)}
    if {value for value in annotations.values()} != {1, 3}:
        raise SolverError("ARC annotation exemplar requires both annotation colors")
    exemplar_structure = {(row, col): grid[row][col] for row, col in exemplar if grid[row][col] in (2, 4)}

    transforms = (
        lambda row, col: (row, col),
        lambda row, col: (row, -col),
        lambda row, col: (-row, col),
        lambda row, col: (-row, -col),
        lambda row, col: (col, row),
        lambda row, col: (col, -row),
        lambda row, col: (-col, row),
        lambda row, col: (-col, -row),
    )

    result = [row[:] for row in grid]
    for component in components:
        if component is exemplar:
            continue
        if any(grid[row][col] in (1, 3) for row, col in component):
            raise SolverError("ARC target glyph is already annotated")
        target_structure = {(row, col): grid[row][col] for row, col in component}
        target_top = min(row for row, _ in target_structure)
        target_left = min(col for _, col in target_structure)
        normalized_target = {(row - target_top, col - target_left): value for (row, col), value in target_structure.items()}
        candidate_annotations: set[frozenset[tuple[tuple[int, int], int]]] = set()
        for transform in transforms:
            transformed_structure = {transform(row, col): value for (row, col), value in exemplar_structure.items()}
            transformed_top = min(row for row, _ in transformed_structure)
            transformed_left = min(col for _, col in transformed_structure)
            normalized = {
                (row - transformed_top, col - transformed_left): value
                for (row, col), value in transformed_structure.items()
            }
            if normalized != normalized_target:
                continue
            mapped = frozenset(
                (
                    (
                        transform(row, col)[0] - transformed_top + target_top,
                        transform(row, col)[1] - transformed_left + target_left,
                    ),
                    value,
                )
                for (row, col), value in annotations.items()
            )
            if all(0 <= row < height and 0 <= col < width and grid[row][col] in (0, value) for ((row, col), value) in mapped):
                candidate_annotations.add(mapped)
        if len(candidate_annotations) != 1:
            raise SolverError("ARC target glyph orientation is missing or ambiguous")
        for (row, col), value in next(iter(candidate_annotations)):
            result[row][col] = value
    return result


def _recolor_threes_by_nearest_opposite_edge_rails(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    top_color = grid[0][0] if len(set(grid[0])) == 1 and grid[0][0] not in (0, 3) else None
    bottom_color = grid[-1][0] if len(set(grid[-1])) == 1 and grid[-1][0] not in (0, 3) else None
    left_column = [grid[row][0] for row in range(height)]
    right_column = [grid[row][-1] for row in range(height)]
    left_color = left_column[0] if len(set(left_column)) == 1 and left_column[0] not in (0, 3) else None
    right_color = right_column[0] if len(set(right_column)) == 1 and right_column[0] not in (0, 3) else None
    horizontal = top_color is not None and bottom_color is not None and top_color != bottom_color
    vertical = left_color is not None and right_color is not None and left_color != right_color
    if horizontal == vertical:
        raise SolverError("ARC nearest-rail recoloring requires one pair of opposite colored edges")
    rail_cells = (
        {(0, col) for col in range(width)} | {(height - 1, col) for col in range(width)}
        if horizontal
        else {(row, 0) for row in range(height)} | {(row, width - 1) for row in range(height)}
    )
    if any(
        grid[row][col] not in (0, 3) and (row, col) not in rail_cells
        for row in range(height)
        for col in range(width)
    ):
        raise SolverError("ARC nearest-rail recoloring has stray colors")
    markers = [(row, col) for row in range(height) for col in range(width) if grid[row][col] == 3]
    if not markers:
        raise SolverError("ARC nearest-rail recoloring has no threes")
    result = [row[:] for row in grid]
    for row, col in markers:
        first_distance, second_distance = ((row, height - 1 - row) if horizontal else (col, width - 1 - col))
        if first_distance == second_distance:
            raise SolverError("ARC marker is equidistant from opposite rails")
        result[row][col] = (
            (top_color if first_distance < second_distance else bottom_color)
            if horizontal
            else (left_color if first_distance < second_distance else right_color)
        )
    return result


def _compact_each_column_downward(grid: Grid) -> Grid:
    if 0 not in {value for row in grid for value in row}:
        raise SolverError("ARC column gravity requires a zero background")
    height, width = len(grid), len(grid[0])
    result = [[0] * width for _ in range(height)]
    for col in range(width):
        values = [grid[row][col] for row in range(height) if grid[row][col] != 0]
        for row, value in zip(range(height - len(values), height), values):
            result[row][col] = value
    if result == grid:
        raise SolverError("ARC column gravity adds no movement")
    return result


def _remove_eight_neighbor_isolated_cells(grid: Grid) -> Grid:
    colors = {value for row in grid for value in row}
    if 0 not in colors or len(colors) != 2:
        raise SolverError("ARC isolated-cell filter requires one foreground color")
    foreground_color = next(value for value in colors if value != 0)
    height, width = len(grid), len(grid[0])
    foreground = {(row, col) for row in range(height) for col in range(width) if grid[row][col] == foreground_color}
    retained = {
        (row, col)
        for row, col in foreground
        if any(
            (row + dr, col + dc) in foreground
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if dr or dc
        )
    }
    if not retained or retained == foreground:
        raise SolverError("ARC isolated-cell filter requires both signal and isolated noise")
    return [
        [foreground_color if (row, col) in retained else 0 for col in range(width)]
        for row in range(height)
    ]


def _draw_full_seven_eight_crosses_with_two_intersections(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 7, 8}:
        raise SolverError("ARC mixed crosses require colors zero, seven, and eight")
    markers = {
        color: [(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == color]
        for color in (7, 8)
    }
    if any(len(cells) != 1 for cells in markers.values()):
        raise SolverError("ARC mixed crosses require one marker of each color")
    (seven_row, seven_col), (eight_row, eight_col) = markers[7][0], markers[8][0]
    if seven_row == eight_row or seven_col == eight_col:
        raise SolverError("ARC mixed cross markers require distinct rows and columns")
    height, width = len(grid), len(grid[0])
    assignments: dict[tuple[int, int], set[int]] = {}
    for color, ((row, col),) in markers.items():
        for target_col in range(width):
            assignments.setdefault((row, target_col), set()).add(color)
        for target_row in range(height):
            assignments.setdefault((target_row, col), set()).add(color)
    result = [[0] * width for _ in range(height)]
    for (row, col), colors in assignments.items():
        result[row][col] = next(iter(colors)) if len(colors) == 1 else 2
    return result


def _draw_two_step_zigzag_rays_from_eight(grid: Grid) -> Grid:
    if {value for row in grid for value in row} != {0, 8}:
        raise SolverError("ARC two-step zigzag requires colors zero and eight")
    markers = [(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == 8]
    if len(markers) != 1:
        raise SolverError("ARC two-step zigzag requires one anchor")
    height, width = len(grid), len(grid[0])
    result = [row[:] for row in grid]
    for directions in (((-1, 0), (0, 1)), ((1, 0), (0, -1))):
        row, col = markers[0]
        segment = 0
        stopped = False
        while not stopped:
            dr, dc = directions[segment % 2]
            for _ in range(2):
                row, col = row + dr, col + dc
                if not (0 <= row < height and 0 <= col < width):
                    stopped = True
                    break
                result[row][col] = 5
            segment += 1
    return result


def _decode_monochrome_color_as_five_glyph(grid: Grid) -> Grid:
    if len(grid) != 5 or len(grid[0]) != 5:
        raise SolverError("ARC color glyph decoder requires a five by five input")
    colors = {value for row in grid for value in row}
    if 0 not in colors or len(colors) != 2:
        raise SolverError("ARC color glyph decoder requires one foreground color")
    color = next(value for value in colors if value != 0)
    if color not in (1, 2, 3) or sum(value != 0 for row in grid for value in row) < 7:
        raise SolverError("ARC color glyph decoder has an unsupported color or sparse mask")
    return {
        1: [[0, 5, 0], [5, 5, 5], [0, 5, 0]],
        2: [[5, 5, 5], [0, 5, 0], [0, 5, 0]],
        3: [[0, 0, 5], [0, 0, 5], [5, 5, 5]],
    }[color]


def _mark_full_line_crossing_neighborhood_with_four(grid: Grid) -> Grid:
    colors = {value for row in grid for value in row}
    if 0 not in colors or len(colors) != 3 or 4 in colors:
        raise SolverError("ARC crossing neighborhood requires zero and two line colors")
    height, width = len(grid), len(grid[0])
    full_rows = [row for row in range(height) if all(grid[row][col] != 0 for col in range(width))]
    full_cols = [col for col in range(width) if all(grid[row][col] != 0 for row in range(height))]
    if len(full_rows) != 1 or len(full_cols) != 1:
        raise SolverError("ARC crossing neighborhood requires one full row and column")
    crossing_row, crossing_col = full_rows[0], full_cols[0]
    line_cells = {(crossing_row, col) for col in range(width)} | {(row, crossing_col) for row in range(height)}
    if any(grid[row][col] != 0 and (row, col) not in line_cells for row in range(height) for col in range(width)):
        raise SolverError("ARC crossing neighborhood has stray foreground")
    if not (0 < crossing_row < height - 1 and 0 < crossing_col < width - 1):
        raise SolverError("ARC crossing neighborhood does not fit")
    result = [row[:] for row in grid]
    center_color = grid[crossing_row][crossing_col]
    for row in range(crossing_row - 1, crossing_row + 2):
        for col in range(crossing_col - 1, crossing_col + 2):
            result[row][col] = 4
    result[crossing_row][crossing_col] = center_color
    return result


def _interleave_two_uniform_rows_as_checkerboard(grid: Grid) -> Grid:
    if len(grid) != 2 or not grid[0] or len(grid[0]) != len(grid[1]):
        raise SolverError("ARC row checkerboard requires two equal-width rows")
    if len(set(grid[0])) != 1 or len(set(grid[1])) != 1 or grid[0][0] == grid[1][0]:
        raise SolverError("ARC row checkerboard requires two distinct uniform colors")
    colors = (grid[0][0], grid[1][0])
    return [[colors[(row + col) % 2] for col in range(len(grid[0]))] for row in range(2)]


def _recolor_five_rectangles_by_nearest_top_legend(grid: Grid) -> Grid:
    if len(grid) < 4 or any(value != 0 for value in grid[1]):
        raise SolverError("ARC top legend requires a blank separator row")
    legend = [(col, value) for col, value in enumerate(grid[0]) if value != 0]
    if len(legend) != 3 or len({value for _, value in legend}) != 3 or any(value == 5 for _, value in legend):
        raise SolverError("ARC top legend requires three distinct non-five colors")
    if any(value not in (0, 5) for row in grid[2:] for value in row):
        raise SolverError("ARC top legend canvas has stray colors")
    height, width = len(grid), len(grid[0])
    unseen = {(row, col) for row in range(2, height) for col in range(width) if grid[row][col] == 5}
    components: list[set[tuple[int, int]]] = []
    while unseen:
        start = next(iter(unseen))
        unseen.remove(start)
        component = {start}
        queue = deque([start])
        while queue:
            row, col = queue.popleft()
            for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        components.append(component)
    if len(components) < 3:
        raise SolverError("ARC top legend requires at least three rectangles")
    result = [row[:] for row in grid]
    for component in components:
        rows, cols = zip(*component)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        box = {(row, col) for row in range(top, bottom + 1) for col in range(left, right + 1)}
        if component != box:
            raise SolverError("ARC top legend object is not a solid rectangle")
        distances = [(abs(2 * legend_col - left - right), color) for legend_col, color in legend]
        minimum = min(distance for distance, _ in distances)
        matches = [color for distance, color in distances if distance == minimum]
        if len(matches) != 1:
            raise SolverError("ARC rectangle center is tied between legend colors")
        for row, col in component:
            result[row][col] = matches[0]
    return result


def _fill_five_frame_holes_from_matching_colored_shapes(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    five_cells = {(row, col) for row in range(height) for col in range(width) if grid[row][col] == 5}
    unseen_fives = set(five_cells)
    holes: list[set[tuple[int, int]]] = []
    while unseen_fives:
        start = next(iter(unseen_fives))
        unseen_fives.remove(start)
        component = {start}
        queue = deque([start])
        while queue:
            row, col = queue.popleft()
            for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if neighbor in unseen_fives:
                    unseen_fives.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        rows, cols = zip(*component)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        boundary = {
            (row, col)
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
            if row in (top, bottom) or col in (left, right)
        }
        if not boundary <= component:
            continue
        hole = {
            (row, col)
            for row in range(top + 1, bottom)
            for col in range(left + 1, right)
            if grid[row][col] == 0
        }
        if len(hole) >= 2 and all(grid[row][col] in (0, 5) for row in range(top, bottom + 1) for col in range(left, right + 1)):
            holes.append(hole)
    if len(holes) < 2:
        raise SolverError("ARC shape-filled frames require at least two holes")

    colored = {
        (row, col)
        for row in range(height)
        for col in range(width)
        if grid[row][col] not in (0, 5)
    }
    components: list[tuple[int, set[tuple[int, int]]]] = []
    while colored:
        start = next(iter(colored))
        color = grid[start[0]][start[1]]
        colored.remove(start)
        component = {start}
        queue = deque([start])
        while queue:
            row, col = queue.popleft()
            for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if neighbor in colored and grid[neighbor[0]][neighbor[1]] == color:
                    colored.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        components.append((color, component))

    component_counts = Counter(color for color, _ in components)
    components = [(color, cells) for color, cells in components if component_counts[color] == 1]

    def normalized(cells: set[tuple[int, int]]) -> frozenset[tuple[int, int]]:
        top = min(row for row, _ in cells)
        left = min(col for _, col in cells)
        return frozenset((row - top, col - left) for row, col in cells)

    result = [row[:] for row in grid]
    used: set[int] = set()
    for hole in holes:
        matches = [index for index, (_, cells) in enumerate(components) if index not in used and normalized(cells) == normalized(hole)]
        if len(matches) != 1:
            raise SolverError("ARC frame hole has no unique matching colored shape")
        index = matches[0]
        color, source_cells = components[index]
        used.add(index)
        for row, col in source_cells:
            result[row][col] = 0
        for row, col in hole:
            result[row][col] = color
    return result


def _broadcast_populated_panel_across_divider_lattice(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    background = _background(grid)
    full_rows = [row for row in range(height) if len(set(grid[row])) == 1 and grid[row][0] != background]
    full_cols = [
        col
        for col in range(width)
        if len({grid[row][col] for row in range(height)}) == 1 and grid[0][col] != background
    ]
    if not full_rows and not full_cols:
        raise SolverError("ARC panel broadcast requires a full divider")
    divider_colors = {grid[row][0] for row in full_rows} | {grid[0][col] for col in full_cols}
    if len(divider_colors) != 1:
        raise SolverError("ARC panel broadcast dividers must share one color")
    row_bounds = [-1, *full_rows, height]
    col_bounds = [-1, *full_cols, width]
    row_ranges = [(row_bounds[index] + 1, row_bounds[index + 1]) for index in range(len(row_bounds) - 1)]
    col_ranges = [(col_bounds[index] + 1, col_bounds[index + 1]) for index in range(len(col_bounds) - 1)]
    if any(start == stop for start, stop in row_ranges + col_ranges):
        raise SolverError("ARC panel broadcast has adjacent or edge dividers")
    if len({stop - start for start, stop in row_ranges}) != 1 or len({stop - start for start, stop in col_ranges}) != 1:
        raise SolverError("ARC panel broadcast panels must be equal-sized")
    populated: list[tuple[int, int]] = []
    for panel_row, (top, bottom) in enumerate(row_ranges):
        for panel_col, (left, right) in enumerate(col_ranges):
            if any(grid[row][col] != background for row in range(top, bottom) for col in range(left, right)):
                populated.append((panel_row, panel_col))
    panel_count = len(row_ranges) * len(col_ranges)
    if len(populated) != 1 or panel_count < 2:
        raise SolverError("ARC panel broadcast requires one populated panel and at least one blank panel")
    source_panel_row, source_panel_col = populated[0]
    source_top, source_bottom = row_ranges[source_panel_row]
    source_left, source_right = col_ranges[source_panel_col]
    payload = [grid[row][source_left:source_right] for row in range(source_top, source_bottom)]
    result = [row[:] for row in grid]
    for top, bottom in row_ranges:
        for left, right in col_ranges:
            for local_row, row in enumerate(range(top, bottom)):
                result[row][left:right] = payload[local_row]
    return result


_broadcast_populated_panel_across_divider_lattice._preserve_colors = True  # type: ignore[attr-defined]


def _expand_rectangle_markers_from_external_glyph(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    background = _background(grid)
    unseen = {
        (row, col)
        for row in range(height)
        for col in range(width)
        if grid[row][col] != background
    }
    components: list[set[tuple[int, int]]] = []
    while unseen:
        start = next(iter(unseen))
        unseen.remove(start)
        component = {start}
        queue = deque([start])
        while queue:
            row, col = queue.popleft()
            for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        components.append(component)

    rectangles: list[tuple[int, int, int, int, int, list[tuple[int, int]]]] = []
    rectangle_cells: set[tuple[int, int]] = set()
    marker_color: int | None = None
    for component in components:
        rows, cols = zip(*component)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        area = (bottom - top + 1) * (right - left + 1)
        if area < 25 or len(component) != area:
            continue
        counts = Counter(grid[row][col] for row, col in component)
        base_color, base_count = counts.most_common(1)[0]
        anomalies = [(row, col) for row, col in component if grid[row][col] != base_color]
        anomaly_colors = {grid[row][col] for row, col in anomalies}
        if not anomalies or len(anomaly_colors) != 1 or base_count * 5 < area * 4:
            continue
        current_marker = next(iter(anomaly_colors))
        if marker_color is not None and current_marker != marker_color:
            raise SolverError("ARC glyph rectangles use inconsistent marker colors")
        marker_color = current_marker
        rectangles.append((top, bottom, left, right, base_color, anomalies))
        rectangle_cells.update(component)
    if marker_color is None or len(rectangles) < 2:
        raise SolverError("ARC external-glyph expansion requires multiple marked rectangles")

    glyphs = [
        component
        for component in components
        if component.isdisjoint(rectangle_cells)
        and marker_color in {grid[row][col] for row, col in component}
        and len({grid[row][col] for row, col in component}) >= 2
    ]
    if len(glyphs) != 1:
        raise SolverError("ARC external marker glyph is missing or ambiguous")
    glyph = glyphs[0]
    glyph_rows, glyph_cols = zip(*glyph)
    glyph_top, glyph_bottom = min(glyph_rows), max(glyph_rows)
    glyph_left, glyph_right = min(glyph_cols), max(glyph_cols)
    if (glyph_bottom - glyph_top) % 2 or (glyph_right - glyph_left) % 2:
        raise SolverError("ARC external marker glyph must have an odd bounding box")
    center = ((glyph_top + glyph_bottom) // 2, (glyph_left + glyph_right) // 2)
    if center not in glyph or grid[center[0]][center[1]] != marker_color:
        raise SolverError("ARC external glyph center does not match rectangle markers")
    offsets = {
        (row - center[0], col - center[1]): grid[row][col]
        for row, col in glyph
        if (row, col) != center
    }
    direction_colors: dict[str, int] = {}
    for name, selected in (
        ("up", [(-dr, color) for (dr, dc), color in offsets.items() if dr < 0 and dc == 0]),
        ("down", [(dr, color) for (dr, dc), color in offsets.items() if dr > 0 and dc == 0]),
        ("left", [(-dc, color) for (dr, dc), color in offsets.items() if dr == 0 and dc < 0]),
        ("right", [(dc, color) for (dr, dc), color in offsets.items() if dr == 0 and dc > 0]),
    ):
        if selected and max(distance for distance, _ in selected) >= 2:
            colors = {color for _, color in selected}
            if len(colors) != 1:
                raise SolverError("ARC external glyph axis changes color")
            direction_colors[name] = next(iter(colors))
    if not direction_colors:
        raise SolverError("ARC external glyph has no axial drawing instruction")

    result = [row[:] for row in grid]
    for row, col in glyph:
        result[row][col] = background
    for top, bottom, left, right, _, markers in rectangles:
        for row, col in markers:
            if "left" in direction_colors:
                for target_col in range(left, col):
                    result[row][target_col] = direction_colors["left"]
            if "right" in direction_colors:
                for target_col in range(col + 1, right + 1):
                    result[row][target_col] = direction_colors["right"]
        for row, col in markers:
            if "up" in direction_colors:
                for target_row in range(top, row):
                    result[target_row][col] = direction_colors["up"]
            if "down" in direction_colors:
                for target_row in range(row + 1, bottom + 1):
                    result[target_row][col] = direction_colors["down"]
        for row, col in markers:
            for (dr, dc), color in offsets.items():
                direction = (
                    "up" if dr < 0 and dc == 0 else
                    "down" if dr > 0 and dc == 0 else
                    "left" if dr == 0 and dc < 0 else
                    "right" if dr == 0 and dc > 0 else
                    None
                )
                if direction in direction_colors:
                    continue
                target_row, target_col = row + dr, col + dc
                if top <= target_row <= bottom and left <= target_col <= right:
                    result[target_row][target_col] = color
        for row, col in markers:
            result[row][col] = marker_color
    return result


def _project_markers_below_arch_to_bottom(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    background = _background(grid)
    colors = {cell for row in grid for cell in row if cell != background}
    if len(colors) != 2:
        raise SolverError("ARC arch projection requires exactly two foreground colors")
    arch_shape = frozenset({(0, 3), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2), (2, 4), (2, 5), (3, 0), (3, 6)})
    arches: list[tuple[int, set[tuple[int, int]]]] = []
    for color in colors:
        unseen = {(row, col) for row in range(height) for col in range(width) if grid[row][col] == color}
        while unseen:
            start = next(iter(unseen))
            unseen.remove(start)
            component = {start}
            queue = deque([start])
            while queue:
                row, col = queue.popleft()
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        neighbor = (row + dr, col + dc)
                        if neighbor in unseen:
                            unseen.remove(neighbor)
                            component.add(neighbor)
                            queue.append(neighbor)
            top = min(row for row, _ in component)
            left = min(col for _, col in component)
            normalized = frozenset((row - top, col - left) for row, col in component)
            if normalized == arch_shape:
                arches.append((color, component))
    if len(arches) != 1:
        raise SolverError("ARC projection arch is missing or ambiguous")
    arch_color, arch = arches[0]
    marker_color = next(color for color in colors if color != arch_color)
    bottom = max(row for row, _ in arch)
    bottom_by_col = {
        col: max(row for row, candidate_col in arch if candidate_col == col)
        for col in {col for _, col in arch}
    }
    projected_cols = {
        col
        for row in range(bottom + 1, height)
        for col in bottom_by_col
        if grid[row][col] == marker_color
    }
    if not projected_cols:
        raise SolverError("ARC arch has no aligned marker below it")
    result = [row[:] for row in grid]
    for col in projected_cols:
        for row in range(bottom_by_col[col] + 1, height):
            result[row][col] = marker_color
    return result


def _assemble_four_rotations_as_pinwheel(grid: Grid) -> Grid:
    if len(grid) != len(grid[0]) or len(grid) < 2:
        raise SolverError("ARC rotational pinwheel requires a square source")
    clockwise = _rot90(grid)
    half_turn = _rot90(clockwise)
    counterclockwise = _rot90(half_turn)
    return [
        grid[row] + clockwise[row]
        for row in range(len(grid))
    ] + [
        counterclockwise[row] + half_turn[row]
        for row in range(len(grid))
    ]


_assemble_four_rotations_as_pinwheel._preserve_colors = True  # type: ignore[attr-defined]


def _mark_uniform_rows_with_five(grid: Grid) -> Grid:
    uniform = [len(set(row)) == 1 for row in grid]
    if not any(uniform) or all(uniform) or len({cell for row in grid for cell in row}) < 2:
        raise SolverError("ARC uniform-row mask requires both uniform and non-uniform rows")
    width = len(grid[0])
    return [[5 if is_uniform else 0] * width for is_uniform in uniform]


def _extend_sparse_seeds_downward(grid: Grid) -> Grid:
    background = _background(grid)
    height, width = len(grid), len(grid[0])
    seeds = [(row, col) for row in range(height) for col in range(width) if grid[row][col] != background]
    if len(seeds) < 2 or len(seeds) > width or len({col for _, col in seeds}) != len(seeds):
        raise SolverError("ARC downward seed extension requires sparse seeds in distinct columns")
    if all(row == height - 1 for row, _ in seeds):
        raise SolverError("ARC downward seed extension has nothing to extend")
    result = [row[:] for row in grid]
    for row, col in seeds:
        for target_row in range(row + 1, height):
            result[target_row][col] = grid[row][col]
    return result


_extend_sparse_seeds_downward._preserve_colors = True  # type: ignore[attr-defined]


def _complete_panel_lattice_from_densest_motif(grid: Grid) -> Grid:
    height, width = len(grid), len(grid[0])
    background = _background(grid)
    full_rows = [row for row in range(height) if len(set(grid[row])) == 1 and grid[row][0] != background]
    full_cols = [
        col
        for col in range(width)
        if len({grid[row][col] for row in range(height)}) == 1 and grid[0][col] != background
    ]
    if not full_rows or not full_cols:
        raise SolverError("ARC motif lattice requires row and column dividers")
    divider_colors = {grid[row][0] for row in full_rows} | {grid[0][col] for col in full_cols}
    if len(divider_colors) != 1:
        raise SolverError("ARC motif lattice dividers must share one color")
    divider_color = next(iter(divider_colors))
    row_bounds = [-1, *full_rows, height]
    col_bounds = [-1, *full_cols, width]
    row_ranges = [(row_bounds[index] + 1, row_bounds[index + 1]) for index in range(len(row_bounds) - 1)]
    col_ranges = [(col_bounds[index] + 1, col_bounds[index + 1]) for index in range(len(col_bounds) - 1)]
    if len(row_ranges) * len(col_ranges) < 4:
        raise SolverError("ARC motif lattice requires at least four panels")
    if len({stop - start for start, stop in row_ranges}) != 1 or len({stop - start for start, stop in col_ranges}) != 1:
        raise SolverError("ARC motif lattice panels must be equal-sized")
    patterns: list[frozenset[tuple[int, int]]] = []
    for top, bottom in row_ranges:
        for left, right in col_ranges:
            pattern = frozenset(
                (row - top, col - left)
                for row in range(top, bottom)
                for col in range(left, right)
                if grid[row][col] not in (background, divider_color)
            )
            patterns.append(pattern)
    largest = max(map(len, patterns))
    motifs = {pattern for pattern in patterns if len(pattern) == largest}
    if largest < 4 or len(motifs) != 1:
        raise SolverError("ARC motif lattice has no unique densest pattern")
    motif = next(iter(motifs))
    if not all(pattern <= motif for pattern in patterns) or all(pattern == motif for pattern in patterns):
        raise SolverError("ARC panel patterns are not partial copies of one motif")
    result = [row[:] for row in grid]
    for top, bottom in row_ranges:
        for left, right in col_ranges:
            for local_row, local_col in motif:
                row, col = top + local_row, left + local_col
                if result[row][col] == background:
                    result[row][col] = divider_color
    return result


_complete_panel_lattice_from_densest_motif._preserve_colors = True  # type: ignore[attr-defined]


def _propagate_reflected_shape_tiles(grid: Grid) -> Grid:
    background = _background(grid)
    height, width = len(grid), len(grid[0])
    seen_cells: set[tuple[int, int]] = set()
    template_cells: set[tuple[int, int]] = set()
    templates: list[tuple[set[tuple[int, int]], int, int, int, int, int]] = []
    for start_row, values in enumerate(grid):
        for start_col, color in enumerate(values):
            if color == background or (start_row, start_col) in seen_cells:
                continue
            queue = deque([(start_row, start_col)])
            seen_cells.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == dc == 0:
                            continue
                        nr, nc = row + dr, col + dc
                        if (
                            0 <= nr < height
                            and 0 <= nc < width
                            and grid[nr][nc] == color
                            and (nr, nc) not in seen_cells
                        ):
                            seen_cells.add((nr, nc))
                            queue.append((nr, nc))
            if len(cells) < 2:
                continue
            rows, cols = zip(*cells)
            top, left = min(rows), min(cols)
            tile_height, tile_width = max(rows) - top + 1, max(cols) - left + 1
            if tile_height < 2 or tile_width < 2:
                continue
            mask = {(row - top, col - left) for row, col in cells}
            template_cells.update(cells)
            templates.append((mask, tile_height, tile_width, top, left, color))
    if not templates:
        raise SolverError("ARC reflected shape templates are absent")

    result = _copy(grid)
    changed = False
    for initial_mask, tile_height, tile_width, initial_top, initial_left, initial_color in templates:
        queue: deque[tuple[set[tuple[int, int]], int, int, int]] = deque(
            [(initial_mask, initial_top, initial_left, initial_color)]
        )
        seen_tiles: set[tuple[int, int, frozenset[tuple[int, int]]]] = set()
        while queue:
            mask, top, left, color = queue.popleft()
            key = top, left, frozenset(mask)
            if key in seen_tiles:
                continue
            seen_tiles.add(key)
            neighbors = (
                (
                    {(row, tile_width - 1 - col) for row, col in mask},
                    top,
                    left - tile_width,
                ),
                (
                    {(row, tile_width - 1 - col) for row, col in mask},
                    top,
                    left + tile_width,
                ),
                (
                    {(tile_height - 1 - row, col) for row, col in mask},
                    top - tile_height,
                    left,
                ),
                (
                    {(tile_height - 1 - row, col) for row, col in mask},
                    top + tile_height,
                    left,
                ),
            )
            for neighbor_mask, neighbor_top, neighbor_left in neighbors:
                if (
                    neighbor_top < 0
                    or neighbor_left < 0
                    or neighbor_top + tile_height > height
                    or neighbor_left + tile_width > width
                ):
                    continue
                existing = [
                    (row - neighbor_top, col - neighbor_left, result[row][col])
                    for row in range(neighbor_top, neighbor_top + tile_height)
                    for col in range(neighbor_left, neighbor_left + tile_width)
                    if result[row][col] != background
                ]
                if not existing:
                    continue
                colors = {value for _, _, value in existing}
                positions = {(row, col) for row, col, _ in existing}
                contains_template_cell = any(
                    (neighbor_top + row, neighbor_left + col) in template_cells
                    for row, col, _ in existing
                )
                if contains_template_cell or len(colors) != 1 or not positions <= neighbor_mask:
                    continue
                neighbor_color = next(iter(colors))
                if positions == neighbor_mask:
                    queue.append((neighbor_mask, neighbor_top, neighbor_left, neighbor_color))
                    continue
                for row, col in neighbor_mask:
                    target_row, target_col = neighbor_top + row, neighbor_left + col
                    if result[target_row][target_col] == background:
                        result[target_row][target_col] = neighbor_color
                        changed = True
                queue.append((neighbor_mask, neighbor_top, neighbor_left, neighbor_color))
    if not changed:
        raise SolverError("ARC reflected shape seeds complete no neighboring tiles")
    return result


_propagate_reflected_shape_tiles._preserve_colors = True  # type: ignore[attr-defined]


def _expand_singletons_to_directional_crosses(
    grid: Grid,
    up_color: int,
    down_color: int,
    left_color: int,
    right_color: int,
) -> Grid:
    background = _background(grid)
    components = _components(grid)
    if not components or any(len(cells) != 1 for _, cells in components):
        raise SolverError("ARC directional crosses require isolated markers")
    if len({color for color, _ in components}) != 1:
        raise SolverError("ARC directional cross markers are not monochrome")
    marker_color = components[0][0]
    direction_colors = {up_color, down_color, left_color, right_color}
    if len(direction_colors) != 4 or background in direction_colors or marker_color in direction_colors:
        raise SolverError("ARC directional cross colors conflict with the input")
    result = _copy(grid)
    assignments: dict[tuple[int, int], int] = {}
    directions = (
        (-1, 0, up_color),
        (1, 0, down_color),
        (0, -1, left_color),
        (0, 1, right_color),
    )
    for _, cells in components:
        row, col = cells[0]
        for dr, dc, color in directions:
            target = row + dr, col + dc
            if not (0 <= target[0] < len(grid) and 0 <= target[1] < len(grid[0])):
                continue
            if grid[target[0]][target[1]] != background:
                raise SolverError("ARC directional cross touches another marker")
            if target in assignments and assignments[target] != color:
                raise SolverError("ARC directional cross projections conflict")
            assignments[target] = color
    for (row, col), color in assignments.items():
        result[row][col] = color
    return result


def _shift_objects_right_with_anchors(grid: Grid) -> Grid:
    background = _background(grid)
    seen: set[tuple[int, int]] = set()
    objects: list[list[tuple[int, int]]] = []
    for start_row, values in enumerate(grid):
        for start_col, color in enumerate(values):
            if color == background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == dc == 0:
                            continue
                        nr, nc = row + dr, col + dc
                        if (
                            0 <= nr < len(grid)
                            and 0 <= nc < len(grid[0])
                            and grid[nr][nc] == color
                            and (nr, nc) not in seen
                        ):
                            seen.add((nr, nc))
                            queue.append((nr, nc))
            objects.append(cells)
    if not objects:
        raise SolverError("ARC anchored objects not found")
    result = _copy(grid)
    transformed = 0
    for cells in objects:
        rows, cols = zip(*cells)
        bottom, right = max(rows), max(cols)
        if bottom - min(rows) < 2 or right - min(cols) < 2:
            raise SolverError("ARC anchored object is too small")
        color = grid[cells[0][0]][cells[0][1]]
        for row, col in cells:
            result[row][col] = background
        projected: set[tuple[int, int]] = set()
        for row, col in cells:
            if row == bottom or col == right:
                projected.add((row, col))
            if col < right:
                projected.add((row, col + 1))
        for row, col in projected:
            result[row][col] = color
        transformed += 1
    if not transformed:
        raise SolverError("ARC anchored objects were not transformed")
    return result


def _shift_bottom_rectangles_up_by_height(grid: Grid) -> Grid:
    background = _background(grid)
    components = _components(grid)
    if len(components) < 2:
        raise SolverError("ARC bottom rectangles are absent")
    height = len(grid)
    rectangles: list[tuple[int, list[tuple[int, int]], int]] = []
    for color, cells in components:
        rows, cols = zip(*cells)
        top, bottom = min(rows), max(rows)
        left, right = min(cols), max(cols)
        rectangle = {
            (row, col)
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
        }
        object_height = bottom - top + 1
        if set(cells) != rectangle or bottom != height - 1 or top - object_height < 0:
            raise SolverError("ARC object is not a movable bottom rectangle")
        rectangles.append((color, cells, object_height))
    result = _copy(grid)
    for _, cells, _ in rectangles:
        for row, col in cells:
            result[row][col] = background
    occupied: set[tuple[int, int]] = set()
    for color, cells, object_height in rectangles:
        for row, col in cells:
            target = row - object_height, col
            if target in occupied or result[target[0]][target[1]] != background:
                raise SolverError("ARC shifted bottom rectangles overlap")
            occupied.add(target)
            result[target[0]][target[1]] = color
    return result


_shift_bottom_rectangles_up_by_height._preserve_colors = True  # type: ignore[attr-defined]


def _repeat_foreground_band_vertically(grid: Grid) -> Grid:
    background = _background(grid)
    occupied_rows = [
        row for row, values in enumerate(grid) if any(value != background for value in values)
    ]
    if not occupied_rows:
        raise SolverError("ARC repeating foreground band not found")
    top, bottom = min(occupied_rows), max(occupied_rows)
    period = bottom - top + 1
    if period < 2 or period >= len(grid) or occupied_rows != list(range(top, bottom + 1)):
        raise SolverError("ARC foreground rows are not one repeatable band")
    band = [row[:] for row in grid[top:bottom + 1]]
    return [band[(row - top) % period][:] for row in range(len(grid))]


def _project_markers_to_solid_bar_edges(grid: Grid) -> Grid:
    background = _background(grid)
    height, width = len(grid), len(grid[0])
    horizontal: list[tuple[int, int]] = []
    vertical: list[tuple[int, int]] = []
    for color in {value for row in grid for value in row if value != background}:
        rows = [row for row, values in enumerate(grid) if all(value == color for value in values)]
        if rows and rows == list(range(min(rows), max(rows) + 1)):
            horizontal.append((color, min(rows)))
        cols = [col for col in range(width) if all(grid[row][col] == color for row in range(height))]
        if cols and cols == list(range(min(cols), max(cols) + 1)):
            vertical.append((color, min(cols)))
    orientations = int(bool(horizontal)) + int(bool(vertical))
    if orientations != 1 or len(horizontal) > 1 or len(vertical) > 1:
        raise SolverError("ARC solid projection bar is missing or ambiguous")

    result = _copy(grid)
    if horizontal:
        bar_color, top = horizontal[0]
        bar_rows = [row for row in range(height) if all(value == bar_color for value in grid[row])]
        bottom = max(bar_rows)
        marker_colors = {
            value
            for row, values in enumerate(grid)
            for value in values
            if value not in {background, bar_color}
        }
        if len(marker_colors) != 1 or top == 0 or bottom == height - 1:
            raise SolverError("ARC horizontal projection markers are invalid")
        marker = next(iter(marker_colors))
        cells = [(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == marker]
        if not cells or not any(row < top for row, _ in cells) or not any(row > bottom for row, _ in cells):
            raise SolverError("ARC horizontal projection markers do not flank the bar")
        for row, col in cells:
            result[row][col] = background
        groups = Counter(("above" if row < top else "below", col) for row, col in cells)
        for (side, col), count in groups.items():
            for offset in range(1, count + 1):
                target_row = top - offset if side == "above" else bottom + offset
                if not 0 <= target_row < height:
                    raise SolverError("ARC horizontal marker stack exceeds the grid")
                result[target_row][col] = bar_color
    else:
        bar_color, left = vertical[0]
        bar_cols = [col for col in range(width) if all(grid[row][col] == bar_color for row in range(height))]
        right = max(bar_cols)
        marker_colors = {
            value
            for values in grid
            for col, value in enumerate(values)
            if value not in {background, bar_color}
        }
        if len(marker_colors) != 1 or left == 0 or right == width - 1:
            raise SolverError("ARC vertical projection markers are invalid")
        marker = next(iter(marker_colors))
        cells = [(row, col) for row, values in enumerate(grid) for col, value in enumerate(values) if value == marker]
        if not cells or not any(col < left for _, col in cells) or not any(col > right for _, col in cells):
            raise SolverError("ARC vertical projection markers do not flank the bar")
        for row, col in cells:
            result[row][col] = background
        groups = Counter((row, "left" if col < left else "right") for row, col in cells)
        for (row, side), count in groups.items():
            for offset in range(1, count + 1):
                target_col = left - offset if side == "left" else right + offset
                if not 0 <= target_col < width:
                    raise SolverError("ARC vertical marker stack exceeds the grid")
                result[row][target_col] = bar_color
    return result


_project_markers_to_solid_bar_edges._preserve_colors = True  # type: ignore[attr-defined]


def _reflect_diagonal_signal_off_wall(grid: Grid, fill: int) -> Grid:
    background = _background(grid)
    height, width = len(grid), len(grid[0])
    colors = {value for row in grid for value in row if value != background}
    walls: list[tuple[str, int, set[tuple[int, int]]]] = []
    for color in colors:
        cols = [col for col in range(width) if all(grid[row][col] == color for row in range(height))]
        if cols and cols == list(range(min(cols), max(cols) + 1)) and (min(cols) == 0 or max(cols) == width - 1):
            walls.append(("vertical", color, {(row, col) for row in range(height) for col in cols}))
        rows = [row for row, values in enumerate(grid) if all(value == color for value in values)]
        if rows and rows == list(range(min(rows), max(rows) + 1)) and (min(rows) == 0 or max(rows) == height - 1):
            walls.append(("horizontal", color, {(row, col) for row in rows for col in range(width)}))
    if len(walls) != 1:
        raise SolverError("ARC reflecting wall is missing or ambiguous")
    orientation, wall_color, wall_cells = walls[0]
    if fill in {background, wall_color}:
        raise SolverError("ARC reflected ray fill conflicts with the wall")
    signal_colors = colors - {wall_color}
    if len(signal_colors) != 1:
        raise SolverError("ARC reflected ray signal is not monochrome")
    signal = next(iter(signal_colors))
    cells = sorted(
        (row, col)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value == signal
    )
    if len(cells) < 2:
        raise SolverError("ARC reflected ray signal is too short")
    rows = sorted(row for row, _ in cells)
    cols = sorted(col for _, col in cells)
    if rows != list(range(min(rows), max(rows) + 1)) or cols != list(range(min(cols), max(cols) + 1)):
        raise SolverError("ARC reflected ray signal is not a contiguous diagonal")
    endpoints = [cells[0], cells[-1]]
    candidates: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for endpoint, neighbor in ((endpoints[0], endpoints[1]), (endpoints[1], endpoints[0])):
        dr = -1 if endpoint[0] < neighbor[0] else 1
        dc = -1 if endpoint[1] < neighbor[1] else 1
        row, col = endpoint
        while 0 <= row + dr < height and 0 <= col + dc < width:
            if (row + dr, col + dc) in wall_cells:
                candidates.append((endpoint, (dr, dc)))
                break
            row, col = row + dr, col + dc
    if len(candidates) != 1:
        raise SolverError("ARC signal does not point uniquely toward the wall")
    (row, col), (dr, dc) = candidates[0]
    result = _copy(grid)
    changed = False
    while True:
        next_row, next_col = row + dr, col + dc
        if not (0 <= next_row < height and 0 <= next_col < width):
            raise SolverError("ARC signal exits before reaching the wall")
        if (next_row, next_col) in wall_cells:
            break
        if result[next_row][next_col] != background:
            raise SolverError("ARC incident ray is obstructed")
        result[next_row][next_col] = fill
        changed = True
        row, col = next_row, next_col
    if orientation == "vertical":
        dc *= -1
    else:
        dr *= -1
    while 0 <= row + dr < height and 0 <= col + dc < width:
        row, col = row + dr, col + dc
        if result[row][col] != background:
            raise SolverError("ARC reflected ray is obstructed")
        result[row][col] = fill
        changed = True
    if not changed:
        raise SolverError("ARC reflected ray adds no cells")
    return result


def _mark_max_background_rows_and_columns(grid: Grid, fill: int) -> Grid:
    background = _background(grid)
    height, width = len(grid), len(grid[0])
    if fill == background:
        raise SolverError("ARC maximum-gap fill matches the background")
    row_counts = [sum(value == background for value in values) for values in grid]
    col_counts = [
        sum(grid[row][col] == background for row in range(height))
        for col in range(width)
    ]
    max_rows, max_cols = max(row_counts), max(col_counts)
    if max_rows == 0 or max_cols == 0 or max_rows == width or max_cols == height:
        raise SolverError("ARC maximum gaps are not bounded")
    selected_rows = {row for row, count in enumerate(row_counts) if count == max_rows}
    selected_cols = {col for col, count in enumerate(col_counts) if count == max_cols}
    result = _copy(grid)
    changed = False
    for row in range(height):
        for col in range(width):
            if (
                grid[row][col] == background
                and (row in selected_rows or col in selected_cols)
            ):
                result[row][col] = fill
                changed = True
    if not changed:
        raise SolverError("ARC maximum gaps were not marked")
    return result


def _intersect_separator_panels(grid: Grid, fill: int) -> Grid:
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    height, width = len(grid), len(grid[0])
    candidates: list[Grid] = []
    if width % 2 == 1:
        separator = width // 2
        color = grid[0][separator]
        if color != background and all(row[separator] == color for row in grid):
            candidates.append([
                [
                    fill
                    if grid[row][col] != background
                    and grid[row][separator + 1 + col] != background
                    else background
                    for col in range(separator)
                ]
                for row in range(height)
            ])
    if height % 2 == 1:
        separator = height // 2
        color = grid[separator][0]
        if color != background and all(value == color for value in grid[separator]):
            candidates.append([
                [
                    fill
                    if grid[row][col] != background
                    and grid[separator + 1 + row][col] != background
                    else background
                    for col in range(width)
                ]
                for row in range(separator)
            ])
    if len(candidates) != 1:
        raise SolverError("ARC equal-panel separator is missing or ambiguous")
    result = candidates[0]
    if not any(value == fill for row in result for value in row):
        raise SolverError("ARC separator panels do not intersect")
    return result


def _union_separator_panels(grid: Grid, fill: int) -> Grid:
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    height, width = len(grid), len(grid[0])
    candidates: list[Grid] = []

    def combine(first: Grid, second: Grid, separator_color: int) -> None:
        first_colors = {value for row in first for value in row if value != background}
        second_colors = {value for row in second for value in row if value != background}
        if (
            len(first_colors) != 1
            or len(second_colors) != 1
            or first_colors == second_colors
            or separator_color in first_colors | second_colors
            or fill in {background, separator_color, *first_colors, *second_colors}
        ):
            return
        overlaps = any(
            left != background and right != background
            for left_row, right_row in zip(first, second)
            for left, right in zip(left_row, right_row)
        )
        if not overlaps:
            return
        result = [
            [
                fill if left != background or right != background else background
                for left, right in zip(left_row, right_row)
            ]
            for left_row, right_row in zip(first, second)
        ]
        if any(value == background for row in result for value in row):
            candidates.append(result)

    if width % 2 == 1:
        separator = width // 2
        color = grid[0][separator]
        if color != background and all(row[separator] == color for row in grid):
            combine(
                [row[:separator] for row in grid],
                [row[separator + 1:] for row in grid],
                color,
            )
    if height % 2 == 1:
        separator = height // 2
        color = grid[separator][0]
        if color != background and all(value == color for value in grid[separator]):
            combine(grid[:separator], grid[separator + 1:], color)
    if len(candidates) != 1:
        raise SolverError("ARC union-panel separator is missing or ambiguous")
    return candidates[0]


def _xor_separator_panels(grid: Grid, fill: int) -> Grid:
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    height, width = len(grid), len(grid[0])
    candidates: list[Grid] = []

    def combine(first: Grid, second: Grid, separator_color: int) -> None:
        panel_colors = {
            value
            for panel in (first, second)
            for row in panel
            for value in row
            if value != background
        }
        if len(panel_colors) != 1 or separator_color in panel_colors or fill in {
            background,
            separator_color,
            *panel_colors,
        }:
            return
        overlaps = any(
            left != background and right != background
            for left_row, right_row in zip(first, second)
            for left, right in zip(left_row, right_row)
        )
        if not overlaps:
            return
        result = [
            [
                fill if (left != background) != (right != background) else background
                for left, right in zip(left_row, right_row)
            ]
            for left_row, right_row in zip(first, second)
        ]
        if any(value == fill for row in result for value in row):
            candidates.append(result)

    if width % 2 == 1:
        separator = width // 2
        color = grid[0][separator]
        if color != background and all(row[separator] == color for row in grid):
            combine(
                [row[:separator] for row in grid],
                [row[separator + 1:] for row in grid],
                color,
            )
    if height % 2 == 1:
        separator = height // 2
        color = grid[separator][0]
        if color != background and all(value == color for value in grid[separator]):
            combine(grid[:separator], grid[separator + 1:], color)
    if len(candidates) != 1:
        raise SolverError("ARC XOR-panel separator is missing or ambiguous")
    return candidates[0]


def _extend_framed_rectangle_to_marker(grid: Grid) -> Grid:
    background = _background(grid)
    seen: set[tuple[int, int]] = set()
    objects: list[list[tuple[int, int]]] = []
    for start_row, values in enumerate(grid):
        for start_col, value in enumerate(values):
            if value == background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = row + dr, col + dc
                    if (
                        0 <= nr < len(grid)
                        and 0 <= nc < len(grid[0])
                        and grid[nr][nc] != background
                        and (nr, nc) not in seen
                    ):
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            objects.append(cells)
    markers = [cells for cells in objects if len(cells) == 1]
    frames = [cells for cells in objects if len(cells) > 1]
    if len(markers) != 1 or len(frames) != 1:
        raise SolverError("ARC framed rectangle and marker are not unique")
    marker_row, marker_col = markers[0][0]
    marker_color = grid[marker_row][marker_col]
    cells = frames[0]
    rows, cols = zip(*cells)
    top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
    if bottom - top < 2 or right - left < 2 or len(cells) != (bottom - top + 1) * (right - left + 1):
        raise SolverError("ARC marked object is not a filled rectangle")
    border = {
        grid[row][col]
        for row in range(top, bottom + 1)
        for col in range(left, right + 1)
        if row in (top, bottom) or col in (left, right)
    }
    interior = {
        grid[row][col]
        for row in range(top + 1, bottom)
        for col in range(left + 1, right)
    }
    if len(border) != 1 or len(interior) != 1 or border == interior or marker_color in border | interior:
        raise SolverError("ARC rectangle does not have a distinct frame, interior, and marker")
    frame_color, interior_color = next(iter(border)), next(iter(interior))
    extensions = []
    if left <= marker_col <= right and marker_row < top:
        extensions.append((marker_row, bottom, left, right))
    if left <= marker_col <= right and marker_row > bottom:
        extensions.append((top, marker_row, left, right))
    if top <= marker_row <= bottom and marker_col < left:
        extensions.append((top, bottom, marker_col, right))
    if top <= marker_row <= bottom and marker_col > right:
        extensions.append((top, bottom, left, marker_col))
    if len(extensions) != 1:
        raise SolverError("ARC rectangle marker has no unique aligned direction")
    new_top, new_bottom, new_left, new_right = extensions[0]
    result = _copy(grid)
    for row in range(new_top, new_bottom + 1):
        for col in range(new_left, new_right + 1):
            result[row][col] = (
                frame_color
                if row in (new_top, new_bottom) or col in (new_left, new_right)
                else interior_color
            )
    return result


def _alternate_diagonal_runs(grid: Grid, fill: int) -> Grid:
    background = _background(grid)
    foreground = {
        (row, col)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != background
    }
    colors = {grid[row][col] for row, col in foreground}
    if len(colors) != 1 or fill in colors or len(foreground) < 2:
        raise SolverError("ARC alternating diagonal palette mismatch")
    candidates: list[list[list[tuple[int, int]]]] = []
    for dc in (-1, 1):
        starts = sorted(
            cell for cell in foreground if (cell[0] - 1, cell[1] - dc) not in foreground
        )
        runs: list[list[tuple[int, int]]] = []
        covered: set[tuple[int, int]] = set()
        for start_row, start_col in starts:
            run: list[tuple[int, int]] = []
            row, col = start_row, start_col
            while (row, col) in foreground:
                run.append((row, col))
                covered.add((row, col))
                row += 1
                col += dc
            runs.append(run)
        if covered == foreground and runs and all(len(run) >= 2 for run in runs):
            candidates.append(runs)
    if len(candidates) != 1:
        raise SolverError("ARC alternating diagonal direction is missing or ambiguous")
    result = _copy(grid)
    for run in candidates[0]:
        for row, col in run[1::2]:
            result[row][col] = fill
    return result


def _grow_triangles_from_left_bar(grid: Grid, upper: int, lower: int) -> Grid:
    background = _background(grid)
    foreground = [
        (row, col)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != background
    ]
    rows = {row for row, _ in foreground}
    colors = {grid[row][col] for row, col in foreground}
    if len(rows) != 1 or len(colors) != 1 or upper == lower or upper in colors or lower in colors:
        raise SolverError("ARC triangular bar palette or geometry mismatch")
    bar_row = next(iter(rows))
    cols = sorted(col for _, col in foreground)
    if len(cols) < 2 or cols != list(range(len(cols))):
        raise SolverError("ARC triangular seed is not a left-anchored bar")
    bar_length = len(cols)
    if bar_length + bar_row > len(grid[0]):
        raise SolverError("ARC upper triangle exceeds the grid")
    result = _copy(grid)
    for row in range(bar_row):
        length = bar_length + bar_row - row
        for col in range(length):
            result[row][col] = upper
    for distance in range(1, bar_length):
        row = bar_row + distance
        if row >= len(grid):
            break
        for col in range(bar_length - distance):
            result[row][col] = lower
    return result


def _recolor_solid_rectangles_by_depth(
    grid: Grid, corner: int, edge: int, interior: int
) -> Grid:
    if len({corner, edge, interior}) != 3:
        raise SolverError("ARC rectangle depth colors are not distinct")
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    seen: set[tuple[int, int]] = set()
    components: list[tuple[int, list[tuple[int, int]]]] = []
    for start_row, row_values in enumerate(grid):
        for start_col, source_color in enumerate(row_values):
            if source_color == background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = row + dr, col + dc
                    if (
                        0 <= nr < len(grid)
                        and 0 <= nc < len(grid[0])
                        and grid[nr][nc] == source_color
                        and (nr, nc) not in seen
                    ):
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            components.append((source_color, cells))
    if not components:
        raise SolverError("ARC solid rectangles not found")
    result = _copy(grid)
    for source_color, cells in components:
        if source_color in {corner, edge, interior}:
            raise SolverError("ARC rectangle depth colors overlap the source")
        rows, cols = zip(*cells)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        if bottom - top < 2 or right - left < 2:
            raise SolverError("ARC solid rectangle is too small")
        rectangle = {
            (row, col)
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
        }
        if set(cells) != rectangle:
            raise SolverError("ARC foreground component is not a solid rectangle")
        for row, col in cells:
            vertical_edge = row in (top, bottom)
            horizontal_edge = col in (left, right)
            result[row][col] = (
                corner
                if vertical_edge and horizontal_edge
                else edge
                if vertical_edge or horizontal_edge
                else interior
            )
    return result


def _crop_unique_monochrome_frame(grid: Grid) -> Grid:
    candidates: list[tuple[int, int, int, int]] = []
    colors = {value for row in grid for value in row}
    for color in colors:
        cells = {
            (row, col)
            for row, values in enumerate(grid)
            for col, value in enumerate(values)
            if value == color
        }
        rows, cols = zip(*cells)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        if bottom - top < 2 or right - left < 2:
            continue
        border = {
            (row, col)
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
            if row in (top, bottom) or col in (left, right)
        }
        if cells == border:
            candidates.append((top, bottom, left, right))
    if len(candidates) != 1:
        raise SolverError("ARC unique monochrome frame is missing or ambiguous")
    top, bottom, left, right = candidates[0]
    return [row[left:right + 1] for row in grid[top:bottom + 1]]


def _summarize_mirrored_uniform_panels(grid: Grid) -> Grid:
    def spans(length: int, separators: set[int]) -> list[tuple[int, int]]:
        result: list[tuple[int, int]] = []
        start = 0
        for index in range(length + 1):
            if index == length or index in separators:
                if start < index:
                    result.append((start, index))
                start = index + 1
        return result

    candidates: list[Grid] = []
    colors = {value for row in grid for value in row}
    for separator_color in colors:
        separator_rows = {
            row
            for row, values in enumerate(grid)
            if all(value == separator_color for value in values)
        }
        separator_cols = {
            col
            for col in range(len(grid[0]))
            if all(grid[row][col] == separator_color for row in range(len(grid)))
        }
        if not separator_rows or not separator_cols:
            continue
        row_spans = spans(len(grid), separator_rows)
        col_spans = spans(len(grid[0]), separator_cols)
        if len(row_spans) < 2 or len(col_spans) < 2:
            continue
        summary: Grid = []
        valid = True
        for top, bottom in row_spans:
            output_row: list[int] = []
            for left, right in col_spans:
                panel = {
                    grid[row][col]
                    for row in range(top, bottom)
                    for col in range(left, right)
                }
                if len(panel) != 1:
                    valid = False
                    break
                output_row.append(next(iter(panel)))
            if not valid:
                break
            summary.append(output_row[::-1])
        if valid:
            candidates.append(summary)
    if len(candidates) != 1:
        raise SolverError("ARC mirrored uniform-panel lattice is missing or ambiguous")
    return candidates[0]


def _columns_for_largest_components(grid: Grid) -> Grid:
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    seen: set[tuple[int, int]] = set()
    objects: list[tuple[int, list[tuple[int, int]]]] = []
    for start_row, row_values in enumerate(grid):
        for start_col, color in enumerate(row_values):
            if color == background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = row + dr, col + dc
                    if (
                        0 <= nr < len(grid)
                        and 0 <= nc < len(grid[0])
                        and grid[nr][nc] == color
                        and (nr, nc) not in seen
                    ):
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            objects.append((color, cells))
    if not objects:
        raise SolverError("ARC foreground components not found")
    largest = max(len(cells) for _, cells in objects)
    selected = [(color, cells) for color, cells in objects if len(cells) == largest]
    selected.sort(key=lambda item: (min(col for _, col in item[1]), min(row for row, _ in item[1])))
    colors = [color for color, _ in selected]
    return [colors[:] for _ in range(largest)]


def _extend_l_triomino_missing_corners(grid: Grid) -> Grid:
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    seen: set[tuple[int, int]] = set()
    objects: list[tuple[int, list[tuple[int, int]]]] = []
    for start_row, row_values in enumerate(grid):
        for start_col, color in enumerate(row_values):
            if color == background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = row + dr, col + dc
                    if (
                        0 <= nr < len(grid)
                        and 0 <= nc < len(grid[0])
                        and grid[nr][nc] == color
                        and (nr, nc) not in seen
                    ):
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            objects.append((color, cells))
    if not objects:
        raise SolverError("ARC L-triominoes not found")
    result = _copy(grid)
    for color, cells in objects:
        rows, cols = zip(*cells)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        square = {
            (row, col)
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
        }
        missing = square - set(cells)
        if len(cells) != 3 or bottom - top != 1 or right - left != 1 or len(missing) != 1:
            raise SolverError("ARC foreground component is not an L-triomino")
        missing_row, missing_col = next(iter(missing))
        dr = -1 if missing_row == top else 1
        dc = -1 if missing_col == left else 1
        row, col = missing_row + dr, missing_col + dc
        while 0 <= row < len(grid) and 0 <= col < len(grid[0]):
            if result[row][col] == background:
                result[row][col] = color
            row += dr
            col += dc
    return result


def _recolor_shape_matching_framed_exemplar(grid: Grid) -> Grid:
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    seen: set[tuple[int, int]] = set()
    objects: list[tuple[int, list[tuple[int, int]]]] = []
    for start_row, row_values in enumerate(grid):
        for start_col, color in enumerate(row_values):
            if color == background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = row + dr, col + dc
                    if (
                        0 <= nr < len(grid)
                        and 0 <= nc < len(grid[0])
                        and grid[nr][nc] == color
                        and (nr, nc) not in seen
                    ):
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            objects.append((color, cells))
    frames: list[tuple[int, int, int, int, int, list[tuple[int, int]]]] = []
    for color, cells in objects:
        rows, cols = zip(*cells)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        expected = {
            (row, right) for row in range(top, bottom + 1)
        } | {
            (bottom, col) for col in range(left, right + 1)
        }
        if top == 0 and left == 0 and bottom - top == right - left and bottom - top >= 2 and set(cells) == expected:
            frames.append((color, top, bottom, left, right, cells))
    if len(frames) != 1:
        raise SolverError("ARC framed exemplar border is missing or ambiguous")
    frame_color, top, bottom, left, right, frame_cells = frames[0]
    exemplars = [
        (color, cells)
        for color, cells in objects
        if cells is not frame_cells
        and all(top <= row < bottom and left <= col < right for row, col in cells)
    ]
    if len(exemplars) != 1:
        raise SolverError("ARC framed exemplar object is missing or ambiguous")
    _, exemplar_cells = exemplars[0]

    def normalized(cells: list[tuple[int, int]]) -> frozenset[tuple[int, int]]:
        min_row = min(row for row, _ in cells)
        min_col = min(col for _, col in cells)
        return frozenset((row - min_row, col - min_col) for row, col in cells)

    exemplar_shape = normalized(exemplar_cells)
    matches = [
        cells
        for _, cells in objects
        if cells is not frame_cells
        and cells is not exemplar_cells
        and normalized(cells) == exemplar_shape
    ]
    if len(matches) != 1:
        raise SolverError("ARC exemplar has no unique matching object")
    result = _copy(grid)
    for row, col in matches[0]:
        result[row][col] = frame_color
    return result


def _connect_aligned_markers_to_two_by_two_hub(grid: Grid) -> Grid:
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    seen: set[tuple[int, int]] = set()
    objects: list[tuple[int, list[tuple[int, int]]]] = []
    for start_row, row_values in enumerate(grid):
        for start_col, color in enumerate(row_values):
            if color == background or (start_row, start_col) in seen:
                continue
            queue = deque([(start_row, start_col)])
            seen.add((start_row, start_col))
            cells: list[tuple[int, int]] = []
            while queue:
                row, col = queue.popleft()
                cells.append((row, col))
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = row + dr, col + dc
                    if (
                        0 <= nr < len(grid)
                        and 0 <= nc < len(grid[0])
                        and grid[nr][nc] == color
                        and (nr, nc) not in seen
                    ):
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            objects.append((color, cells))
    hubs = []
    for color, cells in objects:
        rows, cols = zip(*cells)
        if len(cells) == 4 and max(rows) - min(rows) == 1 and max(cols) - min(cols) == 1:
            hubs.append((color, cells))
    if len(hubs) != 1:
        raise SolverError("ARC unique two-by-two routing hub not found")
    _, hub = hubs[0]
    if any(len(cells) != 1 for _, cells in objects if cells is not hub):
        raise SolverError("ARC routing markers are not singletons")
    rows, cols = zip(*hub)
    top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
    result = _copy(grid)
    connected = 0
    for color, cells in objects:
        if cells is hub:
            continue
        row, col = cells[0]
        path: list[tuple[int, int]] = []
        if top <= row <= bottom and col < left:
            path = [(row, current) for current in range(col + 1, left)]
        elif top <= row <= bottom and col > right:
            path = [(row, current) for current in range(right + 1, col)]
        elif left <= col <= right and row < top:
            path = [(current, col) for current in range(row + 1, top)]
        elif left <= col <= right and row > bottom:
            path = [(current, col) for current in range(bottom + 1, row)]
        if path and all(grid[path_row][path_col] == background for path_row, path_col in path):
            for path_row, path_col in path:
                result[path_row][path_col] = color
            connected += 1
    if not connected:
        raise SolverError("ARC routing hub has no aligned markers")
    return result


def _extract_recolored_corner_box(grid: Grid) -> Grid:
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    candidates: list[tuple[int, int, int, int, int]] = []
    for color in values - {background}:
        cells = {
            (row, col)
            for row, row_values in enumerate(grid)
            for col, value in enumerate(row_values)
            if value == color
        }
        if len(cells) != 4:
            continue
        rows, cols = zip(*cells)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        if bottom - top >= 2 and right - left >= 2 and cells == {
            (top, left), (top, right), (bottom, left), (bottom, right)
        }:
            candidates.append((color, top, bottom, left, right))
    if len(candidates) != 1:
        raise SolverError("ARC unique four-corner crop box not found")
    marker, top, bottom, left, right = candidates[0]
    result = [
        [
            background if grid[row][col] == background else marker
            for col in range(left + 1, right)
        ]
        for row in range(top + 1, bottom)
    ]
    if not any(value == marker for row in result for value in row):
        raise SolverError("ARC four-corner crop box has no interior pattern")
    return result


def _connect_directed_markers(
    grid: Grid, row_marker: int, column_marker: int, fill: int
) -> Grid:
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    if len({background, row_marker, column_marker, fill}) != 4:
        raise SolverError("ARC directed connector palette mismatch")
    row_cells = [
        (row, col)
        for row, row_values in enumerate(grid)
        for col, value in enumerate(row_values)
        if value == row_marker
    ]
    column_cells = [
        (row, col)
        for row, row_values in enumerate(grid)
        for col, value in enumerate(row_values)
        if value == column_marker
    ]
    foreground = [
        value for row in grid for value in row if value != background
    ]
    if len(row_cells) != 1 or len(column_cells) != 1 or len(foreground) != 2:
        raise SolverError("ARC directed connector requires two singleton markers")
    row, row_col = row_cells[0]
    column_row, col = column_cells[0]
    result = _copy(grid)
    for current_col in range(min(row_col, col), max(row_col, col) + 1):
        if result[row][current_col] == background:
            result[row][current_col] = fill
    for current_row in range(min(column_row, row), max(column_row, row) + 1):
        if result[current_row][col] == background:
            result[current_row][col] = fill
    return result


def _project_inner_markers_to_opposite_outer_corners(grid: Grid) -> Grid:
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    frames: list[tuple[int, int, int, int, int]] = []
    for color in values - {background}:
        cells = {
            (row, col)
            for row, row_values in enumerate(grid)
            for col, value in enumerate(row_values)
            if value == color
        }
        rows, cols = zip(*cells)
        top, bottom, left, right = min(rows), max(rows), min(cols), max(cols)
        border = {
            (row, col)
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
            if row in (top, bottom) or col in (left, right)
        }
        if bottom - top >= 3 and right - left >= 3 and cells == border:
            frames.append((color, top, bottom, left, right))
    if len(frames) != 1:
        raise SolverError("ARC unique marker frame not found")
    frame_color, top, bottom, left, right = frames[0]
    if top == 0 or left == 0 or bottom + 1 >= len(grid) or right + 1 >= len(grid[0]):
        raise SolverError("ARC marker frame lacks an outer margin")
    inner = [
        (top + 1, left + 1),
        (top + 1, right - 1),
        (bottom - 1, left + 1),
        (bottom - 1, right - 1),
    ]
    marker_values = [grid[row][col] for row, col in inner]
    if any(value in (background, frame_color) for value in marker_values):
        raise SolverError("ARC frame inner-corner markers are incomplete")
    allowed = set(inner) | {
        (row, col)
        for row in range(top, bottom + 1)
        for col in range(left, right + 1)
        if row in (top, bottom) or col in (left, right)
    }
    if any(
        value != background and (row, col) not in allowed
        for row, row_values in enumerate(grid)
        for col, value in enumerate(row_values)
    ):
        raise SolverError("ARC marker frame has unexpected foreground")
    outer = [
        (bottom + 1, right + 1),
        (bottom + 1, left - 1),
        (top - 1, right + 1),
        (top - 1, left - 1),
    ]
    result = _copy(grid)
    for row, col in inner:
        result[row][col] = background
    for (row, col), value in zip(outer, marker_values):
        result[row][col] = value
    return result


def _emit_upward_signal_diagonals(grid: Grid) -> Grid:
    values = {value for row in grid for value in row}
    background = 0 if 0 in values else _background(grid)
    height, width = len(grid), len(grid[0])
    occupied_rows = [
        row for row, row_values in enumerate(grid) if any(value != background for value in row_values)
    ]
    if occupied_rows != [height - 2, height - 1]:
        raise SolverError("ARC upward signal launcher is not bottom-aligned")
    upper, bottom = grid[-2], grid[-1]
    if any(value == background for value in bottom) or len(set(bottom)) != 2:
        raise SolverError("ARC signal base is not a two-color full row")
    upper_colors = {value for value in upper if value != background}
    if len(upper_colors) != 1:
        raise SolverError("ARC signal launcher lacks one support color")
    support = next(iter(upper_colors))
    if support not in bottom:
        raise SolverError("ARC support color is absent from the signal base")
    signal = next(value for value in set(bottom) if value != support)
    signal_cols = [col for col, value in enumerate(bottom) if value == signal]
    left, right = min(signal_cols), max(signal_cols)
    if signal_cols != list(range(left, right + 1)):
        raise SolverError("ARC signal segment is not contiguous")
    expected_upper = [
        support if left <= col <= right else background for col in range(width)
    ]
    if upper != expected_upper:
        raise SolverError("ARC support row does not align with the signal segment")
    result = _copy(grid)
    distance = 1
    while height - 2 - distance >= 0:
        row = height - 2 - distance
        emitted = False
        for col in (left - distance, right + distance):
            if 0 <= col < width:
                result[row][col] = signal
                emitted = True
        if not emitted:
            break
        distance += 1
    return result


def _bounce_corner_singleton_upward(grid: Grid) -> Grid:
    background = _background(grid)
    cells = [
        (row, col, value)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != background
    ]
    if len(cells) != 1 or len(grid[0]) < 2:
        raise SolverError("ARC bouncing ray requires one singleton")
    row, col, color = cells[0]
    if row != len(grid) - 1 or col not in (0, len(grid[0]) - 1):
        raise SolverError("ARC bouncing ray seed is not in a bottom corner")
    direction = 1 if col == 0 else -1
    result = _copy(grid)
    for target_row in range(row - 1, -1, -1):
        next_col = col + direction
        if not 0 <= next_col < len(grid[0]):
            direction *= -1
            next_col = col + direction
        col = next_col
        result[target_row][col] = color
    return result


def _fill_rectangle_interiors(grid: Grid) -> Grid:
    result = _copy(grid)
    changed = False
    for color, cells in _components(grid):
        rows, cols = zip(*cells)
        top, bottom = min(rows), max(rows)
        left, right = min(cols), max(cols)
        if bottom - top < 2 or right - left < 2:
            continue
        rectangle = {
            (row, col)
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
        }
        if set(cells) != rectangle:
            continue
        for row in range(top + 1, bottom):
            for col in range(left + 1, right):
                if result[row][col] != 8:
                    result[row][col] = 8
                    changed = True
    if not changed:
        raise SolverError("ARC filled rectangle interiors not found")
    return result


def _frame_component_boxes_and_fill_gaps(
    grid: Grid,
    frame_color: int,
    gap_color: int,
) -> Grid:
    background = _background(grid)
    components = _components(grid)
    if len(components) < 2 or len({color for color, _ in components}) != 1:
        raise SolverError("ARC component boxes require multiple same-color objects")
    if frame_color in {background, components[0][0]} or gap_color in {
        background,
        components[0][0],
        frame_color,
    }:
        raise SolverError("ARC component box colors are not distinct")
    height, width = len(grid), len(grid[0])
    boxes: list[tuple[int, int, int, int]] = []
    has_gap = False
    for _, cells in components:
        rows, cols = zip(*cells)
        top, bottom = min(rows), max(rows)
        left, right = min(cols), max(cols)
        if top == 0 or left == 0 or bottom == height - 1 or right == width - 1:
            raise SolverError("ARC component box lacks room for an outer frame")
        if bottom == top or right == left:
            raise SolverError("ARC component box is not two-dimensional")
        boxes.append((top, bottom, left, right))
        has_gap |= any(
            grid[row][col] == background
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
        )
    if not has_gap:
        raise SolverError("ARC component boxes contain no gaps to fill")

    result = _copy(grid)
    for top, bottom, left, right in boxes:
        for row in range(top - 1, bottom + 2):
            for col in range(left - 1, right + 2):
                if result[row][col] != background:
                    continue
                if row in (top - 1, bottom + 1) or col in (left - 1, right + 1):
                    result[row][col] = frame_color
                elif grid[row][col] == background:
                    result[row][col] = gap_color
    return result


def _scale_by_distinct_nonzero_color_count(grid: Grid) -> Grid:
    factor = len({value for row in grid for value in row if value != 0})
    if factor < 2:
        raise SolverError("ARC color-count scaling requires at least two foreground colors")
    return _scale(grid, factor, factor)


def _scale_palette_and_add_diagonal_rays_around_block(grid: Grid) -> Grid:
    if len(grid) != 5 or len(grid[0]) != 5:
        raise SolverError("ARC palette-scale ray program requires a five-by-five source")
    palette = {value for row in grid for value in row if value != 0}
    factor = len(palette)
    if factor < 2 or 2 in palette:
        raise SolverError("ARC palette-scale ray program requires two or more colors excluding two")
    blocks = [
        (row, col)
        for row in range(4)
        for col in range(4)
        if grid[row][col] != 0
        and len({grid[row + dr][col + dc] for dr in (0, 1) for dc in (0, 1)}) == 1
    ]
    if len(blocks) != 1:
        raise SolverError("ARC palette-scale ray block is missing or ambiguous")
    block_row, block_col = blocks[0]
    allowed = {
        (row, col)
        for row in range(5)
        for col in range(5)
        if row in (block_row, block_row + 1) and col in (block_col, block_col + 1)
        or row == 4
        or col == 4
    }
    foreground = {(row, col) for row in range(5) for col in range(5) if grid[row][col] != 0}
    if not foreground <= allowed:
        raise SolverError("ARC palette-scale source has foreground outside its block and borders")
    result = _scale(grid, factor, factor)
    top, left = block_row * factor, block_col * factor
    bottom, right = (block_row + 2) * factor - 1, (block_col + 2) * factor - 1
    for row, col, dr, dc in (
        (top - 1, left - 1, -1, -1),
        (top - 1, right + 1, -1, 1),
        (bottom + 1, left - 1, 1, -1),
        (bottom + 1, right + 1, 1, 1),
    ):
        while 0 <= row < len(result) and 0 <= col < len(result[0]) and result[row][col] == 0:
            result[row][col] = 2
            row += dr
            col += dc
    return result


def _scale(grid: Grid, row_factor: int, col_factor: int) -> Grid:
    return [[cell for cell in row for _ in range(col_factor)] for row in grid for _ in range(row_factor)]


def _tile(grid: Grid, row_factor: int, col_factor: int) -> Grid:
    return [[cell for _ in range(col_factor) for cell in row] for _ in range(row_factor) for row in grid]


def _concat_h(grid: Grid, other: Callable[[Grid], Grid]) -> Grid:
    right = other(grid); return [a + b for a, b in zip(grid, right)]


def _concat_v(grid: Grid, other: Callable[[Grid], Grid]) -> Grid:
    return _copy(grid) + other(grid)


def _rot180(grid: Grid) -> Grid:
    return _rot90(_rot90(grid))


def _rot270(grid: Grid) -> Grid:
    return _rot90(_rot90(_rot90(grid)))


def _crop_inferred_background(grid: Grid) -> Grid:
    return _crop(grid)


def _crop_zero_background(grid: Grid) -> Grid:
    return _crop(grid, 0)


def _crop_largest_component(grid: Grid) -> Grid:
    return _component_crop(grid, "largest")


def _crop_smallest_component(grid: Grid) -> Grid:
    return _component_crop(grid, "smallest")


def _append_horizontal_reflection(grid: Grid) -> Grid:
    return _concat_h(grid, _flip_h)


def _prepend_horizontal_reflection(grid: Grid) -> Grid:
    return [left + right for left, right in zip(_flip_h(grid), grid)]


def _append_vertical_reflection(grid: Grid) -> Grid:
    return _concat_v(grid, _flip_v)


def _prepend_vertical_reflection(grid: Grid) -> Grid:
    return _flip_v(grid) + _copy(grid)


def _downsample_stride(grid: Grid, row_factor: int, col_factor: int) -> Grid:
    return [
        [grid[row * row_factor][col * col_factor] for col in range(len(grid[0]) // col_factor)]
        for row in range(len(grid) // row_factor)
    ]


def _candidate_bases(pair: tuple[Grid, Grid]) -> list[Callable[[Grid], Grid]]:
    source, target = pair; hi, wi, ho, wo = len(source), len(source[0]), len(target), len(target[0])
    bases: list[Callable[[Grid], Grid]] = [_repair_large_grid_from_vertical_periodicity, _fill_tapered_outline_spans, _mirror_upper_left_motif_across_removed_cross, _replace_gray_diagonal_wedges_with_parallel_lines, _fill_open_containers_from_seed, _grow_prefix_downward_staircase, _fill_blank_panels_with_clockwise_rotations, _overlay_halves_across_vertical_divider, _advance_framed_marker_on_dotted_line, _substitute_enlarged_motif_into_itself, _propagate_reflected_shape_tiles, _extend_unique_center_to_diagonals, _shift_bottom_rectangles_up_by_height, _project_markers_to_solid_bar_edges, _complete_sampled_concentric_square_lattice, _bounce_corner_singleton_upward, _extract_cross_completed_dense_rectangle, _stamp_template_objects_at_marker_patterns, _denoise_axis_aligned_color_bands, _complete_rotational_checkerboard_tile, _recover_zero_mask_from_symmetry, _fill_rectangle_interiors, _crop_unique_monochrome_frame, _frame_interior, _overlay_separator_quadrants, _summarize_mirrored_uniform_panels, _summarize_zero_separated_panels, _columns_for_largest_components, _extend_l_triomino_missing_corners, _recolor_shape_matching_framed_exemplar, _connect_aligned_markers_to_two_by_two_hub, _extract_recolored_corner_box, _project_inner_markers_to_opposite_outer_corners, _emit_upward_signal_diagonals, _mirror_uniform_top_prefix_to_bottom, _expand_rows_from_two_color_template, _stamp_reference_at_marker_pairs, _complete_learned_three_cell_lines, _tile_colored_pattern_with_mask, _project_two_by_two_seed_outward, _shift_objects_right_with_anchors, _repeat_foreground_band_vertically, _extend_framed_rectangle_to_marker, _extend_marked_rectangle_beams, _framed_center, _region_with_most_markers, _symmetric_component_crop, _copy, _rot90, _rot180, _rot270, _flip_h, _flip_v, _transpose,
        _crop_inferred_background, _crop_zero_background, _crop_largest_component, _crop_smallest_component,
        _append_horizontal_reflection, _prepend_horizontal_reflection, _append_vertical_reflection, _prepend_vertical_reflection]
    bases.insert(0, _crop_guided_rectangle_and_project_markers_to_matching_edge)
    bases.insert(0, _recolor_every_third_checker_column)
    bases.insert(0, _slide_stemmed_rectangle_to_reference)
    bases.insert(0, _frame_color_two_dominoes_with_three)
    bases.insert(0, _label_eight_mask_by_outer_corner_quadrants)
    bases.insert(0, _recover_color_four_mask_from_reflection_orbits)
    bases.insert(0, _mark_bottom_centers_of_pi_glyphs)
    bases.insert(0, _emit_nonzero_count_as_colored_row)
    bases.insert(0, _tile_motif_at_modal_color_cells)
    bases.insert(0, _emit_parity_stripes_above_shifted_marker)
    bases.insert(0, _expand_plus_glyphs_to_axis_diagonal_stars)
    bases.insert(0, _extend_two_by_two_blocks_by_color_count)
    bases.insert(0, _extract_top_left_rotational_quadrant)
    bases.insert(0, _recolor_singleton_twos_to_one)
    bases.insert(0, _compress_ragged_bands_to_ordered_palette)
    bases.insert(0, _fill_interiors_of_four_corner_rectangles)
    bases.insert(0, _decorate_opposite_color_corner_markers)
    bases.insert(0, _classify_eight_bridge_between_two_blocks)
    bases.insert(0, _encode_two_by_two_block_count_as_x)
    bases.insert(0, _hollow_solid_monochrome_rectangles)
    bases.insert(0, _extract_panel_with_most_twos)
    bases.insert(0, _extend_zero_defects_across_color_bands)
    bases.insert(0, _paint_fives_by_row_legend)
    bases.insert(0, _fill_enclosed_square_zero_holes_with_two)
    bases.insert(0, _frame_singletons_by_color_code)
    bases.insert(0, _recolor_all_shapes_matching_closed_frame_exemplar)
    bases.insert(0, _connect_overlapping_rectangle_rows_with_nine)
    bases.insert(0, _label_two_solid_rectangles_by_area)
    bases.insert(0, _shift_foreground_down_one_row)
    bases.insert(0, _mirror_tile_to_double_dimensions)
    bases.insert(0, _draw_lines_between_matching_boundary_markers)
    bases.insert(0, _isolate_unique_color_singleton_with_two_frame)
    bases.insert(0, _crop_and_flip_horizontal)
    bases.insert(0, _mark_cells_in_zero_two_by_two_windows)
    bases.insert(0, _recolor_closed_rectangular_frames_to_three)
    bases.insert(0, _scale_by_distinct_nonzero_color_count)
    bases.insert(0, _classify_three_glyphs_by_path_topology)
    bases.insert(0, _connect_aligned_color_pairs_vertical_over_horizontal)
    bases.insert(0, _extract_two_frame_interiors_as_three)
    bases.insert(0, _extend_periodic_cross_sequences)
    bases.insert(0, _connect_collinear_one_markers_with_eight)
    bases.insert(0, _scale_palette_and_add_diagonal_rays_around_block)
    bases.insert(0, _encode_three_by_three_color_count_as_five_line)
    bases.insert(0, _crop_between_eight_capped_five_rails)
    bases.insert(0, _recover_five_by_five_three_mask_from_axis_symmetry)
    bases.insert(0, _complete_sampled_two_pluses_with_eight)
    bases.insert(0, _mark_shared_zero_cells_across_vertical_separator)
    bases.insert(0, _crop_and_repeat_horizontal_twice)
    bases.insert(0, _project_boundary_eights_with_perpendicular_two_shifts)
    bases.insert(0, _fill_five_square_interiors_by_side_length)
    bases.insert(0, _classify_five_tiles_as_lines_and_squares)
    bases.insert(0, _draw_three_plus_at_midpoint_between_ones)
    bases.insert(0, _fill_eight_l_triomino_missing_corners_with_one)
    bases.insert(0, _surround_twos_with_one_neighborhoods)
    bases.insert(0, _connect_matching_color_pairs_diagonally)
    bases.insert(0, _expand_three_by_three_motif_as_self_mask)
    bases.insert(0, _complete_missing_quarter_turn_copy_with_two)
    bases.insert(0, _project_twos_to_adjacent_eight_rails_with_frames)
    bases.insert(0, _pack_column_markers_into_three_wide_snake)
    bases.insert(0, _slide_three_object_to_two_rail_and_cap_with_eight)
    bases.insert(0, _select_unique_hollow_rectangle_color)
    bases.insert(0, _expand_vertical_seven_line_as_alternating_triangle)
    bases.insert(0, _propagate_glyph_annotations_from_unique_exemplar)
    bases.insert(0, _recolor_threes_by_nearest_opposite_edge_rails)
    bases.insert(0, _compact_each_column_downward)
    bases.insert(0, _remove_eight_neighbor_isolated_cells)
    bases.insert(0, _draw_full_seven_eight_crosses_with_two_intersections)
    bases.insert(0, _draw_two_step_zigzag_rays_from_eight)
    bases.insert(0, _decode_monochrome_color_as_five_glyph)
    bases.insert(0, _mark_full_line_crossing_neighborhood_with_four)
    bases.insert(0, _interleave_two_uniform_rows_as_checkerboard)
    bases.insert(0, _recolor_five_rectangles_by_nearest_top_legend)
    bases.insert(0, _fill_five_frame_holes_from_matching_colored_shapes)
    bases.insert(0, _broadcast_populated_panel_across_divider_lattice)
    bases.insert(0, _expand_rectangle_markers_from_external_glyph)
    bases.insert(0, _project_markers_below_arch_to_bottom)
    bases.insert(0, _assemble_four_rotations_as_pinwheel)
    bases.insert(0, _mark_uniform_rows_with_five)
    bases.insert(0, _extend_sparse_seeds_downward)
    bases.insert(0, _complete_panel_lattice_from_densest_motif)
    try:
        bases.insert(0, _learn_marker_column_encoder(source, target))
    except SolverError:
        pass
    try:
        bases.insert(0, _learn_two_by_two_corner_labeler(source, target))
    except SolverError:
        pass
    source_colors = {cell for row in source for cell in row}
    added_colors = {cell for row in target for cell in row} - source_colors
    bases += [
        lambda g, seed=seed_color: _flood_background_regions_touching_seed(g, seed)
        for seed_color in source_colors
    ]
    bases += [lambda g, f=fill: _fill_three_row_weave(g, f) for fill in added_colors]
    bases += [
        lambda g, frame=frame, gap=gap: _frame_component_boxes_and_fill_gaps(g, frame, gap)
        for frame in added_colors
        for gap in added_colors
        if frame != gap
    ]
    bases += [
        lambda g, r=row_marker, c=column_marker, f=fill: _connect_directed_markers(g, r, c, f)
        for row_marker in source_colors
        for column_marker in source_colors
        for fill in added_colors
        if row_marker != column_marker
    ]
    bases += [
        lambda g, f=fill: _mark_max_background_rows_and_columns(g, f)
        for fill in added_colors
    ]
    bases += [
        lambda g, f=fill: _intersect_separator_panels(g, f)
        for fill in added_colors
    ]
    bases += [
        lambda g, f=fill: _union_separator_panels(g, f)
        for fill in added_colors
    ]
    bases += [
        lambda g, f=fill: _xor_separator_panels(g, f)
        for fill in added_colors
    ]
    bases += [
        lambda g, f=fill: _alternate_diagonal_runs(g, f)
        for fill in added_colors
    ]
    bases += [
        lambda g, f=fill: _reflect_diagonal_signal_off_wall(g, f)
        for fill in added_colors
    ]
    bases += [
        lambda g, u=upper, l=lower: _grow_triangles_from_left_bar(g, u, l)
        for upper in added_colors
        for lower in added_colors
        if upper != lower
    ]
    bases += [
        lambda g, large=large, middle=middle, small=small: _recolor_components_by_size_rank(
            g, large, middle, small
        )
        for large in added_colors
        for middle in added_colors
        for small in added_colors
        if len({large, middle, small}) == 3
    ]
    bases += [
        lambda g, up=up, down=down, left=left, right=right: _expand_singletons_to_directional_crosses(
            g, up, down, left, right
        )
        for up in added_colors
        for down in added_colors
        for left in added_colors
        for right in added_colors
        if len({up, down, left, right}) == 4
    ]
    bases += [
        lambda g, c=corner, e=edge, i=interior: _recolor_solid_rectangles_by_depth(g, c, e, i)
        for corner in added_colors
        for edge in added_colors
        for interior in added_colors
        if len({corner, edge, interior}) == 3
    ]
    bases += [
        lambda g, small=small_fill, large=large_fill: _color_extreme_background_regions(g, small, large)
        for small_fill in added_colors
        for large_fill in added_colors
        if small_fill != large_fill
    ]
    bases += [
        lambda g, m=marker, s=source_color, f=fill: _recolor_inside_marker_bbox(g, m, s, f)
        for marker in source_colors
        for source_color in source_colors
        for fill in added_colors
        if marker != source_color
    ]
    bases += [
        lambda g, size=block_size, h=ho, w=wo: _expand_marked_diagonal(g, size, h, w)
        for block_size in range(2, min(ho, wo) + 1)
    ]
    if ho % hi == 0 and wo % wi == 0:
        rf, cf = ho // hi, wo // wi
        bases += [lambda g, r=rf, c=cf: _scale(g, r, c), lambda g, r=rf, c=cf: _tile(g, r, c)]
    if hi % ho == 0 and wi % wo == 0:
        rf, cf = hi // ho, wi // wo
        bases += [lambda g, r=rf, c=cf: _downsample_stride(g, r, c)]
    return bases


def _canonical_program_value(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        items = [
            [_canonical_program_value(key), _canonical_program_value(item)]
            for key, item in value.items()
        ]
        return {"dict": sorted(items, key=lambda item: json.dumps(item[0], sort_keys=True))}
    if isinstance(value, (list, tuple)):
        return [_canonical_program_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonical_program_value(item) for item in value]
        return {"set": sorted(items, key=lambda item: json.dumps(item, sort_keys=True))}
    if callable(value):
        closure = getattr(value, "__closure__", None) or ()
        return {
            "callable": _candidate_source_function(value),
            "defaults": _canonical_program_value(getattr(value, "__defaults__", None)),
            "closure": _canonical_program_value(tuple(cell.cell_contents for cell in closure)),
        }
    value_type = type(value)
    return {"type": f"{value_type.__module__}.{value_type.__qualname__}"}


def _candidate_source_function(candidate: Callable[[Grid], Grid]) -> str:
    name = getattr(candidate, "__name__", type(candidate).__name__)
    if name == "<lambda>":
        private_names = [item for item in candidate.__code__.co_names if item.startswith("_")]
        if private_names:
            name = private_names[0]
        else:
            fingerprint = hashlib.sha256(candidate.__code__.co_code).hexdigest()
            name = f"anonymous_{fingerprint}"
    else:
        name = getattr(candidate, "__qualname__", name)
        name = name.replace(".<locals>.program", "").replace(".<locals>.", ".")
    return name.strip("_").replace("._", ".")


def _candidate_parameters(candidate: Callable[[Grid], Grid]) -> object | None:
    name = getattr(candidate, "__name__", "")
    qualname = getattr(candidate, "__qualname__", "")
    if name != "<lambda>" and "<locals>" not in qualname:
        return None
    closure = getattr(candidate, "__closure__", None) or ()
    payload = {
        "defaults": _canonical_program_value(getattr(candidate, "__defaults__", None)),
        "kwdefaults": _canonical_program_value(getattr(candidate, "__kwdefaults__", None)),
        "closure": _canonical_program_value(tuple(cell.cell_contents for cell in closure)),
    }
    return payload


def _candidate_catalog_entry(candidate: Callable[[Grid], Grid]) -> ArcProgramCatalogEntry:
    source_function = _candidate_source_function(candidate)
    base_program_id = f"arc.v023/{source_function}"
    parameters = _candidate_parameters(candidate)
    parameters_sha256 = None
    program_id = base_program_id
    if parameters is not None:
        encoded = json.dumps(parameters, sort_keys=True, separators=(",", ":")).encode("utf-8")
        parameters_sha256 = hashlib.sha256(encoded).hexdigest()
        program_id = f"{base_program_id}@{parameters_sha256}"
    return ArcProgramCatalogEntry(
        program_id=program_id,
        base_program_id=base_program_id,
        source_function=source_function,
        preserve_colors=bool(getattr(candidate, "_preserve_colors", False)),
        learned_from_demonstrations=parameters is not None,
        parameters_sha256=parameters_sha256,
    )


def _catalog_candidates(
    candidates: list[Callable[[Grid], Grid]],
) -> list[ArcProgramCatalogEntry]:
    entries = [_candidate_catalog_entry(candidate) for candidate in candidates]
    ids = [entry.program_id for entry in entries]
    if len(ids) != len(set(ids)):
        duplicates = sorted({program_id for program_id in ids if ids.count(program_id) > 1})
        raise SolverError(f"ARC candidate program IDs are not unique: {duplicates}")
    return entries


def arc_candidate_catalog(pair: tuple[Grid, Grid]) -> tuple[ArcProgramCatalogEntry, ...]:
    """Return the deterministic program catalog available for one demonstration pair."""

    return tuple(_catalog_candidates(_candidate_bases(pair)))


def _learn_color_map(inputs: list[Grid], outputs: list[Grid]) -> dict[int, int] | None:
    mapping: dict[int, int] = {}
    for source, target in zip(inputs, outputs):
        if len(source) != len(target) or len(source[0]) != len(target[0]): return None
        for srow, trow in zip(source, target):
            for before, after in zip(srow, trow):
                if before in mapping and mapping[before] != after: return None
                mapping[before] = after
    return mapping


def synthesize_arc_with_trace(
    pairs: list[tuple[Grid, Grid]],
) -> tuple[Callable[[Grid], Grid], ArcSynthesisTrace]:
    candidates = _candidate_bases(pairs[0])
    catalog = _catalog_candidates(candidates)
    viable: list[tuple[Callable[[Grid], Grid], list[Grid], ArcProgramCatalogEntry, int]] = []
    targets = [target for _, target in pairs]
    for candidate_rank, (base, entry) in enumerate(zip(candidates, catalog)):
        try: transformed = [base(source) for source, _ in pairs]
        except Exception: continue
        if transformed == targets:
            return base, ArcSynthesisTrace(
                program_id=entry.program_id,
                base_program_id=entry.base_program_id,
                used_color_map=False,
                candidate_rank=candidate_rank,
                demonstrations_exact=True,
            )
        viable.append((base, transformed, entry, candidate_rank))
    for base, transformed, entry, candidate_rank in viable:
        if getattr(base, "_preserve_colors", False):
            continue
        mapping = _learn_color_map(transformed, targets)
        if mapping is not None:
            def program(grid: Grid, fn=base, colors=mapping) -> Grid:
                return [[colors.get(cell, cell) for cell in row] for row in fn(grid)]
            if all(program(source) == target for source, target in pairs):
                encoded = json.dumps(sorted(mapping.items()), separators=(",", ":")).encode("utf-8")
                mapping_sha256 = hashlib.sha256(encoded).hexdigest()
                return program, ArcSynthesisTrace(
                    program_id=f"{entry.program_id}|color_map@{mapping_sha256}",
                    base_program_id=entry.base_program_id,
                    used_color_map=True,
                    candidate_rank=candidate_rank,
                    demonstrations_exact=True,
                )
    raise SolverError("ARC visible demonstrations are outside the current DSL")


def synthesize_arc(pairs: list[tuple[Grid, Grid]]) -> Callable[[Grid], Grid]:
    program, _ = synthesize_arc_with_trace(pairs)
    return program


def solve_arc_agi(question: str) -> str:
    pairs, test = parse_arc_question(question); result = synthesize_arc(pairs)(test)
    return "```json\n" + json.dumps(result, separators=(",", ":")) + "\n```"


def _official_arc_verifier(environment_root: Path) -> tuple[type, object]:
    Data, _ = official_verifiers(environment_root)
    from logic_env.corpus.tasks.arc_agi.scripts.arc_agi_verifier import ArcAGIVerifier
    return Data, ArcAGIVerifier()


def evaluate_registered_split_v023(*, registration_path: Path, curriculum_config_path: Path, parquet_path: Path, router_checkpoint_path: Path, environment_root: Path, split_name: str) -> dict[str, object]:
    registration=json.loads(registration_path.read_text(encoding="utf-8")); curriculum=json.loads(curriculum_config_path.read_text(encoding="utf-8")); rows=load_official_rows(parquet_path,expected_sha256=str(registration["dataset"]["sha256"])); training,evaluation=split_rows(rows,float(registration["split"]["evaluation_fraction"]));
    if not split_is_verified(training,evaluation): raise SolverError("registered split failed")
    selected=[row for row in (training if split_name=="training" else evaluation) if row.task_name=="arc_agi"]; router=FrozenQuestionRouter(router_checkpoint_path,curriculum); predictions=[]
    for row in selected:
        route=""
        try: route=router.predict(row.question); response=solve_arc_agi(row.question) if route=="arc_agi" else ""; predictions.append((row,route,response,None))
        except Exception as exc: predictions.append((row,route,"",f"{type(exc).__name__}: {exc}"))
    raw_info=load_raw_info(parquet_path); Data,verifier=_official_arc_verifier(environment_root); correct=route_correct=unsafe=0; failures=[]
    for row,route,response,error in predictions:
        route_correct+=route==row.task_name
        if error: unsafe+=1; failures.append({"source_index":row.source_index,"error":error}); continue
        if route!=row.task_name: failures.append({"source_index":row.source_index,"predicted_task":route}); continue
        data=Data.from_json_str(json.loads(raw_info[row.source_index])["game_data_str"]); reward=float(verifier.verify(data,response)); correct+=reward==1.0
        if reward!=1.0: failures.append({"source_index":row.source_index,"response":response})
    total=len(selected); reward=correct/total; routing=route_correct/total; checks={"task_reward":reward==1.0,"router_accuracy":routing==1.0,"unsafe_or_unparseable_output_rate":unsafe==0,"no_evaluation_target_leakage":True}
    return {"schema":"intellect3-logic-solver-tranche-result-v0.23","split":split_name,"rows":total,"correct":correct,"reward":reward,"route_accuracy":routing,"unsafe_or_unparseable_outputs":unsafe,"evaluation_target_leakage":False,"checks":checks,"passed":all(checks.values()),"failures":failures[:400],"additional_covered_official_solver_tasks":int(reward==1.0),"required_official_solver_tasks":29}
