"""Local 0ms AMP1-style tools: crop_zoom, spatial grid overlay, and Hanoi solver."""

from __future__ import annotations

from collections import deque
from io import BytesIO
from typing import Any

from PIL import Image, ImageDraw

PEG_ORDER = ("left", "middle", "right")


def crop_zoom_jpeg(
    jpeg_bytes: bytes,
    box_1000: list[int] | tuple[int, int, int, int],
    quality: int = 90,
) -> bytes:
    """Crop a region using Gemini's native [ymin, xmin, ymax, xmax] 0..1000 coordinates."""
    ymin, xmin, ymax, xmax = [int(v) for v in box_1000]
    img = Image.open(BytesIO(jpeg_bytes)).convert("RGB")
    w, h = img.size

    x0 = max(0, min(w - 1, round(xmin * w / 1000)))
    y0 = max(0, min(h - 1, round(ymin * h / 1000)))
    x1 = max(x0 + 1, min(w, round(xmax * w / 1000)))
    y1 = max(y0 + 1, min(h, round(ymax * h / 1000)))

    cropped = img.crop((x0, y0, x1, y1))
    # Upscale small crops so small bottle text / bead counts stay readable
    min_dim = min(cropped.size)
    if min_dim < 320:
        scale = 320 / min_dim
        cropped = cropped.resize(
            (round(cropped.width * scale), round(cropped.height * scale)),
            Image.Resampling.BICUBIC,
        )

    buf = BytesIO()
    cropped.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def overlay_region_grid(jpeg_bytes: bytes, quality: int = 85) -> bytes:
    """Overlay subtle LEFT / CENTER / RIGHT reference lines for System 2 spatial grounding.

    Never applied to images sent to WALL-OSS 1.0.
    """
    img = Image.open(BytesIO(jpeg_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    x1 = w // 3
    x2 = (2 * w) // 3
    line_color = (255, 220, 40)
    draw.line([(x1, 0), (x1, h)], fill=line_color, width=2)
    draw.line([(x2, 0), (x2, h)], fill=line_color, width=2)

    labels = [("LEFT", 10), ("CENTER", x1 + 10), ("RIGHT", x2 + 10)]
    for text, lx in labels:
        draw.rectangle([lx - 4, 6, lx + 56, 22], fill=(0, 0, 0))
        draw.text((lx, 8), text, fill=line_color)

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def solve_hanoi_next_move(
    pegs: dict[str, list[int]],
    target_peg: str = "right",
) -> dict[str, Any] | None:
    """Exact BFS shortest-path solver for arbitrary valid Tower of Hanoi states.

    Conventions:
    - Discs are positive integers where smaller number = smaller disc (e.g. 1=small, 2=medium, 3=large).
    - Each peg list is ordered bottom -> top (e.g. [3, 2, 1] has disc 1 on top).
    - Returns None when all discs are already stacked on `target_peg`.
    - Raises ValueError if the input peg configuration violates the Hanoi rule (larger on smaller).
    """
    if target_peg not in PEG_ORDER:
        raise ValueError(f"target_peg must be one of {PEG_ORDER}")

    normalized: list[tuple[int, ...]] = []
    all_discs: list[int] = []
    for name in PEG_ORDER:
        stack = [int(d) for d in pegs.get(name, [])]
        for i in range(len(stack) - 1):
            if stack[i] <= stack[i + 1]:
                raise ValueError(f"Invalid Hanoi stack on {name}: {stack} (must be bottom->top strictly decreasing)")
        normalized.append(tuple(stack))
        all_discs.extend(stack)

    if not all_discs:
        return None
    if len(set(all_discs)) != len(all_discs):
        raise ValueError(f"Duplicate disc IDs in pegs: {pegs}")

    goal_stack = tuple(sorted(all_discs, reverse=True))
    target_idx = PEG_ORDER.index(target_peg)
    start_state = tuple(normalized)
    if start_state[target_idx] == goal_stack:
        return None

    queue: deque[tuple[tuple[tuple[int, ...], ...], tuple[int, int, int] | None]] = deque([(start_state, None)])
    visited = {start_state}

    while queue:
        state, first_move = queue.popleft()
        for src in range(3):
            if not state[src]:
                continue
            disc = state[src][-1]
            for dst in range(3):
                if src == dst:
                    continue
                if state[dst] and state[dst][-1] < disc:
                    continue
                next_pegs = list(state)
                next_pegs[src] = state[src][:-1]
                next_pegs[dst] = state[dst] + (disc,)
                next_state = tuple(next_pegs)
                if next_state in visited:
                    continue
                move = first_move if first_move is not None else (disc, src, dst)
                if next_state[target_idx] == goal_stack:
                    d_id, s_idx, t_idx = move
                    return {
                        "disc": d_id,
                        "from_peg": PEG_ORDER[s_idx],
                        "to_peg": PEG_ORDER[t_idx],
                    }
                visited.add(next_state)
                queue.append((next_state, move))

    raise RuntimeError(f"No legal Hanoi path found from state: {pegs}")
