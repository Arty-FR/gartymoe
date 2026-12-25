"""Pictures of the expert grid as numpy arrays, without any toolkit."""
from __future__ import annotations

import numpy as np

PALETTE = np.array([(46, 125, 90), (54, 104, 170), (176, 112, 38), (140, 80, 150), (150, 60, 70), (90, 130, 140), (120, 120, 60), (100, 100, 110)], np.float32)
EMPTY = np.array((30, 34, 42), np.float32)
BRIGHT = np.array((255, 250, 220), np.float32)


def heat(v: np.ndarray) -> np.ndarray:
    """0..1 to a dark blue - orange - white scale."""
    stops = np.array([0, .25, .5, .75, 1.0])
    colors = np.array([(24, 28, 48), (58, 60, 130), (180, 70, 90), (245, 150, 60), (255, 245, 200)], np.float32)
    return np.stack([np.interp(v, stops, colors[:, c]) for c in range(3)], -1).astype(np.float32)


def rank_order(counts: np.ndarray) -> np.ndarray:
    """Experts of each layer from the most to the least used."""
    return np.argsort(-counts.astype(np.float64), axis=1, kind="stable")


def grid(shape: tuple[int, int], device: np.ndarray | None = None, counts: np.ndarray | None = None, glow: np.ndarray | None = None,
         mode: str = "device", only: int | None = None, order: np.ndarray | None = None) -> np.ndarray:
    """RGB [layer, expert, 3]. glow: 0..1, recent activations."""
    if mode == "heat" and counts is not None:
        top = np.maximum(counts.max(1, keepdims=True), 1).astype(np.float64)
        rgb = heat(np.sqrt(counts / top))
    elif device is not None:
        rgb = PALETTE[device % len(PALETTE)] * 0.75
    else:
        rgb = np.broadcast_to(EMPTY, (*shape, 3)).copy()
    if only is not None and device is not None:
        rgb = np.where((device == only)[..., None], rgb, EMPTY)
    if glow is not None:
        rgb = rgb + (BRIGHT - rgb) * glow.clip(0, 1)[..., None]
    if order is not None:
        rgb = np.take_along_axis(rgb, order[..., None], 1)
    return rgb.clip(0, 255).astype(np.uint8)


def to_ppm(rgb: np.ndarray, cell_w: int, cell_h: int) -> bytes:
    """Enlarged picture with a separation between the cells when they are large enough."""
    big = np.repeat(np.repeat(rgb, cell_h, 0), cell_w, 1)
    if cell_w >= 4:
        big[:, cell_w - 1::cell_w] = big[:, cell_w - 1::cell_w] // 3
    if cell_h >= 4:
        big[cell_h - 1::cell_h] = big[cell_h - 1::cell_h] // 3
    return b"P6 %d %d 255\n" % (big.shape[1], big.shape[0]) + big.tobytes()
