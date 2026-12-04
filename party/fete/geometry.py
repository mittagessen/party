#
# Copyright 2026 Benjamin Kiessling
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing
# permissions and limitations under the License.
"""
Page scaling and line prompt geometry for fete models.
"""
import torch
import numpy as np

from PIL import Image
from typing import Literal, Optional

from party.geometry import (IMAGE_MEAN, IMAGE_STD, bezier_points,
                            line_geometry, normalize_images, resample)

# Pages are padded to a multiple of the encoder's coarsest stride.
STRIDE = 32
# During training, pages are randomly scaled between this fraction and 1.0 of fit_scale.
MIN_RELATIVE_SCALE = 2 / 3


def fit_scale(size: tuple[int, int], canvas: tuple[int, int]) -> float:
    """
    Return the largest scale factor that fits a (width, height) page inside
    a (height, width) canvas without distorting its aspect ratio.
    """
    (w, h), (height, width) = size, canvas
    return min(height / h, width / w)


def fit_page(image: Image.Image,
             canvas: tuple[int, int],
             scale: Optional[float] = None,
             pad_to: Optional[tuple[int, int]] = None) -> tuple[torch.Tensor, tuple[int, int]]:
    """
    Scale a page image (by default to fit ``canvas``) and mirror-pad it on the
    bottom and right.

    Args:
        image: Input RGB page image.
        canvas: Target ``(height, width)`` bounds.
        scale: Explicit scale factor; defaults to :func:`fit_scale`.
        pad_to: Explicit ``(height, width)`` to pad to; defaults to the next
                multiple of :data:`STRIDE`.

    Returns:
        A tuple ``(tensor, (page_height, page_width))`` where ``tensor`` is a
        uint8 ``(3, H, W)`` image and ``(page_height, page_width)`` is the
        unpadded page extent.
    """
    w, h = image.size
    scale = fit_scale(image.size, canvas) if scale is None else scale
    size = (max(1, min(round(w * scale), canvas[1])), max(1, min(round(h * scale), canvas[0])))
    if size != image.size:
        image = image.resize(size, Image.BILINEAR)
    page = np.asarray(image.convert('RGB'))
    height, width = pad_to or (-(-page.shape[0] // STRIDE) * STRIDE, -(-page.shape[1] // STRIDE) * STRIDE)
    page = np.pad(page, ((0, height - page.shape[0]), (0, width - page.shape[1]), (0, 0)), mode='symmetric')
    return torch.from_numpy(page).permute(2, 0, 1).contiguous(), (size[1], size[0])


def make_prompt(line: dict,
                count: int,
                mode: Literal['curves', 'boxes', None] = None,
                size: tuple[int, int] = (1, 1),
                vertical: Optional[bool] = None) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Build normalized prompt points, bounding box, and prompt kind for a line.

    Curve prompts preserve baseline direction (start to end), including on
    rotated lines. Box prompts have no intrinsic direction and run left to
    right, or top to bottom for vertical boxes.

    Args:
        line: Line dict containing normalized ``curve`` and/or ``bbox``.
        count: Number of prompt points to sample.
        mode: ``'curves'``, ``'boxes'``, or ``None`` (prefer curves when present).
        size: ``(width, height)`` in pixels used for arc-length resampling.
        vertical: Force vertical orientation for box prompts; defaults to the
                  line's aspect ratio.

    Returns:
        ``(points, bounds, kind)`` with ``kind == 0`` for curves and ``1`` for boxes.
    """
    curve = bezier_points(line['curve'], max(64, count)) if line.get('curve') is not None else None
    mode = mode or ('curves' if curve is not None else 'boxes')
    if mode == 'curves':
        if curve is None:
            raise ValueError('Missing curve prompt.')
        points = resample(np.asarray(curve).reshape(-1, 2) * size, count) / size
        bounds = np.r_[points.min(0), points.max(0)]
        kind = 0
    elif mode == 'boxes':
        if line.get('bbox') is None:
            raise ValueError('Missing box prompt.')
        bounds = np.asarray(line['bbox'], dtype=np.float32)[:4]
        x0, y0, x1, y1 = bounds
        if x1 <= x0 or y1 <= y0:
            raise ValueError('Zero-area box prompt.')
        if vertical is None:
            extent = np.ptp(curve * size, axis=0) if curve is not None else (bounds[2:] - bounds[:2]) * size
            vertical = extent[1] > extent[0]
        if vertical:
            points = np.stack([np.full(count, (x0 + x1) / 2), np.linspace(y0, y1, count)], axis=-1)
        else:
            points = np.stack([np.linspace(x0, x1, count), np.full(count, (y0 + y1) / 2)], axis=-1)
        kind = 1
    else:
        raise ValueError(f'Unknown prompt mode {mode}.')
    if not np.isfinite(points).all() or not np.isfinite(bounds).all():
        raise ValueError('Non-finite prompt.')
    return torch.tensor(points, dtype=torch.float32), torch.tensor(bounds, dtype=torch.float32), kind


def _along(points, positions):
    """
    Interpolate points at arc-length ``positions`` (in pixels) along a
    polyline, linearly extrapolating past its endpoints.
    """
    lengths = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    total = max(lengths[-1], 1.)
    u = positions / total * (len(points) - 1)
    i = np.clip(np.floor(u), 0, len(points) - 2).astype(int)
    return points[i] + (u - i)[:, None] * (points[i + 1] - points[i]), total


def loosen_prompt(points: torch.Tensor,
                  bounds: torch.Tensor,
                  kind: int,
                  height: float,
                  size: tuple[int, int],
                  rng: np.random.Generator,
                  shift: float = 0.5,
                  keep: tuple[float, float] = (0.5, 1.0),
                  ends: float = 0.3,
                  rotate: float = 2.0) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Randomly perturb a line prompt by shifting, rotating, and truncating it.

    The prompt is shifted up to ``shift`` line heights perpendicular to the
    line, rotated by up to ``rotate`` degrees, cropped to a ``keep`` fraction
    of its length, and its endpoints jittered by ``ends`` line heights. The
    target transcription is left unchanged so the model learns to read beyond
    tight prompt boundaries.
    """
    size = np.asarray(size, dtype=np.float32)
    P = points.numpy() * size
    _, length = _along(P, np.zeros(1))
    fraction = rng.uniform(*keep)
    start = rng.uniform(0, 1 - fraction) * length
    Q, _ = _along(P, np.linspace(start + rng.uniform(-ends, ends) * height,
                                 start + fraction * length + rng.uniform(-ends, ends) * height, len(P)))
    center = Q.mean(0)
    angle = np.deg2rad(rng.uniform(-rotate, rotate))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    Q = (Q - center) @ rotation.T + center
    direction = Q[-1] - Q[0]
    direction = direction / max(np.linalg.norm(direction), 1e-6)
    Q = Q + np.array([direction[1], -direction[0]]) * rng.uniform(-shift, shift) * height
    if kind == 1:
        half = height / 2 * rng.uniform(0.8, 1.2)
        if abs(direction[0]) >= abs(direction[1]):
            box = [Q[:, 0].min(), Q[:, 1].mean() - half, Q[:, 0].max(), Q[:, 1].mean() + half]
        else:
            box = [Q[:, 0].mean() - half, Q[:, 1].min(), Q[:, 0].mean() + half, Q[:, 1].max()]
        bounds = torch.tensor(np.asarray(box) / np.tile(size, 2), dtype=torch.float32)
    else:
        bounds = torch.tensor(np.r_[Q.min(0), Q.max(0)] / np.tile(size, 2), dtype=torch.float32)
    return torch.tensor(Q / size, dtype=torch.float32), bounds


def line_height(line: dict,
                size: tuple[int, int],
                points: Optional[torch.Tensor] = None,
                bounds: Optional[torch.Tensor] = None) -> float:
    """
    Return the bounding box thickness perpendicular to the line in pixels.
    """
    size_arr = np.asarray(size, dtype=np.float32)
    if points is not None:
        pts = points.numpy() * size_arr
    else:
        pts = None
        for mode in ('curves', 'boxes'):
            try:
                pts = make_prompt(line, 2, mode, tuple(size))[0].numpy() * size_arr
                break
            except ValueError:
                continue
        if pts is None:
            return 1.0
    chord = np.abs(pts[-1] - pts[0])
    bbox = line.get('bbox')
    if bbox is not None:
        box = np.asarray(bbox[:4], dtype=np.float32).reshape(2, 2) * size_arr
        extent = box[1, 1] - box[0, 1] if chord[0] >= chord[1] else box[1, 0] - box[0, 0]
        return float(max(extent, 1.0))
    if bounds is not None:
        box = bounds.numpy()[:4].reshape(2, 2) * size_arr
    else:
        box = np.vstack([pts.min(0), pts.max(0)])
    extent = box[1, 1] - box[0, 1] if chord[0] >= chord[1] else box[1, 0] - box[0, 0]
    return float(max(extent, 0.05 * float(np.linalg.norm(chord)), 1.0))
