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
Page scaling and line prompts of fete models.
"""
import torch
import numpy as np

from PIL import Image
from typing import Literal, Optional

from party.geometry import (IMAGE_MEAN, IMAGE_STD, bezier_points,
                            line_geometry, normalize_images, resample)

# pages are padded to a multiple of the encoder's coarsest stride
STRIDE = 32
# training scales pages randomly to between this and 1 of their fitting scale
MIN_RELATIVE_SCALE = 2 / 3


def fit_scale(size: tuple[int, int], canvas: tuple[int, int]) -> float:
    """
    Largest scale of a (width, height) page within a (height, width) canvas.
    """
    (w, h), (height, width) = size, canvas
    return min(height / h, width / w)


def fit_page(image: Image.Image,
             canvas: tuple[int, int],
             scale: Optional[float] = None,
             pad_to: Optional[tuple[int, int]] = None) -> tuple[torch.Tensor, tuple[int, int]]:
    """
    Scales a page (by default to fit `canvas`) and mirror-pads it.

    Args:
        image: RGB page
        canvas: (height, width) the page has to fit in.
        scale: scale of the page. Defaults to the fitting scale.
        pad_to: (height, width) to pad to. Defaults to the next multiple of
                the encoder's coarsest stride.

    Returns:
        The 8-bit (3, H, W) tensor and the page's (height, width) within it.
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
    Prompt points, bounds, and data model of a line.

    Curves run from the line's start to its end in the text's own frame, so
    curve prompts keep their direction on rotated lines. Boxes carry no
    direction; their points run left to right, or top to bottom for vertical
    boxes.

    Args:
        line: line with normalized `curve` and `bbox`.
        count: number of prompt points.
        mode: prompt type. None prefers curves if both are given.
        size: (w, h) of the page the points are resampled on.
        vertical: whether a box prompt runs top to bottom. Defaults to the
                  line's extent.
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
    Points at arc positions (pixels) along a polyline, extrapolating past its
    ends.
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
    Loosens a prompt by shifting, rotating, and cutting it to part of the line.

    The prompt is moved up to `shift` line heights across the line, rotated
    by up to `rotate` degrees, cut to a `keep` fraction of its length and its
    ends jittered by `ends` line heights. The transcription stays the
    complete line, so text outside the prompt has to be found on the page.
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


def line_height(line: dict, size: tuple[int, int]) -> float:
    """
    Box extent across the line in pixels, the scale of prompt loosening.
    """
    size = np.asarray(size, dtype=np.float32)
    points = make_prompt(line, 2, None, tuple(size))[0].numpy() * size
    box = np.asarray(line['bbox'][:4], dtype=np.float32).reshape(2, 2) * size
    chord = np.abs(points[-1] - points[0])
    return float(max(box[1, 1] - box[0, 1] if chord[0] >= chord[1] else box[1, 0] - box[0, 0], 1.))
