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
Shared line geometry, curve fitting, and OCR record helpers for party and fête.
"""
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Optional, Union

import numpy as np
import torch
from kraken.containers import BaselineOCRRecord, BBoxOCRRecord

if TYPE_CHECKING:
    from kraken.containers import BaselineLine, BBoxLine, ocr_record

logger = logging.getLogger(__name__)

IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def normalize_images(images: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Normalizes 8-bit pages ``(N, 3, H, W)`` with ImageNet statistics.
    """
    scale = torch.tensor([1.0 / (255.0 * s) for s in IMAGE_STD], device=images.device, dtype=torch.float32).view(1, 3, 1, 1)
    bias = torch.tensor([-m / s for m, s in zip(IMAGE_MEAN, IMAGE_STD)], device=images.device, dtype=torch.float32).view(1, 3, 1, 1)
    return images.float().mul_(scale).add_(bias).to(dtype)


def _bernstein3(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t)[..., None]
    u = 1 - t
    return np.concatenate([u ** 3, 3 * u ** 2 * t, 3 * u * t ** 2, t ** 3], axis=-1)


def bezier_points(curve, count: int = 32) -> np.ndarray:
    """
    Samples `count` points of a cubic Bézier curve given as 4 control points.
    """
    curve = np.asarray(curve, dtype=np.float32).reshape(4, 2)
    t = np.linspace(0, 1, count, dtype=np.float32)
    return (_bernstein3(t) @ curve).astype(np.float32)


def bezier_fit(bl: np.ndarray) -> np.ndarray:
    """
    Least-squares interior control points of a cubic Bézier curve fitted to a
    polyline parameterized by chord length.
    """
    dt = np.linalg.norm(np.diff(bl, axis=0), axis=1)
    t = np.r_[0.0, (dt / dt.sum()).cumsum()]
    return (np.linalg.pinv(_bernstein3(t)) @ bl)[1:-1]


def resample(points, count: int) -> np.ndarray:
    """
    Resamples a polyline to `count` points at equal arc length.
    """
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('A baseline needs at least two finite points.')
    lengths = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if lengths[-1] <= 0:
        raise ValueError('Zero-length baseline.')
    keep = np.r_[True, np.diff(lengths) > 0]
    positions = np.linspace(0, lengths[-1], count)
    result = np.stack([np.interp(positions, lengths[keep], points[keep, i]) for i in range(2)], axis=-1)
    return result.astype(np.float32)


def line_boundary(line: Union['BaselineLine', 'BBoxLine']) -> Optional[list[tuple[float, float]]]:
    """
    Polygon enclosing a line: the bounding box of a BBoxLine, the boundary of
    a BaselineLine, or its baseline when it has none.
    """
    if line.type == 'bbox':
        if not line.bbox:
            return None
        xmin, ymin, xmax, ymax = line.bbox
        return [(xmin, ymin), (xmax, ymax)]
    return line.boundary or line.baseline


def to_curve(baseline,
             im_size: tuple[int, int],
             min_points: int = 8,
             clamp_tolerance: float = 0.02) -> Optional[list[float]]:
    """
    Converts a poly(base)line to the 4 normalized control points of a cubic
    Bézier curve, or None if degenerate or out of bounds.
    """
    if baseline is None:
        return None
    baseline = np.asarray(baseline, dtype=np.float64).reshape(-1, 2)
    if len(baseline) < 2 or not np.linalg.norm(np.diff(baseline, axis=0), axis=1).sum() > 0:
        logger.info('Skipping line with degenerate baseline')
        return None
    if len(baseline) < min_points:
        baseline = resample(baseline, min_points).astype(np.float64)
    curve = np.concatenate(([baseline[0]], bezier_fit(baseline), [baseline[-1]])) / im_size
    if not np.all(np.isfinite(curve)):
        logger.info('Skipping line with non-finite curve points')
        return None
    if np.any(curve < -clamp_tolerance) or np.any(curve > 1 + clamp_tolerance):
        logger.info('Skipping line with curve points substantially outside image bounds')
        return None
    return np.clip(curve, 0.0, 1.0).flatten().tolist()


def to_bbox(boundary,
            im_size: tuple[int, int],
            clamp_tolerance: float = 0.02) -> Optional[list[float]]:
    """
    Converts a polygon to a normalized bbox in ``xyxyc_xc_yhw`` format, or None
    if degenerate or out of bounds.
    """
    if not boundary:
        return None
    pts = np.asarray(boundary, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0 or not np.all(np.isfinite(pts)):
        logger.info('Skipping line with non-finite bbox values')
        return None
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    w, h = xmax - xmin, ymax - ymin
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    bbox = np.array([[xmin, ymin], [xmax, ymax], [cx, cy], [w, h]]) / im_size
    if np.any(bbox < -clamp_tolerance) or np.any(bbox > 1 + clamp_tolerance):
        logger.info('Skipping line with bbox substantially outside image bounds')
        return None
    return np.clip(bbox, 0.0, 1.0).flatten().tolist()


def line_geometry(line: Union['BaselineLine', 'BBoxLine'], im_size: tuple[int, int]) -> dict:
    """
    Normalized curve and box of a kraken line, as compiled datasets store them.
    """
    return {'curve': to_curve(line.baseline, im_size) if line.type == 'baselines' else None,
            'bbox': to_bbox(line_boundary(line), im_size)}


def valid_geometry(geometry: Optional[list[float]], eps: float = 1e-6) -> bool:
    points = np.asarray(geometry, dtype=np.float32)
    return bool(points.shape == (8,) and np.isfinite(points).all() and
                (points >= -eps).all() and (points <= 1.0 + eps).all())


def valid_bbox(bbox: Optional[list[float]], eps: float = 1e-6) -> bool:
    if not valid_geometry(bbox, eps=eps):
        return False
    x0, y0, x1, y1, _, _, width, height = bbox
    return x0 <= x1 + eps and y0 <= y1 + eps and min(width, height) > eps


def make_ocr_record(line: Union['BaselineLine', 'BBoxLine'],
                    decoded: list[tuple[str, int, int, float]],
                    num_frames: int,
                    *,
                    logits=None,
                    languages=None,
                    training_reorder: Union[bool, Literal['L', 'R']] = False,
                    inference_reorder: Union[bool, Literal['L', 'R']] = False) -> 'ocr_record':
    """
    Builds a ``BaselineOCRRecord`` or ``BBoxOCRRecord`` with character cuts
    mapped proportionally from ``[0, num_frames)`` onto the line geometry.
    """
    if languages:
        line = replace(line, language=languages)
    prediction = ''.join(x[0] for x in decoded)
    confidences = [x[3] for x in decoded]
    display_order = bool(training_reorder)
    t = max(num_frames, 1)
    if line.type == 'baselines':
        baseline = np.asarray(line.baseline or [], dtype=float).reshape(-1, 2)
        length = np.linalg.norm(np.diff(baseline, axis=0), axis=1).sum() if len(baseline) >= 2 else 0.0
        cuts = [(start / t * length, (end + 1) / t * length) for _, start, end, _ in decoded]
        record = BaselineOCRRecord(prediction, cuts, confidences, line, display_order=display_order, logits=logits)
    else:
        x0, y0, x1, y1 = line.bbox or (0, 0, 0, 0)
        cuts = []
        vertical = line.text_direction.startswith('vertical')
        for _, start, end, _ in decoded:
            if vertical:
                a, b = y0 + start / t * (y1 - y0), y0 + (end + 1) / t * (y1 - y0)
                cuts.append([(x0, a), (x1, a), (x1, b), (x0, b)])
            else:
                a, b = x0 + start / t * (x1 - x0), x0 + (end + 1) / t * (x1 - x0)
                cuts.append([(a, y0), (b, y0), (b, y1), (a, y1)])
        record = BBoxOCRRecord(prediction, cuts, confidences, line, display_order=display_order, logits=logits)
    if not display_order or not inference_reorder:
        return record
    direction = inference_reorder if inference_reorder in ('L', 'R') else training_reorder
    record = record.logical_order(base_dir=direction if direction in ('L', 'R') else None)
    # kraken's reordering drops the line's language
    record.language = line.language
    return record
