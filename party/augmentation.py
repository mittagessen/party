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
Augmentation for party and fête training.
"""
import math
import numpy as np

from PIL import Image, ImageFilter
from typing import Callable, Optional
from torchvision.transforms import v2

from party.geometry import bezier_points, to_curve

__all__ = ['PageAugmenter', 'bezier_points', 'map_line']

# probability of a random resized crop, a rotation, and a perspective warp per page
GEOMETRIC_PROBABILITY = 0.1


def _inside(points):
    return ((points >= 0) & (points <= 1)).all(-1)


def _apply(maps, points):
    """
    Maps normalized points through page maps, returning them and whether
    they stay on the page.
    """
    visible = np.ones(len(points), dtype=bool)
    for page_map in maps:
        points, seen = page_map(points)
        visible &= seen & _inside(points)
    return points, visible & _inside(points)


def _box_outline(box, count=8):
    x0, y0, x1, y1 = box
    t = np.linspace(0, 1, count, endpoint=False)
    return np.concatenate([np.stack([x0 + (x1 - x0) * t, np.full(count, y0)], -1),
                           np.stack([np.full(count, x1), y0 + (y1 - y0) * t], -1),
                           np.stack([x1 - (x1 - x0) * t, np.full(count, y1)], -1),
                           np.stack([np.full(count, x0), y1 - (y1 - y0) * t], -1)])


def map_line(line: dict, maps: list[Callable], size: tuple[int, int]) -> Optional[dict]:
    """
    Maps a line's geometry through page maps on a (width, height) page.

    Returns None if the line leaves the page.
    """
    size = np.asarray(size, dtype=np.float32)
    mapped = dict(line)
    if line.get('curve') is not None:
        points, visible = _apply(maps, bezier_points(line['curve'], 32))
        if not visible.all() or (curve := to_curve(points * size, size)) is None:
            return None
        mapped['curve'] = curve
    if line.get('bbox') is not None:
        points, visible = _apply(maps, _box_outline(np.asarray(line['bbox'][:4], dtype=np.float32)))
        if not visible.all():
            return None
        low, high = points.min(0), points.max(0)
        if (high <= low).any():
            return None
        mapped['bbox'] = np.r_[low, high, (low + high) / 2, high - low].astype(np.float32).tolist()
    return mapped


def _blur(image, sigma):
    """
    party's 3x3 Gaussian blur in PIL, as torchvision's PIL path is slow.
    """
    weights = np.exp(-np.arange(-1, 2) ** 2 / (2 * sigma ** 2))
    kernel = np.outer(weights, weights)
    return image.filter(ImageFilter.Kernel((3, 3), (kernel / kernel.sum()).ravel().tolist(), scale=1))


def _fill(image):
    return tuple(int(v) for v in np.median(np.asarray(image.reduce(16)).reshape(-1, 3), 0))


def _homography(source, target):
    """
    3x3 matrix mapping four source points onto four target points.
    """
    rows = []
    for (x, y), (u, v) in zip(source, target):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, v])
    rows = np.asarray(rows, dtype=np.float64)
    h = np.linalg.solve(rows[:, :8], rows[:, 8])
    return np.append(h, 1).reshape(3, 3)


class PageAugmenter:
    """
    party's augmentation of a training page and its lines' geometry.

    Colour jitter, random grayscale and blur on every page, and a random
    resized crop around a line, a rotation of up to 5 degrees, and a
    perspective warp.
    """
    def __init__(self):
        self.photometric = v2.Compose([v2.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1),
                                       v2.RandomGrayscale()])

    def __call__(self, image: Image.Image, lines: list[dict]):
        rng = np.random.default_rng()
        original, maps = (image, lines), []
        width, height = image.size
        for transform in (self._crop, self._rotate, self._perspective):
            if rng.random() < GEOMETRIC_PROBABILITY:
                image, page_map = transform(image, lines, maps, rng)
                if page_map is not None:
                    maps.append(page_map)
        if maps:
            lines = [line for line in (map_line(line, maps, (width, height)) for line in lines) if line is not None]
            if not lines:
                return original
        return _blur(self.photometric(image), rng.uniform(0.1, 2.0)), lines

    def _crop(self, image, lines, maps, rng):
        """
        Random resized crop around a line, resized to the page.
        """
        width, height = image.size
        reference = lines[rng.integers(len(lines))]
        if reference.get('bbox') is not None:
            outline = _box_outline(np.asarray(reference['bbox'][:4], dtype=np.float32))
        elif reference.get('curve') is not None:
            outline = bezier_points(reference['curve'])
        else:
            return image, None
        outline, visible = _apply(maps, outline)
        if not visible.all():
            return image, None
        (x0, y0), (x1, y1) = outline.min(0) * (width, height), outline.max(0) * (width, height)
        for _ in range(8):
            area = width * height * rng.uniform(0.5, 1.0)
            ratio = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
            w, h = round(math.sqrt(area * ratio)), round(math.sqrt(area / ratio))
            if w > width or h > height or x1 - x0 > w or y1 - y0 > h:
                continue
            left_range = (max(0, math.ceil(x1 - w)), min(width - w, math.floor(x0)))
            top_range = (max(0, math.ceil(y1 - h)), min(height - h, math.floor(y0)))
            if left_range[0] > left_range[1] or top_range[0] > top_range[1]:
                continue
            left, top = rng.integers(left_range[0], left_range[1] + 1), rng.integers(top_range[0], top_range[1] + 1)
            image = image.crop((left, top, left + w, top + h)).resize((width, height), Image.BILINEAR)
            offset, crop, size = np.asarray([left, top]), np.asarray([w, h]), np.asarray([width, height])
            return image, lambda points: ((points * size - offset) / crop, np.ones(len(points), dtype=bool))
        return image, None

    def _rotate(self, image, lines, maps, rng):
        width, height = image.size
        angle = rng.uniform(-5, 5)
        image = image.rotate(angle, resample=Image.BILINEAR, fillcolor=_fill(image))
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        size, centre = np.asarray([width, height]), np.asarray([width, height]) / 2

        def page_map(points):
            x, y = (points * size - centre).T
            # PIL turns the page counter-clockwise on screen, with y pointing down
            return (np.stack([x * c + y * s, -x * s + y * c], -1) + centre) / size, np.ones(len(points), dtype=bool)
        return image, page_map

    def _perspective(self, image, lines, maps, rng):
        """
        Perspective warp.
        """
        width, height = image.size
        dx, dy = 0.2 * width / 2, 0.2 * height / 2
        source = np.asarray([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float64)
        target = source + np.asarray([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * rng.uniform(0, 1, (4, 2)) * (dx, dy)
        forward, inverse = _homography(source, target), _homography(target, source)
        image = image.transform(image.size, Image.PERSPECTIVE, (inverse / inverse[2, 2]).ravel()[:8],
                                resample=Image.BILINEAR, fillcolor=_fill(image))
        size = np.asarray([width, height])

        def page_map(points):
            mapped = np.c_[points * size, np.ones(len(points))] @ forward.T
            return mapped[:, :2] / mapped[:, 2:] / size, np.ones(len(points), dtype=bool)
        return image, page_map
