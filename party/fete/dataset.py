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
fête dataset
"""
import torch
import numpy as np
import pyarrow.compute as pc
import lightning as L
import torch.nn.functional as F

from PIL import Image
from functools import partial
from dataclasses import dataclass, replace
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Literal, Optional, Union
from torch.distributed import broadcast_object_list, is_initialized
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from party.augmentation import PageAugmenter
from party.page_data import (ArrowPages, TrainingPages, limit_heap_growth,
                             normalize_text, page_worker_init_fn, read_shard)
from party.fete.geometry import (IMAGE_MEAN, MIN_RELATIVE_SCALE, fit_page, fit_scale, line_height,
                                 loosen_prompt, make_prompt)

if TYPE_CHECKING:
    from os import PathLike
    from kraken.lib.codec import PytorchCodec
    from party.configs import FeteRecognitionTrainingDataConfig

__all__ = ['PageSample', 'PageBatch', 'PageDataset', 'FeteRecognitionDataModule', 'collate_pages']


@dataclass
class PageSample:
    """One page and its line prompts, labels, and transcriptions."""

    image: torch.Tensor
    size: torch.Tensor
    points: torch.Tensor
    bounds: torch.Tensor
    kinds: torch.Tensor
    targets: torch.Tensor
    target_lengths: torch.Tensor
    decoder_targets: torch.Tensor
    decoder_lengths: torch.Tensor
    line_mask: torch.Tensor
    texts: list[str]
    languages: list[list[str]]


@dataclass
class PageBatch:
    """Padded page images with line data concatenated in page order."""

    images: torch.Tensor
    sizes: torch.Tensor
    points: torch.Tensor
    bounds: torch.Tensor
    kinds: torch.Tensor
    page_indices: torch.Tensor
    targets: torch.Tensor
    target_lengths: torch.Tensor
    decoder_targets: torch.Tensor
    decoder_lengths: torch.Tensor
    line_mask: torch.Tensor
    texts: list[str]
    languages: list[list[str]]

    def pin_memory(self) -> 'PageBatch':
        """Pin the tensors when requested by the DataLoader."""
        tensors = {name: value.pin_memory() for name, value in vars(self).items() if isinstance(value, torch.Tensor)}
        return replace(self, **tensors)


def _file_alphabet(file, transform):
    pages = read_shard(file).column('pages')
    texts = set()
    # per chunk as combining the column would copy the page images
    for chunk in pages.chunks:
        texts.update(pc.unique(pc.list_flatten(chunk.field('lines')).field('text')).to_pylist())
    alphabet = set()
    for text in texts:
        alphabet.update(transform(text or ''))
    return alphabet


class PageDataset(Dataset):
    """
    Dataset over pages from one or more compiled Arrow shards.

    Once a codec is attached via :meth:`encode`, lines are converted to label
    sequences and lines exceeding the reader's capacity are dropped. When
    language tokens are configured, decoder targets are prefixed with each
    line's language tokens while CTC targets contain only character labels.
    Pages with no usable lines return ``None``.

    Pages are scaled to fit ``image_size`` ``(height, width)`` while keeping
    aspect ratio and mirror-padded to a multiple of the encoder stride. With
    ``random_scale=True`` (training), pages are randomly scaled between 2/3
    and 1.0 of the fit scale and padded to ``image_size`` so every batch has
    a fixed tensor shape.

    Args:
        files: Compiled Arrow dataset paths or an existing :class:`ArrowPages`.
        image_size: ``(height, width)`` canvas.
        anchors: Number of prompt points sampled per line.
        lines_per_page: Number of lines sampled per page, or ``None`` for all.
        prompt_mode: ``'curves'``, ``'boxes'``, ``'both'`` (random per line),
                     or ``None`` (prefer curves when available).
        prompt_loosening: Randomly perturb 75% of prompts during training.
        augmenter: Optional page-level augmenter applied at training scale.
        normalization: Unicode normalization form for transcriptions.
        whitespace: Normalize all whitespace to ASCII spaces.
        reorder: Apply BiDi reordering to display order, or force base
                 direction ``'L'`` / ``'R'``.
        random_scale: Randomly scale pages and pad them to ``image_size``.
    """
    im_mode = 'RGB'
    transforms = None

    def __init__(self,
                 files: Union[list[Union[str, 'PathLike']], ArrowPages],
                 image_size: tuple[int, int] = (2560, 1920),
                 anchors: int = 32,
                 lines_per_page: Optional[int] = None,
                 prompt_mode: Optional[Literal['curves', 'boxes', 'both']] = None,
                 prompt_loosening: bool = False,
                 augmenter: Optional[PageAugmenter] = None,
                 normalization: Optional[str] = None,
                 whitespace: bool = True,
                 reorder: Union[bool, Literal['L', 'R']] = True,
                 random_scale: bool = False):
        self.source = files if isinstance(files, ArrowPages) else ArrowPages(files)
        self.image_size, self.anchors = tuple(image_size), anchors
        self.lines_per_page, self.prompt_mode = lines_per_page, prompt_mode
        self.prompt_loosening, self.augmenter, self.random_scale = prompt_loosening, augmenter, random_scale
        self.normalization, self.whitespace, self.reorder = normalization, whitespace, reorder
        self.codec, self.frames, self.max_length, self.language_tokens = None, None, None, {}
        if not len(self):
            raise ValueError('Empty page dataset.')

    def __len__(self) -> int:
        return len(self.source)

    def line_counts(self) -> torch.Tensor:
        """Return the number of lines per page without decoding images."""
        lines = pc.struct_field(self.source.rows, 'lines')
        return torch.from_numpy(pc.list_value_length(lines).fill_null(0).to_numpy().astype(np.int64))

    def text(self, line: dict) -> str:
        return normalize_text(line['text'] or '', self.normalization, self.whitespace, self.reorder)

    def alphabet(self, num_workers: int = 1) -> set[str]:
        """Return the set of code points across all normalized transcriptions."""
        work = partial(_file_alphabet, transform=partial(normalize_text,
                                                         normalization=self.normalization,
                                                         whitespace=self.whitespace,
                                                         reorder=self.reorder))
        files = self.source.files
        if num_workers > 1 and len(files) > 1:
            with ProcessPoolExecutor(min(num_workers, len(files))) as executor:
                return set().union(*executor.map(work, files))
        return set().union(*map(work, files))

    def encode(self,
               codec: 'PytorchCodec',
               frames: Optional[int] = None,
               max_length: Optional[int] = None,
               language_tokens: Optional[dict[str, int]] = None):
        """
        Attach a codec, reader length limits (CTC frames and max decoder
        sequence length), and optional ISO 639-3 language token IDs.
        """
        self.codec, self.frames, self.max_length = codec, frames, max_length
        self.language_tokens = dict(language_tokens or {})

    def _labels(self, text):
        return self.codec.encode(text).long() if self.codec is not None and text else torch.zeros(0, dtype=torch.long)

    def _language_labels(self, line):
        tokens = self.language_tokens
        if not tokens:
            return torch.zeros(0, dtype=torch.long)
        return torch.tensor([tokens.get(code, tokens['und']) for code in line.get('lang') or ()],
                            dtype=torch.long)

    def _fits(self, labels, languages=0):
        if self.codec is None:
            return True
        if not len(labels):
            return False
        repeats = int((labels[1:] == labels[:-1]).sum())
        return ((self.frames is None or len(labels) + repeats <= self.frames) and
                (self.max_length is None or languages + len(labels) < self.max_length))

    def _prompts(self, line, size):
        """Build the valid prompts for a line on a (width, height) page."""
        candidates = ('curves', 'boxes') if self.prompt_mode in (None, 'both') else (self.prompt_mode,)
        prompts = []
        for mode in candidates:
            try:
                prompts.append(make_prompt(line, self.anchors, mode, size))
            except ValueError:
                continue
        return prompts

    def __getitem__(self, index: int) -> Optional[PageSample]:
        page = self.source.read(index)
        return self._page_sample(index, *page) if page is not None else None

    def _page_sample(self, _index: int, im: Image.Image, page_lines: list[dict]) -> Optional[PageSample]:
        if not page_lines:
            return None
        scale = fit_scale(im.size, self.image_size)
        if self.random_scale:
            scale *= MIN_RELATIVE_SCALE ** float(torch.rand(()))
        if self.augmenter is not None:
            # augmented at the page's training size
            im = im.resize((max(1, min(round(im.width * scale), self.image_size[1])),
                            max(1, min(round(im.height * scale), self.image_size[0]))), Image.BILINEAR)
            im, page_lines = self.augmenter(im, page_lines)
            scale = 1.0
        image, (page_height, page_width) = fit_page(im, self.image_size, scale,
                                                    self.image_size if self.random_scale else None)
        size = (page_width, page_height)
        candidates = ([page_lines[i] for i in torch.randperm(len(page_lines)).tolist()]
                      if self.lines_per_page and len(page_lines) > self.lines_per_page else page_lines)
        lines = []
        for line in candidates:
            if not (prompts := self._prompts(line, size)):
                continue
            text = self.text(line)
            labels, languages = self._labels(text), self._language_labels(line)
            if self._fits(labels, len(languages)):
                lines.append(dict(line, prompts=prompts, text=text, labels=labels,
                                  decoder_labels=torch.cat([languages, labels])))
                if self.lines_per_page and len(lines) == self.lines_per_page:
                    break
        if not lines:
            return None
        mask = [1.] * len(lines)
        if self.lines_per_page and len(lines) < self.lines_per_page:
            # static shapes: real lines are repeated without loss weight
            fill = torch.randint(len(lines), (self.lines_per_page - len(lines),)).tolist()
            lines = lines + [lines[i] for i in fill]
            mask = mask + [0.] * len(fill)
        points, bounds, kinds = [], [], []
        for line in lines:
            prompts = line['prompts']
            choice = int(torch.rand(()) < 0.5) if self.prompt_mode == 'both' and len(prompts) > 1 else 0
            p, b, k = prompts[choice]
            if self.prompt_loosening and torch.rand(()) < 0.75:
                p, b = loosen_prompt(p, b, k, line_height(line, size, p, b), size,
                                     np.random.default_rng(int(torch.randint(1 << 31, ()))))
            points.append(p)
            bounds.append(b)
            kinds.append(k)
        labels, decoder_labels = [line['labels'] for line in lines], [line['decoder_labels'] for line in lines]
        return PageSample(image=image,
                          size=torch.tensor([page_height, page_width]),
                          points=torch.stack(points),
                          bounds=torch.stack(bounds),
                          kinds=torch.tensor(kinds),
                          targets=self._pad(labels),
                          target_lengths=torch.tensor([len(x) for x in labels]),
                          decoder_targets=self._pad(decoder_labels),
                          decoder_lengths=torch.tensor([len(x) for x in decoder_labels]),
                          line_mask=torch.tensor(mask),
                          texts=[line['text'] for line in lines],
                          languages=[list(line.get('lang') or ()) for line in lines])

    def _pad(self, labels):
        # padded to the decoder's label budget for static training shapes
        width = self.max_length - 1 if self.max_length else max(map(len, labels))
        padded = torch.zeros((len(labels), width), dtype=torch.long)
        for row, label in zip(padded, labels):
            row[:len(label)] = label
        return padded


def stack_pages(images: list[torch.Tensor]) -> torch.Tensor:
    """
    Pad ``(3, H, W)`` page tensors on the bottom and right with the ImageNet
    mean and stack them into a batch.
    """
    height, width = max(x.shape[1] for x in images), max(x.shape[2] for x in images)
    if all(x.shape[1:] == (height, width) for x in images):
        return torch.stack(images)
    fill = torch.tensor([round(255 * m) for m in IMAGE_MEAN], dtype=images[0].dtype).view(3, 1, 1)
    batch = fill.expand(len(images), 3, height, width).clone()
    for page, image in zip(batch, images):
        page[:, :image.shape[1], :image.shape[2]] = image
    return batch


def collate_pages(batch: list[Optional[PageSample]]) -> Optional[PageBatch]:
    pages = [page for page in batch if page is not None]
    if not pages:
        return None

    def padded(targets: list[torch.Tensor]) -> torch.Tensor:
        width = max(target.shape[1] for target in targets)
        return torch.cat([F.pad(target, (0, width - target.shape[1])) for target in targets])

    return PageBatch(images=stack_pages([page.image for page in pages]),
                     sizes=torch.stack([page.size for page in pages]),
                     points=torch.cat([page.points for page in pages]),
                     bounds=torch.cat([page.bounds for page in pages]),
                     kinds=torch.cat([page.kinds for page in pages]),
                     page_indices=torch.cat([torch.full((len(page.texts),), i, dtype=torch.long)
                                             for i, page in enumerate(pages)]),
                     targets=padded([page.targets for page in pages]),
                     target_lengths=torch.cat([page.target_lengths for page in pages]),
                     decoder_targets=padded([page.decoder_targets for page in pages]),
                     decoder_lengths=torch.cat([page.decoder_lengths for page in pages]),
                     line_mask=torch.cat([page.line_mask for page in pages]),
                     texts=[text for page in pages for text in page.texts],
                     languages=[codes for page in pages for codes in page.languages])


class _TrainingSubset(Subset):
    """Replaces unusable pages using only indices in the training split."""

    def __init__(self, dataset: PageDataset, indices, max_unreadable_pages: int):
        super().__init__(dataset, indices)
        self._training_pages = TrainingPages(indices, max_unreadable_pages)

    def __getitem__(self, index: int) -> PageSample:
        return self._training_pages.sample(index, self.dataset.source, self.dataset._page_sample)

    def __getitems__(self, indices: list[int]) -> list[PageSample]:
        return [self[index] for index in indices]


class FeteRecognitionDataModule(L.LightningDataModule):
    """
    LightningDataModule for fete page recognition datasets.

    If ``evaluation_data`` is not provided, ``training_data`` is split using
    ``partition``. ``max_unreadable_pages`` sets how many distinct unreadable
    training pages are tolerated across workers before aborting.
    """
    def __init__(self, data_config: 'FeteRecognitionTrainingDataConfig', *, max_unreadable_pages: int = 10):
        super().__init__()
        self.save_hyperparameters()

    def _dataset(self, files, **kwargs) -> PageDataset:
        cfg = self.hparams.data_config
        return PageDataset(files,
                           image_size=cfg.image_size,
                           normalization=cfg.normalization,
                           whitespace=cfg.normalize_whitespace,
                           reorder=cfg.bidi_reordering,
                           **kwargs)

    def setup(self, stage=None):
        cfg = self.hparams.data_config
        limit_heap_growth()
        if stage == 'validate' and cfg.evaluation_data and not hasattr(self, 'val_set'):
            val = self._dataset(cfg.evaluation_data, prompt_mode=cfg.prompt_mode)
            self.val_set = Subset(val, range(len(val)))
        elif stage in (None, 'fit', 'validate') and not hasattr(self, 'train_set'):
            train = self._dataset(cfg.training_data,
                                  lines_per_page=cfg.lines_per_page,
                                  prompt_mode=cfg.prompt_mode,
                                  prompt_loosening=cfg.prompt_loosening,
                                  augmenter=PageAugmenter() if cfg.augment else None,
                                  random_scale=True)
            if cfg.evaluation_data:
                training_indices = range(len(train))
                val = self._dataset(cfg.evaluation_data, prompt_mode=cfg.prompt_mode)
                self.val_set = Subset(val, range(len(val)))
            else:
                order = torch.randperm(len(train)).tolist()
                if is_initialized():
                    shared = [order]
                    broadcast_object_list(shared, src=0)
                    order = shared[0]
                split = max(1, min(len(train) - 1, int(len(train) * cfg.partition)))
                training_indices = order[:split]
                val = self._dataset(train.source, prompt_mode=cfg.prompt_mode)
                self.val_set = Subset(val, order[split:])
            self.train_set = _TrainingSubset(train, training_indices, self.hparams.max_unreadable_pages)
        if stage == 'test':
            prompt_mode = cfg.prompt_mode if cfg.prompt_mode != 'both' else None
            test = self._dataset(cfg.test_data, prompt_mode=prompt_mode)
            self.test_set = Subset(test, range(len(test)))

    def _loader(self, dataset, batch_size, shuffle, sampler=None):
        cfg = self.hparams.data_config
        num_workers = cfg.num_workers
        # training drops the last partial batch to keep shapes static
        return DataLoader(dataset,
                          batch_size=batch_size,
                          shuffle=shuffle and sampler is None,
                          sampler=sampler,
                          num_workers=num_workers,
                          persistent_workers=num_workers > 0,
                          collate_fn=collate_pages,
                          drop_last=shuffle,
                          pin_memory=torch.cuda.is_available(),
                          worker_init_fn=page_worker_init_fn,
                          prefetch_factor=cfg.prefetch_factor if num_workers > 0 else None)

    def train_dataloader(self):
        cfg, sampler = self.hparams.data_config, None
        if cfg.page_sampling == 'coverage':
            # as many draws per epoch as pages; Lightning shards them over the processes
            counts = self.train_set.dataset.line_counts()[self.train_set.indices].double()
            sampler = WeightedRandomSampler((counts / cfg.lines_per_page).clamp(min=1), len(self.train_set),
                                            replacement=True)
        return self._loader(self.train_set, cfg.batch_size, True, sampler)

    def val_dataloader(self):
        return self._loader(self.val_set, 1, False)

    def test_dataloader(self):
        return self._loader(self.test_set, 1, False)
