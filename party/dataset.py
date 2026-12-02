#
# Copyright 2015 Benjamin Kiessling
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
Dataset compilation and data loading for party recognition models.
"""
import io
import os
import json
import lightning.pytorch as L
import torch
import torch.nn.functional as F
import numpy as np

import tempfile
import pyarrow as pa
import pyarrow.compute as pc

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from pathlib import Path

from typing import (TYPE_CHECKING, Any, Callable, Literal, Optional,
                    Union, Sequence)

from PIL import Image, ImageOps
from functools import partial
from torchvision.transforms import v2
from torch.utils.data import DataLoader, Dataset, IterableDataset, Subset, WeightedRandomSampler, get_worker_info
from torch.distributed import get_rank, get_world_size, is_initialized

from party.configs import PartyRecognitionTrainingDataConfig
from party.geometry import (IMAGE_MEAN, IMAGE_STD, line_boundary, to_bbox,
                            to_curve, valid_bbox, valid_geometry)
from party.page_data import (ArrowPages, TrainingPages, limit_heap_growth,
                             normalize_text, page_worker_init_fn)
from party.tokenizer import OctetTokenizer


if TYPE_CHECKING:
    from os import PathLike
    from party.augmentation import PageAugmenter

__all__ = ['BinnedBaselineDataset', 'ValidationBaselineDataset', 'get_default_transforms', 'collate_null']

import logging

logger = logging.getLogger(__name__)

AVIF_QUALITY = 65
AVIF_SPEED = 8
AVIF_MAX_PIXELS = 16384 ** 2

LINE_STRUCT = pa.struct([('text', pa.string()),
                         ('lang', pa.list_(pa.string())),
                         ('curve', pa.list_(pa.float32())),
                         ('bbox', pa.list_(pa.float32()))])
PAGE_STRUCT = pa.struct([('im', pa.binary()),
                         ('lines', pa.list_(LINE_STRUCT))])
DATASET_SCHEMA = pa.schema([('pages', PAGE_STRUCT)])


def get_default_transforms(image_size: tuple[int, int] = (2560, 1920),
                           dtype=torch.float32):
    return v2.Compose([v2.Resize(image_size),
                       v2.ToImage(),
                       v2.ToDtype(dtype, scale=True),
                       v2.Normalize(mean=list(IMAGE_MEAN), std=list(IMAGE_STD))])


def _load_page_image(path: Union[str, 'PathLike'],
                     declared_size: Optional[tuple[int, int]] = None) -> Image.Image:
    """
    Loads a page image in the orientation its annotation refers to.

    The EXIF orientation is applied unless the XML declares the raw size of an
    image that EXIF would turn by 90 degrees.
    """
    with Image.open(path) as im:
        image = ImageOps.exif_transpose(im)
        if declared_size is not None and image.size != im.size and tuple(declared_size) == im.size:
            image = im
        return image.convert('RGB')


def _encode_page_image(image: Image.Image,
                       max_side: Optional[int] = None,
                       threads: Optional[int] = None) -> bytes:
    """
    Encodes a page as AVIF, downscaled (never upscaled) to fit `max_side` and
    libavif's decoding limit.
    """
    scale = min(1.0, max_side / max(image.size)) if max_side else 1.0
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    if size[0] * size[1] > AVIF_MAX_PIXELS:
        scale = (AVIF_MAX_PIXELS / (image.width * image.height)) ** 0.5
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    if size != image.size:
        image = image.resize(size, Image.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, format='AVIF', quality=AVIF_QUALITY, speed=AVIF_SPEED, **({'max_threads': threads} if threads else {}))
    return buf.getvalue()


def _max_octets_in_line(table: pa.Table,
                        raw_metadata: dict,
                        normalization: Optional[str] = None) -> int:
    """
    Longest tokenized line of a dataset, from its metadata or, for datasets
    compiled without the field or re-normalized at load time, from its
    transcriptions.
    """
    if not normalization and b'max_octets_in_line' in raw_metadata:
        return int.from_bytes(raw_metadata[b'max_octets_in_line'], 'little')
    longest = 0
    # per chunk as combining the column would copy the page images
    for chunk in table.column('pages').chunks:
        lines = pc.list_flatten(chunk.field('lines'))
        texts = lines.field('text').fill_null('')
        if normalization:
            texts = pc.utf8_normalize(texts, form=normalization)
        # BOS, language tokens, octets, EOS
        tokens = pc.add(pc.binary_length(texts),
                        pc.list_value_length(lines.field('lang')).fill_null(0))
        longest = max(longest, (pc.max(tokens).as_py() or 0) + 2)
    return longest


def _dataset_max_seq_len(source: ArrowPages, normalization: Optional[str] = None) -> int:
    return max(_max_octets_in_line(table, table.schema.metadata, normalization) for table in source.tables)


def _language_counts(source: ArrowPages) -> Counter:
    counts = Counter()
    for table in source.tables:
        if b'lang_counts' in table.schema.metadata:
            counts.update(json.loads(table.schema.metadata[b'lang_counts']))
    return counts


def _compile_page(file: Union[str, 'PathLike'],
                  normalization: Optional[str],
                  normalize_whitespace: bool,
                  allow_textless: bool,
                  max_line_tokens: int,
                  max_side: Optional[int],
                  threads: Optional[int]) -> tuple[Optional[bytes], list[dict], int, Optional[str]]:
    """
    Converts a single XML page.

    Coordinates are normalized by the image size declared in the XML. Lines
    outside the page, with degenerate baselines, or longer than
    `max_line_tokens` are dropped. The image is only encoded if the page has
    lines left.

    Returns:
        The encoded image, the lines, the number of dropped lines, and an
        error message if the page could not be read.
    """
    from kraken.lib.xml import XMLPage

    tokenizer = OctetTokenizer()
    try:
        page = XMLPage(file)
        seg = page.to_container()
        lines, dropped = [], 0
        for line in seg.lines:
            text = normalize_text(line.text or '', normalization, normalize_whitespace, reorder=False)
            if not text and not allow_textless:
                continue
            langs = line.language if line.language else ['und']
            try:
                curve = to_curve(line.baseline, page.image_size)
                bbox = to_bbox(line_boundary(line), page.image_size)
            except Exception:
                curve = bbox = None
            if curve is None or bbox is None or len(tokenizer.encode(text, langs=langs)) > max_line_tokens:
                dropped += 1
                continue
            lines.append({'text': text, 'lang': langs, 'curve': curve, 'bbox': bbox})
        if not lines:
            return None, [], dropped, None
        im = _load_page_image(seg.imagename, page.image_size)
        return _encode_page_image(im, max_side, threads), lines, dropped, None
    except Exception as e:
        return None, [], 0, f'{type(e).__name__}: {e}'


class _SerialExecutor:
    """
    In-process stand-in for a ProcessPoolExecutor.
    """
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @staticmethod
    def map(fn, iterable):
        return map(fn, iterable)


def compile(files: Optional[list[Union[str, 'PathLike']]] = None,
            output_file: Union[str, 'PathLike'] = None,
            normalize_whitespace: bool = True,
            normalization: Optional[Literal['NFD', 'NFC', 'NFKD', 'NFKC']] = None,
            max_line_tokens: int = 384,
            max_side: Optional[int] = None,
            allow_textless: bool = False,
            num_workers: int = 1,
            callback: Callable[[int, int], None] = lambda advance, total: None) -> tuple[Counter, Counter]:
    """
    Compiles a collection of XML facsimile files into a binary arrow dataset.

    Page images are stored as AVIF. Pages that can't be read and lines
    outside the page or longer than `max_line_tokens` are skipped.

    Args:
        files: list of XML files
        output_file: destination to write arrow file to
        normalize_whitespace: whether to normalize all whitespace to ' '
        normalization: Unicode normalization to apply to data.
        max_line_tokens: maximum number of tokens per line
        max_side: downscales pages whose longer side exceeds this number of
                  pixels.
        allow_textless: if True, include lines without text
        num_workers: number of pages converted in parallel.
        callback: progress callback

    Returns:
        Line counts per language and the number of skipped pages and lines.
    """
    num_lines = 0
    lang_counts = Counter()
    skipped = Counter()
    # helper variables to enable padding to longest sequence without iterating
    # over set during training.
    max_lines_in_page = 0
    max_octets_in_line = 0
    # code point statistics of fete's kraken codec
    max_codepoints_in_line = 0
    alphabet = Counter()

    tokenizer = OctetTokenizer()
    output_file = Path(output_file)
    # parallel encoders keep to one thread each
    convert = partial(_compile_page,
                      normalization=normalization,
                      normalize_whitespace=normalize_whitespace,
                      allow_textless=allow_textless,
                      max_line_tokens=max_line_tokens,
                      max_side=max_side,
                      threads=1 if num_workers > 1 else None)

    callback(0, len(files))

    with tempfile.TemporaryDirectory(dir=output_file.parent) as tmpdir, \
            (ProcessPoolExecutor(num_workers) if num_workers > 1 else _SerialExecutor()) as executor:
        pages_file = Path(tmpdir) / 'pages.arrow'
        with pa.OSFile(str(pages_file), 'wb') as sink, pa.ipc.new_file(sink, DATASET_SCHEMA) as writer:
            for file, (im_bytes, page_data, dropped, error) in zip(files, executor.map(convert, files)):
                skipped['lines'] += dropped
                if error:
                    logger.warning(f'Skipping {file}: {error}')
                    skipped['pages'] += 1
                elif page_data:
                    writer.write_batch(pa.RecordBatch.from_pylist([{'pages': {'im': im_bytes, 'lines': page_data}}],
                                                                  DATASET_SCHEMA))
                    num_lines += len(page_data)
                    max_lines_in_page = max(len(page_data), max_lines_in_page)
                    for line in page_data:
                        lang_counts.update(line['lang'])
                        alphabet.update(line['text'])
                        num_octets = len(tokenizer.encode(line['text'], langs=line['lang']))
                        max_octets_in_line = max(num_octets, max_octets_in_line)
                        max_codepoints_in_line = max(len(line['text']), max_codepoints_in_line)
                callback(1, len(files))
        if not num_lines:
            raise ValueError('No usable lines found in input files.')
        metadata = {'num_lines': num_lines.to_bytes(4, 'little'),
                    'max_lines_in_page': max_lines_in_page.to_bytes(4, 'little'),
                    'max_octets_in_line': max_octets_in_line.to_bytes(4, 'little'),
                    'max_codepoints_in_line': max_codepoints_in_line.to_bytes(4, 'little'),
                    'lang_counts': json.dumps(dict(lang_counts)).encode('utf-8'),
                    'alphabet': json.dumps(dict(alphabet)).encode('utf-8')}
        # metadata is only known at the end, so the pages are copied once
        final_file = Path(tmpdir) / 'final.arrow'
        with pa.memory_map(str(pages_file), 'rb') as source, pa.OSFile(str(final_file), 'wb') as sink:
            reader = pa.ipc.open_file(source)
            with pa.ipc.new_file(sink, DATASET_SCHEMA.with_metadata(metadata)) as writer:
                for idx in range(reader.num_record_batches):
                    writer.write_batch(reader.get_batch(idx))
        os.replace(final_file, output_file)
    return lang_counts, skipped


def _validation_worker_init_fn(worker_id):
    """ Fix random seeds so that augmentation always produces the same
        results when validating. Temporarily increase the logging level
        for lightning because otherwise it will display a message
        at info level about the seed being changed. """
    from lightning.pytorch import seed_everything
    page_worker_init_fn(worker_id)
    seed_everything(42)


def collate_null(batch):
    return batch[0]


def collate_sequences(im, page_data, max_seq_len: int, index: int):
    """
    Sorts and pads image data.
    """
    if isinstance(page_data[0][0], str):
        labels = [x for x, _, _ in page_data]
    else:
        labels = torch.stack([F.pad(x, pad=(0, max_seq_len-len(x)), value=-100) for x, _, _ in page_data]).long()
    curves = None
    boxes = None
    if page_data[0][1] is not None:
        curves = torch.stack([x for _, x, _ in page_data])
    if page_data[0][2] is not None:
        boxes = torch.stack([x for _, _, x in page_data])
    return {'image': im,
            'tokens': labels,
            'curves': curves,
            'boxes': boxes,
            'index': index}


class BinnedBaselineDataset(Dataset):
    """
    Dataset for training a line recognition model from baseline data.

    Images are binned, i.e. a sample return `batch_size` lines sampled with
    replacement from a single page at index `n` of the dataset. As lines are
    sampled with replacement it is not useful to set batch sizes above the
    average number of lines contained on a page.

    The length of the dataset is the number of pages contained in the source
    files. A property `num_batches` contains the number of random samples
    required to roughly sample each line once over an epoch (under the
    assumption that each page contains the same number of lines).

    Args:
        prompt_mode: Select line prompt sampling mode: `boxes` for bbox-only,
                     `curves` for curves-only, and `both` for randomly
                     switching between the two.
        augmentation: Enables augmentation.
        batch_size: Maximum size of a batch. All samples from a batch will
                    come from a single page.
        image_size: (height, width) of pages during augmentation.
        max_unreadable_pages: Distinct decode failures allowed before training aborts.
    """
    im_mode = 'RGB'

    def __init__(self,
                 files: Sequence[Union[str, 'PathLike']],
                 im_transforms: Callable[[Any], torch.Tensor] = None,
                 augmentation: Optional['PageAugmenter'] = None,
                 prompt_mode: Literal['boxes', 'curves', 'both'] = 'both',
                 batch_size: int = 32,
                 image_size: tuple[int, int] = (2560, 1920),
                 normalization: Optional[str] = None,
                 normalize_whitespace: bool = True,
                 *,
                 max_unreadable_pages: int = 10) -> None:
        super().__init__()
        self.files = files
        self.prompt_mode = prompt_mode
        self.transforms = im_transforms
        self.aug = augmentation
        self.image_size = image_size
        self.batch_size = batch_size
        self.normalization = normalization
        self.normalize_whitespace = normalize_whitespace
        self.tokenizer = OctetTokenizer()
        self.source = ArrowPages(files)
        self.max_seq_len = _dataset_max_seq_len(self.source, normalization)
        self._len = sum(int.from_bytes(table.schema.metadata[b'num_lines'], 'little') for table in self.source.tables)
        self.lang_counts = _language_counts(self.source)
        self._training_pages = TrainingPages(range(len(self)), max_unreadable_pages)

    def __getitem__(self, index: int) -> dict:
        return self._training_pages.sample(index, self.source, self._page_sample)

    def _page_sample(self, index: int, im: Image.Image, page_lines: list[dict]) -> Optional[dict]:
        if self.prompt_mode == 'both':
            modes = ('boxes', 'curves') if np.random.default_rng().random() < 0.5 else ('curves', 'boxes')
        else:
            modes = (self.prompt_mode,)

        for mode in modes:
            return_boxes = mode == 'boxes'
            geometry = 'bbox' if return_boxes else 'curve'
            valid = valid_bbox if return_boxes else valid_geometry
            page_data = [line for line in page_lines if valid(line[geometry])]
            if page_data:
                break
        else:
            return None

        if self.aug is not None:
            other = 'curve' if return_boxes else 'bbox'
            aug_lines = [dict(line, **{other: None}) for line in page_data]
            aug_im = im.resize(self.image_size[::-1], Image.BILINEAR)
            aug_im, aug_lines = self.aug(aug_im, aug_lines)
            aug_lines = [line for line in aug_lines if valid(line[geometry])]
            if aug_lines:
                im, page_data = aug_im, aug_lines
            else:
                logger.debug(f'Augmentation removed all lines on page {index}; using unaugmented sample.')

        lines = []
        for line in page_data:
            text = normalize_text(line['text'] or '', self.normalization, self.normalize_whitespace, reorder=False)
            tokens = torch.tensor(self.tokenizer.encode(text, langs=line['lang']), dtype=torch.int32)
            prompt = torch.tensor(line[geometry]).view(4, 2)
            lines.append((tokens, None, prompt) if return_boxes else (tokens, prompt, None))
        im = self.transforms(im)
        # Keep the output size fixed at batch_size (torch.compile
        # requires a static batch dim) while maximising unique line
        # coverage per page. Use without-replacement whenever the page
        # has at least batch_size lines; for the short-page edge case
        # take every line once and only pad the overflow with replacement.
        n_lines = len(lines)
        if self.batch_size <= n_lines:
            indices = np.random.choice(n_lines, self.batch_size, replace=False)
        else:
            indices = np.concatenate([
                np.random.permutation(n_lines),
                np.random.choice(n_lines, self.batch_size - n_lines, replace=True),
            ])
        sample = [lines[i] for i in indices]

        return collate_sequences(im.unsqueeze(0), sample, self.max_seq_len, index)

    def __len__(self) -> int:
        return len(self.source)

    @property
    def num_batches(self):
        """
        Number of batches in the dataset.
        """
        return self._len // self.batch_size


def _eval_page_sample(source: ArrowPages,
                      idx: int,
                      transforms: Callable[[Any], torch.Tensor],
                      prompt_mode: Literal['boxes', 'curves', 'both'],
                      normalization: Optional[str],
                      normalize_whitespace: bool) -> Optional[dict]:
    page = source.read(idx)
    if page is None:
        return None
    im, page_data = page
    use_curves = prompt_mode in ('curves', 'both')
    use_boxes = prompt_mode in ('boxes', 'both')
    page_data = [line for line in page_data
                 if (not use_curves or valid_geometry(line['curve']))
                 and (not use_boxes or valid_geometry(line['bbox']))]
    if not page_data:
        return None
    im = transforms(im).unsqueeze(0)
    curves = torch.stack([torch.tensor(line['curve']).view(4, 2) for line in page_data]) if use_curves else None
    boxes = torch.stack([torch.tensor(line['bbox']).view(4, 2) for line in page_data]) if use_boxes else None
    return {'image': im,
            'curves': curves,
            'boxes': boxes,
            'texts': [normalize_text(line['text'] or '', normalization, normalize_whitespace, reorder=False)
                      for line in page_data],
            'languages': [line['lang'] for line in page_data]}


class ValidationBaselineDataset(IterableDataset):
    """
    Dataset for validation by generation, yielding one page with all its
    lines at a time.

    Args:
        im_transforms: Function taking an PIL.Image and returning a tensor
                       suitable for forward passes.
        prompt_mode: Line prompts to validate with: `boxes`, `curves`, or
                     `both` for validating each line with either.
    """
    def __init__(self,
                 files: Sequence[Union[str, 'PathLike']],
                 im_transforms: Callable[[Any], torch.Tensor] = None,
                 prompt_mode: Literal['boxes', 'curves', 'both'] = 'both',
                 normalization: Optional[str] = None,
                 normalize_whitespace: bool = True) -> None:
        super().__init__()
        self.files = files
        self.transforms = im_transforms
        self.prompt_mode = prompt_mode
        self.normalization = normalization
        self.normalize_whitespace = normalize_whitespace
        self.source = ArrowPages(files)
        self.max_seq_len = _dataset_max_seq_len(self.source, normalization)
        self.lang_counts = _language_counts(self.source)

    def __iter__(self):
        device_rank, world_size = (get_rank(), get_world_size()) if is_initialized() else (0, 1)
        worker_info = get_worker_info()
        worker_rank, num_workers = (worker_info.id, worker_info.num_workers) if worker_info else (0, 1)
        num_replicas = num_workers * world_size
        replica_rank = worker_rank * world_size + device_rank

        for idx in range(replica_rank, len(self.source), num_replicas):
            sample = _eval_page_sample(self.source, idx, self.transforms, self.prompt_mode,
                                       self.normalization, self.normalize_whitespace)
            if sample is not None:
                yield sample


class TestBaselineDataset(Dataset):
    """
    Dataset for testing page recognition, yielding one transformed page with
    all its valid lines at a time.
    """
    def __init__(self,
                 files: Sequence[Union[str, 'PathLike']],
                 im_transforms: Callable[[Any], torch.Tensor] = None,
                 prompt_mode: Literal['boxes', 'curves'] = 'curves',
                 normalization: Optional[str] = None,
                 normalize_whitespace: bool = True) -> None:
        super().__init__()
        self.files = files
        self.transforms = im_transforms or get_default_transforms()
        self.prompt_mode = prompt_mode
        self.normalization = normalization
        self.normalize_whitespace = normalize_whitespace
        self.source = ArrowPages(files)
        self.max_seq_len = _dataset_max_seq_len(self.source, normalization)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index: int) -> Optional[dict]:
        return _eval_page_sample(self.source, index, self.transforms, self.prompt_mode,
                                 self.normalization, self.normalize_whitespace)


class PartyTextLineDataModule(L.LightningDataModule):
    """Party loaders with a per-loader limit on unreadable training pages."""

    def __init__(self, data_config: PartyRecognitionTrainingDataConfig, *, max_unreadable_pages: int = 10):
        super().__init__()

        self.save_hyperparameters()
        self.hparams.data_config.val_batch_size = data_config.batch_size if not data_config.val_batch_size else data_config.val_batch_size

        if not (data_config.training_data and data_config.evaluation_data) and not data_config.test_data:
            raise ValueError('Invalid specification of training/evaluation/test data.')

        self._build_fit_sets = bool(data_config.training_data and data_config.evaluation_data)
        self._build_test_set = bool(data_config.test_data)

        limit_heap_growth()

        # Eagerly build fit datasets so callers can inspect language statistics
        # before training; test set is built lazily in setup('test') to avoid
        # loading test data during fit.
        if self._build_fit_sets:
            self._init_fit_sets()

    def _init_fit_sets(self):
        data_config = self.hparams.data_config
        train_transforms = get_default_transforms(image_size=data_config.image_size)
        eval_transforms = get_default_transforms(image_size=data_config.image_size)
        augmentation = None
        if data_config.augment:
            from party.augmentation import PageAugmenter
            augmentation = PageAugmenter()

        train_set = BinnedBaselineDataset(data_config.training_data,
                                          im_transforms=train_transforms,
                                          augmentation=augmentation,
                                          prompt_mode=data_config.prompt_mode,
                                          batch_size=data_config.batch_size,
                                          image_size=data_config.image_size,
                                          normalization=data_config.normalization,
                                          normalize_whitespace=data_config.normalize_whitespace,
                                          max_unreadable_pages=self.hparams.max_unreadable_pages)
        self.val_set = ValidationBaselineDataset(data_config.evaluation_data,
                                                 im_transforms=eval_transforms,
                                                 prompt_mode=data_config.prompt_mode,
                                                 normalization=data_config.normalization,
                                                 normalize_whitespace=data_config.normalize_whitespace)
        if len(train_set) == 0:
            raise ValueError('No valid training data provided. Please add some.')
        if self.val_set.max_seq_len == 0:
            raise ValueError('No valid validation data provided. Please add some.')
        train_set.max_seq_len = max(train_set.max_seq_len, self.val_set.max_seq_len)
        self.val_set.max_seq_len = train_set.max_seq_len
        # a subset as in kraken's data modules
        self.train_set = Subset(train_set, range(len(train_set)))
        logger.info('Training set language statistics:')
        for lang, count in sorted(train_set.lang_counts.items(), key=lambda x: -x[1]):
            logger.info(f'  {lang}: {count}')
        logger.info('Validation set language statistics:')
        for lang, count in sorted(self.val_set.lang_counts.items(), key=lambda x: -x[1]):
            logger.info(f'  {lang}: {count}')

    def setup(self, stage: Optional[str] = None):
        limit_heap_growth()
        if stage == 'test' and self._build_test_set and not hasattr(self, 'test_set'):
            data_config = self.hparams.data_config
            prompt_mode = data_config.prompt_mode if data_config.prompt_mode in ('curves', 'boxes') else 'curves'
            self.test_set = TestBaselineDataset(files=data_config.test_data,
                                                im_transforms=get_default_transforms(image_size=data_config.image_size),
                                                prompt_mode=prompt_mode,
                                                normalization=data_config.normalization,
                                                normalize_whitespace=data_config.normalize_whitespace)
            if len(self.test_set) == 0:
                raise ValueError('No valid test data provided. Please add some.')

    def train_dataloader(self):
        # not a RandomSampler, which Lightning replaces by a DistributedSampler
        # over the pages; it shards these draws over the processes instead.
        sampler = WeightedRandomSampler(torch.ones(len(self.train_set)),
                                        num_samples=self.train_set.dataset.num_batches,
                                        replacement=True)
        dataloader_kwargs = {'num_workers': self.hparams.data_config.num_workers,
                             'batch_size': 1,
                             'sampler': sampler,
                             'pin_memory': torch.cuda.is_available(),
                             'shuffle': False,
                             'collate_fn': collate_null,
                             'worker_init_fn': page_worker_init_fn}

        if self.hparams.data_config.num_workers > 0:
            dataloader_kwargs['prefetch_factor'] = 1

        return DataLoader(self.train_set, **dataloader_kwargs)

    def val_dataloader(self):
        return DataLoader(self.val_set,
                          shuffle=False,
                          batch_size=1,
                          num_workers=self.hparams.data_config.num_workers,
                          pin_memory=torch.cuda.is_available(),
                          collate_fn=collate_null,
                          worker_init_fn=_validation_worker_init_fn)

    def test_dataloader(self):
        return DataLoader(self.test_set,
                          shuffle=False,
                          batch_size=1,
                          num_workers=self.hparams.data_config.num_workers,
                          pin_memory=torch.cuda.is_available(),
                          collate_fn=collate_null,
                          worker_init_fn=page_worker_init_fn)
