"""Reads arrow shards and replaces unusable training pages."""
import io
import logging

from bisect import bisect_right
from collections.abc import Callable
from itertools import accumulate
from multiprocessing import get_context
from typing import Literal, Optional, TypeVar, Union

import pyarrow as pa
from PIL import AvifImagePlugin, Image
from kraken.lib import functional_im_transforms as F_t

try:
    from numpy._core.multiarray import _set_madvise_hugepage
except ImportError:
    from numpy.core.multiarray import _set_madvise_hugepage

logger = logging.getLogger(__name__)
_Sample = TypeVar('_Sample')


def limit_heap_growth() -> None:
    """
    Serves large allocations from mmap so that freed page images return to
    the OS.

    glibc raises its mmap threshold after the first large free, after which
    decoded pages land on the heap and fragment it until loader workers are
    killed for running out of memory. Set before the workers fork.
    """
    import ctypes
    import ctypes.util
    try:
        # M_MMAP_THRESHOLD
        ctypes.CDLL(ctypes.util.find_library('c')).mallopt(-3, 1 << 20)
    except (AttributeError, OSError):
        pass


def page_worker_init_fn(worker_id) -> None:
    """
    Stops numpy from advising transparent huge pages for decoded pages, which
    stalls loader workers in failing memory compaction.
    """
    _set_madvise_hugepage(False)


def normalize_text(text: str,
                   normalization: Optional[str] = None,
                   whitespace: bool = True,
                   reorder: Union[bool, Literal['L', 'R']] = True) -> str:
    if normalization:
        text = F_t.text_normalize(text, normalization=normalization)
    if whitespace:
        text = F_t.text_whitespace_normalize(text)
    if reorder and text:
        text = F_t.text_reorder(text, base_dir=reorder if reorder in ('L', 'R') else None)
    return text


def read_shard(file) -> pa.Table:
    with pa.memory_map(str(file), 'rb') as source:
        table = pa.ipc.open_file(source).read_all()
    if not table.schema.metadata or b'num_lines' not in table.schema.metadata:
        raise ValueError(f'{file} does not contain a valid metadata record.')
    return table


class ArrowPages:
    """Memory-mapped pages and their original shard metadata."""
    def __init__(self, files):
        self.files = tuple(map(str, files))
        self._load()

    def _load(self):
        AvifImagePlugin.DEFAULT_MAX_THREADS = 1
        self.tables = [read_shard(file) for file in self.files]
        if not self.tables:
            raise ValueError('No compiled page shards provided.')
        self._file_offsets = list(accumulate(map(len, self.tables), initial=0))
        self.rows = pa.concat_tables([table.select(['pages']).replace_schema_metadata()
                                      for table in self.tables]).column('pages')

    def __getstate__(self):
        return self.files

    def __setstate__(self, files):
        self.files = files
        self._load()

    def __len__(self):
        return len(self.rows)

    def read(self, index: int) -> tuple[Image.Image, list[dict]] | None:
        try:
            page = self.rows[index].as_py()
            if page is None:
                raise OSError('Missing page record.')
            with Image.open(io.BytesIO(page['im'])) as image:
                lines = [line for line in page['lines'] or () if line is not None]
                return image.convert('RGB'), lines
        except (OSError, Image.DecompressionBombError, pa.ArrowInvalid, UnicodeDecodeError) as error:
            index %= len(self)
            shard = bisect_right(self._file_offsets, index) - 1
            logger.warning('Skipping unreadable page %d in %s (%s).',
                           index - self._file_offsets[shard], self.files[shard], error)
            return None


class TrainingPages:
    """Replace failed samples with another page from the same split."""

    def __init__(self, indices, max_unreadable_pages: int):
        if max_unreadable_pages < 1:
            raise ValueError('max_unreadable_pages must be positive.')
        self.indices = indices
        # Share distinct decode failures across this loader's workers.
        self._unreadable = get_context('spawn').Array('q', [-1] * max_unreadable_pages)

    def sample(self, index: int, source: ArrowPages,
               make_sample: Callable[[int, Image.Image, list[dict]], Optional[_Sample]]) -> _Sample:
        num_pages = len(self.indices)
        if not -num_pages <= index < num_pages:
            raise IndexError(index)
        unreadable = self._unreadable[:]
        for offset in range(num_pages):
            if unreadable[-1] != -1:
                break
            page_index = self.indices[(index + offset) % num_pages]
            if page_index in unreadable:
                continue
            page = source.read(page_index)
            if page is None:
                with self._unreadable.get_lock():
                    unreadable = self._unreadable[:]
                    if page_index not in unreadable and unreadable[-1] == -1:
                        slot = unreadable.index(-1)
                        unreadable[slot] = self._unreadable[slot] = page_index
            elif (sample := make_sample(page_index, *page)) is not None:
                return sample

        if unreadable[-1] != -1:
            raise OSError(f'Training aborted after {len(unreadable)} unreadable pages.')
        raise OSError('No readable pages with usable lines in the training split.')
