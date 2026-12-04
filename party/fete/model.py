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
Fete page recognition model and Lightning training module.
"""
import logging
import math
import torch

from collections.abc import Generator
from copy import deepcopy
from itertools import groupby
from typing import TYPE_CHECKING, Any, Optional, Iterable

from torch import nn
from torch.nn import functional as F
from torchmetrics.text import CharErrorRate, WordErrorRate

from kraken.lib.codec import PytorchCodec
from kraken.lib.ctc_decoder import greedy_decoder
from kraken.models import RecognitionBaseModel
from kraken.train.base import KrakenTrainerModule

from party.configs import (FeteRecognitionInferenceConfig, FeteRecognitionTrainingConfig,
                           FeteRecognitionTrainingDataConfig)
from party.fete.dataset import FeteRecognitionDataModule, PageBatch
from party.fete.geometry import fit_page, line_geometry, make_prompt
from party.fete.network import PageRecognizer, Reading
from party.geometry import make_ocr_record
from party.optim import configure_recognition_optimizers
from party.page_data import normalize_text
from party.recognition_metrics import RecognitionTestScorer
from party.tokenizer import ISO_TO_IDX

if TYPE_CHECKING:
    from PIL import Image
    from kraken.configs import Config
    from kraken.containers import Segmentation, ocr_record

logger = logging.getLogger(__name__)

__all__ = ['FeteModel', 'FeteRecognitionModel']

# language code of lines in unknown or untrained languages
UNDETERMINED = 'und'


def guard_ar_lines(ar_lines, ctc_lines):
    """Fall back to CTC decoding when an autoregressive line exceeds 2 * len(ctc) + 10."""
    return [ctc if len(ar) > 2 * len(ctc) + 10 else ar for ar, ctc in zip(ar_lines, ctc_lines)]


class FeteModel(nn.Module, RecognitionBaseModel):
    """
    Fete page recognition model.

    Pages are scaled to fit ``image_size`` ``(height, width)`` while preserving
    aspect ratio. Transcriptions use a kraken codec (one label per code point
    by default) and are emitted in the text order used during training.

    Args:
        codec: Codec mapping ``grapheme -> list[int]``.
        image_size: ``(height, width)`` canvas that pages are scaled to fit.
        languages: ISO 639-3 codes for the decoder's language tokens (must
                   include ``'und'`` when non-empty).
        pretrained: Load pretrained encoder and decoder weights.
    """
    model_type = ['recognition']
    inference_config_cls = FeteRecognitionInferenceConfig
    _kraken_min_version = '7.3.0'

    def __init__(self, **kwargs):
        super().__init__()
        kwargs.pop('model_type', None)
        # Older metadata may contain a variant; fete has a fixed architecture.
        kwargs.pop('model_variant', None)
        # Head selection is an inference setting.
        kwargs.pop('decoder_head', None)
        kwargs.pop('decoder', None)
        pretrained = kwargs.pop('pretrained', False)

        self.user_metadata: dict[str, Any] = {'accuracy': [],
                                              'metrics': [],
                                              'image_size': [2560, 1920],
                                              'languages': [],
                                              'normalization': None,
                                              'normalize_whitespace': True,
                                              'bidi_reordering': True}
        self.user_metadata.update(kwargs)
        self.user_metadata['image_size'] = list(self.user_metadata['image_size'])

        languages = self.user_metadata['languages']
        if languages and UNDETERMINED not in languages:
            raise ValueError(f'Language tokens must include {UNDETERMINED!r}.')
        if self.user_metadata.get('codec') is None:
            raise ValueError('A codec is required to build a fete model.')
        self.codec = PytorchCodec(self.user_metadata['codec'])
        self.nn = PageRecognizer(num_classes=self.codec.max_label + 1,
                                 languages=len(languages),
                                 pretrained=pretrained)

    @property
    def num_classes(self) -> int:
        return self.nn.num_classes

    @property
    def language_tokens(self) -> dict[str, int]:
        """Map ISO 639-3 language codes to decoder token IDs."""
        return {code: self.nn.num_classes + i for i, code in enumerate(self.user_metadata['languages'])}

    def language_prompts(self, languages: Optional[list[Optional[list[str]]]]) -> Optional[list[list[int]]]:
        """
        Convert per-line ISO 639-3 language lists to decoder prompt token IDs.

        Unknown language codes map to ``'und'``; ``None`` disables language
        prompting so the decoder predicts languages itself.
        """
        tokens = self.language_tokens
        if not tokens or languages is None:
            return None
        return [[tokens.get(code, tokens[UNDETERMINED]) for code in codes or ()] for codes in languages]

    def forward(self, images, points, bounds, kinds, page_indices, grouped=False, sizes=None) -> Reading:
        return self.nn(images, points, bounds, kinds, page_indices, grouped, sizes)

    def page_image(self, im: 'Image.Image') -> tuple[torch.Tensor, tuple[int, int]]:
        """
        Scale and pad ``im`` into a uint8 ``(3, H, W)`` tensor and return it
        with its unpadded ``(height, width)``.
        """
        return fit_page(im, tuple(self.user_metadata['image_size']))

    def add_codec(self, codec: PytorchCodec) -> None:
        """Set the model codec and update ``user_metadata['codec']``."""
        self.codec = codec
        self.user_metadata['codec'] = codec.c2l

    def resize_output(self, output_size: int, del_indices: Optional[Iterable[int]] = None) -> None:
        """
        Resize the CTC head and decoder token table to ``output_size`` codec
        labels, preserving weights for retained labels.

        New token embeddings are initialized to random unit vectors scaled to
        the mean norm of existing codec embeddings. Language and start tokens
        remain at the end of the table.
        """
        del_indices = set(del_indices or [])
        old = self.num_classes
        fc = self.nn.head.fc
        keep = torch.tensor([i for i in range(old) if i not in del_indices], device=fc.weight.device)
        extra = output_size - len(keep)

        weight = torch.empty((extra, fc.in_features), dtype=fc.weight.dtype, device=fc.weight.device)
        if extra > 0:
            nn.init.trunc_normal_(weight, std=0.02)
        fc.weight = nn.Parameter(torch.cat([fc.weight.data.index_select(0, keep), weight]))
        fc.bias = nn.Parameter(torch.cat([fc.bias.data.index_select(0, keep), fc.bias.new_zeros(extra)]))
        fc.out_features = output_size

        decoder = self.nn.decoder
        table = decoder.tok_embeddings.weight.data
        rows = torch.empty((extra, table.shape[1]), dtype=table.dtype, device=table.device)
        if extra > 0:
            rows.normal_()
            rows = rows / rows.norm(dim=1, keepdim=True) * table[:old].norm(dim=1).mean()
        decoder.tok_embeddings = nn.Embedding.from_pretrained(torch.cat([table[:old].index_select(0, keep),
                                                                         rows,
                                                                         table[old:]]), freeze=False)
        decoder.output.tie_embeddings(decoder.tok_embeddings)
        self.nn.num_classes = output_size

    def prepare_for_inference(self, config: 'Config'):
        """
        Configures the model for inference.
        """
        from lightning.fabric import Fabric

        if not isinstance(config, FeteRecognitionInferenceConfig):
            upgraded = FeteRecognitionInferenceConfig()
            upgraded.__dict__.update(config.__dict__)
            config = upgraded
        if config.return_line_image:
            raise ValueError('fete models do not extract line images.')
        self._inf_config = config
        self.eval()
        self._fabric = Fabric(accelerator=config.accelerator, devices=config.device, precision=config.precision)
        self.nn = self._fabric.to_device(self._fabric._precision.convert_module(self.nn))
        self.nn.backbone.to(memory_format=torch.channels_last)

    @property
    def decoder_head(self) -> str:
        config = getattr(self, '_inf_config', None)
        return (config if config is not None else FeteRecognitionInferenceConfig()).decoder_head

    def _record(self, line, decoded, logits=None, languages=None) -> 'ocr_record':
        return make_ocr_record(line, decoded, self.nn.frames,
                               logits=logits, languages=languages,
                               training_reorder=self.user_metadata['bidi_reordering'],
                               inference_reorder=self._inf_config.bidi_reordering)

    def _generate(self, reading: Reading, languages=None, ctc_guard: bool = False, *,
                  max_generated_tokens: Optional[int] = None):
        """
        Decode lines with the autoregressive head and return decoded tuples
        alongside any language codes predicted per line.

        Args:
            reading: Encoded line frames (and CTC logits when ``ctc_guard`` is set).
            languages: Per-line ISO 639-3 language lists to prompt the decoder,
                       or ``None`` to let the decoder predict them.
            ctc_guard: Fall back to CTC decoding when the AR output exceeds
                       ``2 * len(ctc) + 10`` characters (guards against
                       hallucinated loops on blank or noisy frames).
            max_generated_tokens: Maximum tokens generated per line.
        """
        t, offset = self.nn.frames, self.nn.num_classes
        codes = {token: code for code, token in self.language_tokens.items()}
        labels, confidences = self.nn.generate(reading, self.language_prompts(languages),
                                               max_generated_tokens=max_generated_tokens)
        lines, predicted = [], []
        for row, scores in zip(labels.cpu().tolist(), confidences.float().cpu().tolist()):
            end = row.index(0) if 0 in row else len(row)
            # language tokens take no frames
            text = [(label, score) for label, score in zip(row[:end], scores[:end]) if label < offset]
            predicted.append(list(dict.fromkeys(codes[label] for label in row[:end] if label >= offset)))
            step = t / max(len(text), 1)
            lines.append(self.codec.decode([(label, int(i * step), max(int((i + 1) * step) - 1, int(i * step)), score)
                                            for i, (label, score) in enumerate(text)]))
        if ctc_guard:
            lines = self._guard_ar_lines(lines, reading)
        return lines, predicted

    def _guard_ar_lines(self, ar_lines, reading: Reading):
        """
        Replaces runaway AR lines with CTC readings, decoding CTC only for
        lines that could exceed ``2 * len(ctc) + 10``.
        """
        if not any(len(ar) > 10 for ar in ar_lines):
            return ar_lines
        config = getattr(self, '_inf_config', FeteRecognitionInferenceConfig())
        min_chars = min((len(k) for k in self.codec.c2l), default=1)
        if config.decoder is greedy_decoder and min_chars >= 1:
            ctc_labels = reading.logits.argmax(1)
            distinct = torch.ones_like(ctc_labels, dtype=torch.bool)
            distinct[:, 1:] = ctc_labels[:, 1:] != ctc_labels[:, :-1]
            min_ctc_lens = (((ctc_labels != 0) & distinct).sum(1) * min_chars).cpu().tolist()
            suspect = [i for i, (ar, min_len) in enumerate(zip(ar_lines, min_ctc_lens))
                       if len(ar) > 2 * min_len + 10]
            if not suspect:
                return ar_lines
            idx = torch.tensor(suspect, device=reading.logits.device, dtype=torch.long)
            ctc_suspect = self._decode_ctc(Reading(reading.frames[idx], reading.logits[idx]))
            guarded = list(ar_lines)
            for i, ctc in zip(suspect, ctc_suspect):
                if len(ar_lines[i]) > 2 * len(ctc) + 10:
                    guarded[i] = ctc
            return guarded
        return guard_ar_lines(ar_lines, self._decode_ctc(reading))

    def _decode_ctc(self, reading: Reading):
        config = getattr(self, '_inf_config', FeteRecognitionInferenceConfig())
        if config.decoder is greedy_decoder:
            scaled = reading.logits.float() / config.temperature
            max_logits, labels = scaled.max(1)
            confs = (max_logits - scaled.logsumexp(1)).exp()
            decoded = []
            for seq_labels, seq_confs in zip(labels.cpu().tolist(), confs.cpu().tolist()):
                classes = []
                for label, group in groupby(enumerate(zip(seq_labels, seq_confs)), key=lambda x: x[1][0]):
                    if label != 0:
                        lgroup = list(group)
                        classes.append((label, lgroup[0][0], lgroup[-1][0], max(x[1][1] for x in lgroup)))
                decoded.append(self.codec.decode(classes))
            return decoded
        probs = (reading.logits.float() / config.temperature).softmax(1).cpu()
        lengths = torch.full((len(probs),), self.nn.frames, dtype=torch.long)
        return [self.codec.decode(labels) for labels in config.decoder(probs, lengths)]

    def decode_lines(self, reading: Reading, head: str, languages=None, ctc_guard: bool = False, *,
                     max_generated_tokens: Optional[int] = None):
        """
        Decode lines into ``(char, start_frame, end_frame, confidence)`` tuples.

        Characters from the autoregressive head are spaced uniformly across
        the line's frames.

        Args:
            reading: Output from :meth:`PageRecognizer.read`.
            head: ``'ar'`` or ``'ctc'``.
            languages: Per-line ISO 639-3 language lists, or ``None``.
            ctc_guard: See :meth:`_generate`.
            max_generated_tokens: Maximum tokens generated per line.
        """
        if head == 'ar':
            return self._generate(reading, languages, ctc_guard,
                                  max_generated_tokens=max_generated_tokens)[0]
        if head == 'ctc':
            return self._decode_ctc(reading)
        raise ValueError('decoder head must be ar or ctc.')

    @torch.inference_mode()
    def predict(self, im: 'Image.Image', segmentation: 'Segmentation') -> Generator['ocr_record', None, None]:
        if not hasattr(self, '_inf_config'):
            self.prepare_for_inference(FeteRecognitionInferenceConfig())
        if not segmentation.lines:
            return
        config = self._inf_config
        head = self.decoder_head
        if head not in ('ar', 'ctc'):
            raise ValueError('decoder_head must be ar or ctc.')
        need_ctc = (head == 'ctc') or config.ctc_guard or config.return_logits

        image, (height, width) = self.page_image(im.convert('RGB'))
        scale_wh = torch.tensor([width, height], dtype=torch.float32)
        records = [None] * len(segmentation.lines)
        valid = []
        for idx, line in enumerate(segmentation.lines):
            try:
                vertical = line.text_direction.startswith('vertical') if line.type == 'bbox' else None
                prompt = make_prompt(line_geometry(line, im.size), self.nn.anchors, config.prompt_mode,
                                     (width, height), vertical)
            except (ValueError, TypeError) as e:
                if config.raise_on_error:
                    raise
                logger.warning(f'Invalid prompt for line {line.id}: {e}')
                records[idx] = self._record(line, [])
                continue
            span = float(torch.linalg.norm(torch.diff(prompt[0] * scale_wh, dim=0), dim=1).sum())
            valid.append((idx, span, prompt))

        if valid:
            # Sort multi-batch pages by geometric span so short lines do not
            # wait on long lines' autoregressive decoding steps.
            if config.batch_size > 1 and len(valid) > config.batch_size:
                valid.sort(key=lambda item: item[1])
            device = next(self.nn.parameters()).device
            image = image[None].to(device)
            with self._fabric.autocast():
                cache = self.nn.encode(image, torch.tensor([[height, width]], device=device))
            for start in range(0, len(valid), config.batch_size):
                chunk = valid[start:start + config.batch_size]
                indices = [item[0] for item in chunk]
                points = torch.stack([item[2][0] for item in chunk]).to(device)
                bounds = torch.stack([item[2][1] for item in chunk]).to(device)
                kinds = torch.tensor([item[2][2] for item in chunk], device=device)
                page_indices = torch.zeros(len(chunk), dtype=torch.long, device=device)
                # Prefer line-level language tags, falling back to the page-level tag.
                languages = ([segmentation.lines[i].language or segmentation.language or None for i in indices]
                             if config.add_lang_token else None)
                with self._fabric.autocast():
                    reading = self.nn.read(cache, points, bounds, kinds, page_indices,
                                           grouped=True, compute_logits=need_ctc)
                    if head == 'ar':
                        decoded, predicted = self._generate(reading, languages, config.ctc_guard,
                                                           max_generated_tokens=config.max_generated_tokens)
                    else:
                        decoded, predicted = self._decode_ctc(reading), [None] * len(indices)
                logits = reading.logits.float().cpu() if config.return_logits else None
                for i, (idx, chars, language) in enumerate(zip(indices, decoded, predicted)):
                    records[idx] = self._record(segmentation.lines[idx], chars,
                                                logits[i] if logits is not None else None, language)
        yield from records


# language tokens of new models, in party's order
LANGUAGES = tuple(ISO_TO_IDX)


def ctc_loss(log_probs: torch.Tensor, batch: PageBatch) -> torch.Tensor:
    """Length-normalized CTC loss averaged over unmasked lines."""
    lengths = batch.target_lengths
    inputs = torch.full_like(lengths, log_probs.shape[0])
    losses = F.ctc_loss(log_probs, batch.targets, inputs, lengths, blank=0, reduction='none', zero_infinity=True)
    mask = batch.line_mask
    return (losses / lengths.clamp(min=1) * mask).sum() / mask.sum().clamp(min=1)


def teacher_forcing(batch: PageBatch, start: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Decoder inputs [start, y1..yn, ...] and targets [y1..yn, end, ignored] of
    `width` positions.
    """
    labels, lengths = batch.decoder_targets, batch.decoder_lengths
    labels = F.pad(labels, (0, max(0, width - labels.shape[1])))[:, :width]
    first = torch.full((len(labels), 1), start, dtype=labels.dtype, device=labels.device)
    inputs = torch.cat([first, labels[:, :-1]], 1)
    position = torch.arange(width, device=labels.device)[None]
    # the end label after the line, ignored positions after it
    ends = torch.where(position == lengths[:, None], torch.zeros_like(labels), torch.full_like(labels, -100))
    targets = torch.where(position < lengths[:, None], labels, ends)
    return inputs, targets


def noisy_teacher_forcing(inputs: torch.Tensor, p: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Replaces decoder input labels by random labels with probability `p`.
    Start and language tokens, padding, and targets stay.
    """
    labels = (inputs > 0) & (inputs < num_classes)
    replace = labels & (torch.rand(inputs.shape, device=inputs.device) < p)
    return torch.where(replace, torch.randint_like(inputs, 1, num_classes), inputs)


def sequence_loss(logits: torch.Tensor,
                  targets: torch.Tensor,
                  mask: torch.Tensor) -> torch.Tensor:
    """Mean token cross-entropy per line, averaged over unmasked lines."""
    losses = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                             ignore_index=-100, reduction='none').view_as(targets)
    valid = (targets != -100).float()
    return ((losses * valid).sum(1) / valid.sum(1).clamp(min=1) * mask).sum() / mask.sum().clamp(min=1)


def arcface_margin(logits: torch.Tensor, targets: torch.Tensor, margin: float, tau: torch.Tensor) -> torch.Tensor:
    """
    Replaces the target's cosine logit by tau * cos(theta + margin).
    """
    valid = targets != -100
    index = torch.where(valid, targets, torch.zeros_like(targets)).unsqueeze(-1)
    target = logits.gather(-1, index).squeeze(-1)
    cos = (target / tau).clamp(-1 + 1e-7, 1 - 1e-7)
    adjusted = tau * (cos * math.cos(margin) - torch.sqrt(1 - cos * cos) * math.sin(margin))
    return logits.scatter_add(-1, index, (torch.where(valid, adjusted, target) - target).unsqueeze(-1))


def model_step(net: FeteModel, batch: PageBatch, width=None, ntf=None):
    """
    Compiled portion of a training step: page encoding, line reading, and AR
    decoder loss.

    Lines are grouped by page with a fixed count and labels are padded to
    ``max_length``, keeping all tensor shapes static. CTC loss runs eagerly
    on the returned log-probabilities because its alignment buffer has a
    data-dependent shape.
    """
    reading = net(batch.images, batch.points, batch.bounds, batch.kinds, batch.page_indices,
                  grouped=True, sizes=batch.sizes)
    network = net.nn
    inputs, targets = teacher_forcing(batch, network.start, width or network.max_length)
    if ntf is not None:
        inputs = noisy_teacher_forcing(inputs, ntf, network.num_classes)
    logits = network.decode(inputs, reading.frames)
    head = network.decoder.output
    if head.margin and network.training:
        logits = arcface_margin(logits.float(), targets, head.margin, head.clamped_temperature().float())
    # CTC loss reads contiguous (frames, lines, labels) log-probabilities.
    log_probs = reading.logits.transpose(1, 2).float().log_softmax(-1).transpose(0, 1).contiguous()
    return log_probs, sequence_loss(logits, targets, batch.line_mask)


class FeteRecognitionModel(KrakenTrainerModule):
    _task = 'recognition'
    _arch = 'fete'
    _model_class = FeteModel
    _config_class = FeteRecognitionTrainingConfig
    _data_config_class = FeteRecognitionTrainingDataConfig
    _data_module_class = FeteRecognitionDataModule
    _monitor = 'val_metric'

    def __init__(self, config: FeteRecognitionTrainingConfig, model: FeteModel = None):
        super().__init__()
        self.save_hyperparameters(ignore=['model'])
        if not isinstance(config, FeteRecognitionTrainingConfig):
            raise ValueError(f'config attribute is {type(config)} not FeteRecognitionTrainingConfig.')
        self.net = model
        if model is not None:
            self._freeze()

    def _freeze(self):
        mode, network = self.hparams.config.freeze, self.net.nn
        self.net.requires_grad_(True)
        if mode in ('encoder', 'reader'):
            network.backbone.requires_grad_(False)
        if mode == 'reader':
            self.net.requires_grad_(False)
            network.head.requires_grad_(True)
            network.decoder.requires_grad_(True)
            network.frame_proj.requires_grad_(True)
            network.frame_position.requires_grad_(True)

    def _sync_text_transforms(self, data_config, *datasets):
        if self.net is not None:
            explicit = getattr(data_config, '_explicit_text_transforms', ())
            for key in ('normalization', 'normalize_whitespace', 'bidi_reordering'):
                if key not in explicit and key in self.net.user_metadata:
                    setattr(data_config, key, self.net.user_metadata[key])
        for dataset in datasets:
            dataset.normalization = data_config.normalization
            dataset.whitespace = data_config.normalize_whitespace
            dataset.reorder = data_config.bidi_reordering

    def setup(self, stage=None):
        # metrics are submodules so they follow the device and sync across processes
        self.val_cer = CharErrorRate()
        self.val_wer = WordErrorRate()
        datamodule = self.trainer.datamodule
        data_config = datamodule.hparams.data_config
        if stage == 'test':
            test_set = datamodule.test_set.dataset
            test_set.anchors = self.net.nn.anchors
            self._sync_text_transforms(data_config, test_set)
        if stage == 'validate':
            val_set = datamodule.val_set.dataset
            val_set.anchors = self.net.nn.anchors
            self._sync_text_transforms(data_config, val_set)
        if stage not in (None, 'fit'):
            return
        train_set = datamodule.train_set.dataset
        val_set = datamodule.val_set.dataset
        num_workers = max(1, data_config.num_workers)
        config = self.hparams.config
        if self.net is None:
            if isinstance(data_config.codec, PytorchCodec):
                codec = data_config.codec
            elif data_config.codec is not None:
                codec = PytorchCodec(data_config.codec)
            else:
                codec = PytorchCodec(sorted(train_set.alphabet(num_workers)))
            logger.info(f'Built codec with {len(codec)} labels.')
            self.net = FeteModel(codec=codec.c2l,
                                 image_size=data_config.image_size,
                                 languages=list(LANGUAGES),
                                 normalization=data_config.normalization,
                                 normalize_whitespace=data_config.normalize_whitespace,
                                 bidi_reordering=data_config.bidi_reordering,
                                 pretrained=True)
            self._freeze()
        else:
            self._sync_text_transforms(data_config, train_set, val_set)
            codec = self.net.codec
            alphabet = train_set.alphabet(num_workers)
            diff = alphabet - set(codec.c2l.keys())
            if config.resize == 'new' and alphabet != set(codec.c2l.keys()):
                codec, deleted = codec.merge(PytorchCodec(sorted(alphabet)))
                logger.info(f'Resizing codec to the training data ({len(codec)} labels, {len(deleted)} removed).')
                self.net.add_codec(codec)
                self.net.resize_output(codec.max_label + 1, deleted)
            elif diff:
                if config.resize == 'fail':
                    raise ValueError(f'Training data and model codec alphabets mismatch: {sorted(diff)}')
                logger.info(f'Resizing codec to include {len(diff)} new code points.')
                codec = codec.add_labels(diff)
                self.net.add_codec(codec)
                self.net.resize_output(codec.max_label + 1)
            self.net.user_metadata.update(image_size=list(data_config.image_size),
                                          normalization=data_config.normalization,
                                          normalize_whitespace=data_config.normalize_whitespace,
                                          bidi_reordering=data_config.bidi_reordering)
        for dataset in (train_set, val_set):
            dataset.anchors = self.net.nn.anchors
        train_set.encode(self.net.codec, self.net.nn.frames, self.net.nn.max_length, self.net.language_tokens)
        if self.trainer.strategy.root_device.type == 'cuda':
            # the page encoder trains in cuDNN's native channels-last layout,
            # set before DDP is built so its gradient buckets match
            self.net.nn.backbone.to(memory_format=torch.channels_last)

    def forward(self, batch: PageBatch):
        return self.net(batch.images, batch.points, batch.bounds, batch.kinds, batch.page_indices, sizes=batch.sizes)

    def on_fit_start(self):
        # compiled with static shapes on GPUs
        self._compiled = self.hparams.config.compile_step and self.device.type == 'cuda'
        self._model_step = torch.compile(model_step, dynamic=False, fullgraph=True) if self._compiled else model_step

    def training_step(self, batch: PageBatch, batch_idx):
        config = self.hparams.config
        width = None if self._compiled else int(batch.decoder_lengths.max()) + 1
        log_probs, ar = self._model_step(self.net, batch, width=width, ntf=self._ntf_probability())
        ctc = ctc_loss(log_probs, batch)
        loss = ar + config.ctc_weight * ctc
        batch_size = len(batch.images)
        self.log('train_ctc_loss', ctc, on_step=True, on_epoch=True, batch_size=batch_size, sync_dist=True)
        self.log('train_ar_loss', ar, on_step=True, on_epoch=True, batch_size=batch_size, sync_dist=True)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size, sync_dist=True)
        return loss

    def _ntf_probability(self):
        """
        Noisy teacher forcing probability, ramped up linearly over its warmup.
        """
        config = self.hparams.config
        p = config.noisy_teacher_forcing
        if p <= 0:
            return None
        if config.noisy_teacher_forcing_warmup:
            p *= min(1.0, (self.global_step + 1) / config.noisy_teacher_forcing_warmup)
        return torch.tensor(p, device=self.device)

    def _read_lines(self, batch: PageBatch) -> list[str]:
        """Decode all lines in a validation or test batch using the configured head."""
        config = self.hparams.config
        head = config.decoder_head
        need_ctc = (head == 'ctc') or config.ctc_guard
        cache = self.net.nn.encode(batch.images, batch.sizes)
        chunk = config.line_batch_size
        n_lines = len(batch.texts)
        if head == 'ar' and n_lines > chunk:
            scale_wh = batch.sizes[batch.page_indices][:, [1, 0]].to(batch.points.dtype)
            spans = torch.linalg.norm(torch.diff(batch.points * scale_wh[:, None], dim=1), dim=-1).sum(dim=-1)
            order = torch.argsort(spans)
            order_list = order.tolist()
        else:
            order = order_list = None
        predictions = [''] * n_lines if order is not None else []
        for start in range(0, n_lines, chunk):
            if order is not None:
                sel = order[start:start + chunk]
                sel_list = order_list[start:start + chunk]
                points, bounds, kinds, page_indices = (
                    batch.points[sel], batch.bounds[sel], batch.kinds[sel], batch.page_indices[sel]
                )
                languages = [batch.languages[i] for i in sel_list] if config.add_lang_token else None
            else:
                s = slice(start, start + chunk)
                points, bounds, kinds, page_indices = (
                    batch.points[s], batch.bounds[s], batch.kinds[s], batch.page_indices[s]
                )
                languages = batch.languages[s] if config.add_lang_token else None
            reading = self.net.nn.read(cache, points, bounds, kinds, page_indices, compute_logits=need_ctc)
            decoded = self.net.decode_lines(reading, head, languages,
                                            ctc_guard=config.ctc_guard and head == 'ar',
                                            max_generated_tokens=config.max_generated_tokens)
            texts = [''.join(x[0] for x in line) for line in decoded]
            if order is not None:
                for i, text in zip(sel_list, texts):
                    predictions[i] = text
            else:
                predictions.extend(texts)
        return predictions

    def validation_step(self, batch: Optional[PageBatch], batch_idx):
        if batch is None:
            return
        predictions = self._read_lines(batch)
        self.val_cer.update(predictions, batch.texts)
        self.val_wer.update(predictions, batch.texts)

    def on_validation_epoch_end(self):
        # Some ranks can receive only unreadable pages. All ranks must agree
        # whether to compute the distributed metrics.
        updated = torch.tensor(int(self.val_cer.update_called), device=self.device)
        has_data = self.trainer.strategy.reduce(updated, reduce_op='sum').item() > 0
        if has_data and not self.trainer.sanity_checking:
            if not self.val_cer.update_called:
                self.val_cer.update([], [])
                self.val_wer.update([], [])
            accuracy = 1.0 - self.val_cer.compute().item()
            word_accuracy = 1.0 - self.val_wer.compute().item()
            logger.info(f'validation run: accuracy {accuracy:.4f} word accuracy {word_accuracy:.4f}')
            self.log('val_accuracy', accuracy, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
            self.log('val_word_accuracy', word_accuracy, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
            self.log('val_metric', accuracy, on_step=False, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
            self.log('global_step', self.global_step, on_step=False, on_epoch=True, prog_bar=False, logger=True,
                     sync_dist=True)
        self.val_cer.reset()
        self.val_wer.reset()

    def on_test_epoch_start(self):
        self._test_scorer = RecognitionTestScorer(self.device)

    def test_step(self, batch: Optional[PageBatch], batch_idx):
        if batch is None:
            return
        test_set = self.trainer.datamodule.test_set.dataset
        predictions = self._read_lines(batch)
        for prediction, target in zip(predictions, batch.texts):
            prediction = normalize_text(prediction, test_set.normalization, test_set.whitespace, reorder=False)
            self._test_scorer.update(prediction, target)

    def on_test_epoch_end(self):
        self.test_metrics = self._test_scorer.compute()

    def configure_optimizers(self):
        return configure_recognition_optimizers(self,
                                                len_train_set=len(self.trainer.datamodule.train_set),
                                                encoder_lr_scale=self.hparams.config.encoder_lr_scale)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        # AdamW+Muon bakes warmup into its LambdaLR schedule
        if self.hparams.config.optimizer == 'AdamW+Muon':
            optimizer.step(closure=optimizer_closure)
        else:
            super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

    def lr_scheduler_step(self, scheduler, metric):
        if self.hparams.config.optimizer == 'AdamW+Muon':
            scheduler.step()
        else:
            super().lr_scheduler_step(scheduler, metric)

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        # after kraken appended this validation's metrics to the model
        checkpoint['model_metadata'] = deepcopy(self.net.user_metadata)

    def _build_net_from_checkpoint(self, checkpoint):
        return FeteModel(**checkpoint['model_metadata'])

    def _post_load_checkpoint(self, checkpoint):
        super()._post_load_checkpoint(checkpoint)
        self._freeze()
