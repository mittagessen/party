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
fête-specific network components
"""
import math
import timm
import torch

from torch import nn
from torch.nn import functional as F
from dataclasses import dataclass
from typing import Optional

from party.configs import FETE_CONFIG
from party.fusion import bytellama_vision_decoder
from party.modules import PrototypeHead
from party.fete.geometry import normalize_images

__all__ = ['PageRecognizer']

AUX_BANDS = 6


def fourier_dim(bands: int) -> int:
    return 1 + 2 * bands


def fourier(x: torch.Tensor, bands: int) -> torch.Tensor:
    freq = 2 ** torch.arange(bands, device=x.device, dtype=x.dtype) * math.pi
    phase = x.unsqueeze(-1) * freq
    return torch.cat([x, phase.sin().flatten(-2), phase.cos().flatten(-2)], dim=-1)


def attend(q: torch.Tensor,
           k: torch.Tensor,
           v: torch.Tensor,
           mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Scaled dot-product attention of ``q`` ``(B, H, L, D)`` against ``k`` and
    ``v`` ``(B, H, S, D)``, attending only where ``mask`` ``(B, S)`` is True.

    Instead of passing an explicit attention mask (which disables Flash
    Attention), masked keys receive a large negative bias via an appended
    query/key channel padded to a multiple of 8. Unmasked scores are
    unaffected.
    """
    if mask is None:
        return F.scaled_dot_product_attention(q, k, v)
    (b, h, s, d), extra = k.shape, 8
    bias = torch.zeros(b, s, dtype=k.dtype, device=k.device).masked_fill(~mask, -3e4)
    q = torch.cat([q, q.new_ones(*q.shape[:-1], 1), q.new_zeros(*q.shape[:-1], extra - 1)], -1)
    k = torch.cat([k, bias[:, None, :, None].expand(b, h, s, 1), k.new_zeros(b, h, s, extra - 1)], -1)
    v = torch.cat([v, v.new_zeros(*v.shape[:-1], extra)], -1)
    return F.scaled_dot_product_attention(q, k, v, scale=d ** -0.5)[..., :d]


@dataclass
class PageFeatures:
    # keys (values plus positions) and values of the page memory (pages, positions, dim)
    memory: tuple[torch.Tensor, torch.Tensor]
    # positions on the page (pages, positions), or None if the whole image is page
    mask: Optional[torch.Tensor] = None
    # lazily cached per-ReaderBlock projected (k, v) tensors during inference
    _cross_kv: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None


@dataclass
class Reading:
    # line frames (lines, frames, dim)
    frames: torch.Tensor
    # CTC logits (lines, labels, frames), omitted when only AR frames are needed
    logits: Optional[torch.Tensor] = None


class CrossAttention(nn.Module):
    """
    Multi-head cross-attention with RMS-normalized queries and keys.
    """
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v = (nn.Linear(dim, dim, bias=False) for _ in range(3))
        self.out = nn.Linear(dim, dim, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(dim // heads, eps=1e-5), nn.RMSNorm(dim // heads, eps=1e-5)

    def project_kv(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.heads
        k = self.k_norm(self.k(keys).view(keys.shape[0], keys.shape[1], h, -1)).transpose(1, 2)
        v = self.v(values).view(values.shape[0], values.shape[1], h, -1).transpose(1, 2)
        return k, v

    def forward(self, x, keys, values, mask=None, kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None):
        (b, length, d), h = x.shape, self.heads
        q = self.q_norm(self.q(x).view(b, length, h, -1)).transpose(1, 2)
        k, v = self.project_kv(keys, values) if kv is None else kv
        attended = attend(q, k.to(q.dtype), v.to(q.dtype), mask)
        return self.out(attended.transpose(1, 2).reshape(b, length, d))


class AdapterLayer(nn.Module):
    """
    Pre-norm self-attention over the whole page memory and a feed-forward
    layer.
    """
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, mask=None):
        b, s, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, s, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(attend(q, k, v, mask).transpose(1, 2).reshape(b, s, d))
        return x + self.ffn(self.n2(x))


class ReaderBlock(nn.Module):
    """
    Self-attention over a line's frames and prompt tokens, cross-attention to
    the page, and a feed-forward layer.
    """
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross = CrossAttention(dim, heads)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, frames, frame_pos, prompt, read, kv=None):
        x = self.n1(frames) + frame_pos
        attn_kv = torch.cat([x, prompt], 1)
        frames = frames + self.attn(x, attn_kv, attn_kv, need_weights=False)[0]
        frames = frames + read(self.cross, self.n2(frames) + frame_pos, kv)
        return frames + self.ffn(self.n3(frames))


class PageRecognizer(nn.Module):
    """
    Encode a page once and decode prompted lines from the shared page memory.

    Stride-16 backbone features are projected with 2-D Fourier positional
    encodings and mixed across the page by ``AdapterLayer`` blocks. Each
    prompted line initializes a fixed set of frame queries that attend to the
    prompt tokens in self-attention and to the page memory in cross-attention.
    A linear CTC head and an autoregressive fusion decoder read the resulting
    frames.

    Decoder token layout: ``0`` is EOS, ``1..num_classes-1`` are codec labels,
    followed by ``languages`` language tokens, and ``start`` (BOS) last.
    Sequences have the form ``[start, *language_tokens, *text_labels, 0]``.

    Args:
        num_classes: Number of codec labels including CTC blank (0).
        languages: Number of language tokens.
        pretrained: Load pretrained backbone and ByteLlama decoder weights.
        bands: Number of Fourier frequency bands for 2-D coordinates.
    """
    def __init__(self,
                 num_classes: int,
                 languages: int = 0,
                 pretrained: bool = False,
                 bands: int = 9):
        super().__init__()
        reader = FETE_CONFIG['reader']
        dim, heads = reader['embed_dim'], reader['num_heads']
        self.num_classes, self.languages, self.dim, self.bands = num_classes, languages, dim, bands
        self.frames, self.anchors, self.max_length = reader['frames'], reader['anchors'], FETE_CONFIG['max_length']

        self.backbone = timm.create_model(FETE_CONFIG['encoder']['name'],
                                          pretrained=pretrained,
                                          features_only=True,
                                          out_indices=FETE_CONFIG['encoder']['out_indices'])
        self.memory_proj = nn.Sequential(nn.Linear(self.backbone.feature_info.channels()[0], dim), nn.LayerNorm(dim))
        self.memory_pos = nn.Linear(2 * fourier_dim(bands), dim)
        self.adapter = nn.ModuleList(AdapterLayer(dim, heads) for _ in range(FETE_CONFIG['adapter']['num_layers']))
        self.adapter_norm = nn.LayerNorm(dim)

        self.prompt_proj = nn.Linear(2 * fourier_dim(bands) + 5 * fourier_dim(AUX_BANDS), dim)
        self.kind = nn.Embedding(2, dim)
        self.slots = nn.Parameter(torch.randn(self.frames, dim) * 0.02)
        self.slot_pos = nn.Linear(fourier_dim(AUX_BANDS), dim)
        anchor_frac = torch.linspace(0, 1, self.anchors, dtype=torch.float32)[:, None]
        frame_frac = (torch.arange(self.frames, dtype=torch.float32)[:, None] + 0.5) / self.frames
        self.register_buffer('_anchor_fourier', fourier(anchor_frac, AUX_BANDS), persistent=False)
        self.register_buffer('_frame_fourier', fourier(frame_frac, AUX_BANDS), persistent=False)
        self.blocks = nn.ModuleList(ReaderBlock(dim, heads) for _ in range(reader['num_layers']))
        self.frame_norm = nn.LayerNorm(dim)
        # Nested as `head.fc` to match published safetensors keys and Kraken's Muon head exclusion.
        self.head = nn.Module()
        self.head.fc = nn.Linear(dim, num_classes)

        decoder = FETE_CONFIG['decoder']
        vocab_size = num_classes + languages + 1
        output = PrototypeHead(decoder['embed_dim'], vocab_size, margin=0.2)
        self.decoder = bytellama_vision_decoder(vocab_size=vocab_size,
                                                pretrained=decoder['name'] if pretrained else None,
                                                num_layers=decoder['num_layers'],
                                                num_heads=decoder['num_heads'],
                                                num_kv_heads=decoder['num_kv_heads'],
                                                embed_dim=decoder['embed_dim'],
                                                intermediate_dim=decoder['intermediate_dim'],
                                                max_seq_len=self.max_length,
                                                encoder_max_seq_len=self.frames,
                                                fusion_interval=FETE_CONFIG['fusion_interval'],
                                                cross_norm_eps=1e-5,
                                                output=output)
        output.tie_embeddings(self.decoder.tok_embeddings)
        self.frame_proj = nn.Linear(dim, decoder['embed_dim'])
        self.frame_position = nn.Parameter(torch.randn(self.frames, decoder['embed_dim']) * 0.02)

    @property
    def start(self) -> int:
        return self.num_classes + self.languages

    def encode(self, images: torch.Tensor, sizes: Optional[torch.Tensor] = None) -> PageFeatures:
        """
        Encode page images into attention keys, values, and an optional padding mask.

        Args:
            images: Normalized float pages or uint8 pages (normalized here).
            sizes: Optional ``(pages, 2)`` unpadded ``(height, width)`` from
                   the top-left corner. Coordinates are normalized to these
                   extents and padded positions are masked out. If ``None``,
                   the entire image is treated as page content.
        """
        if images.dtype == torch.uint8:
            images = normalize_images(images, dtype=self.memory_pos.weight.dtype)
        if not self.training:
            images = images.to(memory_format=torch.channels_last)
        level, = self.backbone(images)
        (height, width), device = level.shape[-2:], images.device
        # cell centres in pixels of the image
        y = (torch.arange(height, device=device) + 0.5) * (images.shape[-2] / height)
        x = (torch.arange(width, device=device) + 0.5) * (images.shape[-1] / width)
        page = torch.tensor([[images.shape[-2], images.shape[-1]]], device=device) if sizes is None else sizes
        page = page.to(torch.float32)
        y, x = y[None] / page[:, :1], x[None] / page[:, 1:]
        grid = torch.stack([x[:, None].expand(-1, height, -1), y[:, :, None].expand(-1, -1, width)], -1).flatten(1, 2)
        position = self.memory_pos(fourier(grid, self.bands).to(self.memory_pos.weight.dtype))
        mask = None if sizes is None else ((y[:, :, None] < 1) & (x[:, None] < 1)).flatten(1)
        x = self.memory_proj(level.flatten(2).transpose(1, 2)) + position
        if mask is not None and len(images) == 1 and not self.training and not torch.is_grad_enabled():
            # Drop padded tokens before self-attention so single-page eval can
            # run unmasked SDPA without padding head_dim.
            if not mask.all() and mask.any():
                keep = mask[0]
                x = x[:, keep]
                position = position[:, keep]
            mask = None
        for layer in self.adapter:
            x = layer(x, mask)
        values = self.adapter_norm(x)
        return PageFeatures((values + position, values), mask)

    def _prompt(self, points, bounds, kinds):
        n, anchors, _ = points.shape
        anchor_pos = (self._anchor_fourier if anchors == self._anchor_fourier.shape[0]
                      else fourier(torch.linspace(0, 1, anchors, device=points.device)[:, None], AUX_BANDS))
        prompt = torch.cat([fourier(points.float(), self.bands),
                            fourier(bounds.float(), AUX_BANDS)[:, None].expand(-1, anchors, -1),
                            anchor_pos.to(device=points.device, dtype=torch.float32)[None].expand(n, -1, -1)], -1)
        return self.prompt_proj(prompt.to(self.prompt_proj.weight.dtype)) + self.kind(kinds)[:, None]

    def read(self,
             cache: PageFeatures,
             points: torch.Tensor,
             bounds: torch.Tensor,
             kinds: torch.Tensor,
             page_indices: torch.Tensor,
             grouped: bool = False,
             *,
             compute_logits: bool = True) -> Reading:
        """
        Decode line frame features (and optionally CTC logits) from encoded pages.

        Args:
            cache: Encoded page memory from :meth:`encode`.
            points: ``(lines, anchors, 2)`` prompt points in page coordinates.
            bounds: ``(lines, 4)`` prompt bounds in page coordinates.
            kinds: ``(lines,)`` prompt kinds (0 for curves, 1 for boxes).
            page_indices: ``(lines,)`` page index for each line.
            grouped: If True, lines are ordered by page with an equal number
                     of lines per page, avoiding data-dependent indexing for
                     ``torch.compile``.
            compute_logits: Compute CTC head logits in addition to frames.
        """
        if points.shape[1:] != (self.anchors, 2):
            raise ValueError(f'Expected {self.anchors} prompt points.')
        (keys, values), mask = cache.memory, cache.mask
        pages, n = len(keys), len(points)
        if grouped:
            if n % pages:
                raise ValueError('Grouped lines must divide evenly over pages.')
        elif len(page_indices) != n or (page_indices < 0).any() or (page_indices >= pages).any():
            raise ValueError('Invalid page indices.')
        prompt = self._prompt(points, bounds, kinds)
        frame_pos = self.slot_pos(self._frame_fourier.to(device=points.device, dtype=self.slots.dtype))
        frames = (self.slots + frame_pos)[None].expand(n, -1, -1)

        cross_kvs = cache._cross_kv
        if cross_kvs is None and not self.training and not torch.is_grad_enabled():
            cross_kvs = [block.cross.project_kv(keys, values) for block in self.blocks]
            cache._cross_kv = cross_kvs

        def read_page(attention, x, kv):
            # the lines of a page attend to its memory together
            if grouped or pages == 1:
                if not n:
                    return x.new_zeros(0, self.frames, self.dim)
                return attention(x.reshape(pages, -1, self.dim), keys, values, mask, kv).reshape(n, self.frames, self.dim)
            output = x.new_zeros(n, self.frames, self.dim)
            for page in range(pages):
                indices = (page_indices == page).nonzero().flatten()
                if not len(indices):
                    continue
                page_kv = None if kv is None else (kv[0][page:page + 1], kv[1][page:page + 1])
                o = attention(x[indices].reshape(1, -1, self.dim), keys[page:page + 1], values[page:page + 1],
                              None if mask is None else mask[page:page + 1], page_kv)
                output = output.index_copy(0, indices, o.reshape(len(indices), self.frames, self.dim))
            return output

        for idx, block in enumerate(self.blocks):
            frames = block(frames, frame_pos, prompt, read_page, None if cross_kvs is None else cross_kvs[idx])
        frames = self.frame_norm(frames)
        logits = self.head.fc(frames).transpose(1, 2) if compute_logits else None
        return Reading(frames, logits)

    def forward(self, images, points, bounds, kinds, page_indices, grouped=False, sizes=None) -> Reading:
        return self.read(self.encode(images, sizes), points, bounds, kinds, page_indices, grouped)

    def decoder_memory(self, frames: torch.Tensor) -> torch.Tensor:
        return self.frame_proj(frames) + self.frame_position[:frames.shape[1]]

    def decode(self, tokens: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        """
        Compute teacher-forced decoder logits ``(lines, length, vocab_size)``
        for input token sequences starting with ``self.start``.
        """
        return self.decoder(tokens, encoder_input=self.decoder_memory(frames))

    @torch.no_grad()
    def generate(self,
                 reading: Reading,
                 prompts: Optional[list[list[int]]] = None,
                 *, max_generated_tokens: Optional[int] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Greedy decoding after each line's forced prompt tokens.
        """
        return self.decoder.generate(self.decoder_memory(reading.frames),
                                     bos_id=self.start,
                                     prompts=prompts,
                                     max_generated_tokens=max_generated_tokens)
