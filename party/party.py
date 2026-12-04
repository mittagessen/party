# coding=utf-8
# Copyright 2018 Mesh TensorFlow authors, T5 Authors and HuggingFace Inc. team.
#           2024 Benjamin Kiessling
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Llama vision fusion model"""
import logging
import numpy as np
import timm
import torch

from PIL import Image
from torch import nn
from torch.nn import functional as F

from kraken.models import RecognitionBaseModel
from lightning.fabric import Fabric
from collections.abc import Generator
from typing import Optional, Union, TYPE_CHECKING, Any

from party.modules import (PromptEncoder, MultiHeadAttention, FeedForward,
                           TransformerCrossAttentionLayer, TransformerSelfAttentionLayer,
                           RMSNorm, TanhGate)
from party.tokenizer import OctetTokenizer
from party.configs import PARTY_CONFIG, PartyRecognitionInferenceConfig
from party.fusion import bytellama_vision_decoder
from party.dataset import get_default_transforms
from party.geometry import bezier_points, line_geometry, make_ocr_record, normalize_images

if TYPE_CHECKING:
    from kraken.configs import Config
    from kraken.containers import Segmentation, ocr_record

logger = logging.getLogger(__name__)

__all__ = ['PartyModel']


def _line_span(line, line_data: list[float], prompt_mode: str, im_size: tuple[int, int]) -> float:
    """Pixel span of a normalized curve or box prompt for batch length bucketing."""
    w, h = im_size
    if prompt_mode == 'curves':
        pts = bezier_points(line_data, 16) * (w, h)
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    bw, bh = line_data[6] * w, line_data[7] * h
    if line.type == 'bbox':
        return float(bh if line.text_direction.startswith('vertical') else bw)
    return float(max(bw, bh))


class SingleScaleAdapter(nn.Module):
    """
    Single-scale adapter mapping encoder features to the decoder embed dim.
    """
    def __init__(self,
                 num_layers: int,
                 num_heads: int,
                 encoder_embed_dim: int,
                 decoder_embed_dim: int):
        super().__init__()
        mlp_ratio = 4
        hidden_dim = int(mlp_ratio * encoder_embed_dim)
        head_dim = encoder_embed_dim // num_heads
        layers = []
        for _ in range(num_layers):
            self_attn = MultiHeadAttention(embed_dim=encoder_embed_dim,
                                           num_heads=num_heads,
                                           num_kv_heads=num_heads,
                                           head_dim=head_dim,
                                           q_proj=nn.Linear(encoder_embed_dim, num_heads * head_dim, bias=False),
                                           k_proj=nn.Linear(encoder_embed_dim, num_heads * head_dim, bias=False),
                                           v_proj=nn.Linear(encoder_embed_dim, num_heads * head_dim, bias=False),
                                           output_proj=nn.Linear(encoder_embed_dim, encoder_embed_dim, bias=False),
                                           pos_embeddings=None,
                                           attn_dropout=0.0,
                                           is_causal=False)

            mlp = FeedForward(gate_proj=nn.Linear(encoder_embed_dim, hidden_dim),
                              down_proj=nn.Linear(hidden_dim, encoder_embed_dim),
                              up_proj=None)

            layer = TransformerSelfAttentionLayer(attn=self_attn,
                                                  mlp=mlp,
                                                  sa_norm=RMSNorm(encoder_embed_dim, eps=1e-5),
                                                  mlp_norm=RMSNorm(encoder_embed_dim, eps=1e-5),
                                                  sa_scale=TanhGate(),
                                                  mlp_scale=TanhGate())
            layers.append(layer)
        layers.append(nn.Linear(encoder_embed_dim, decoder_embed_dim))
        self.adapter = nn.Sequential(*layers)

    def forward(self, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.adapter(encoder_hidden_states.flatten(1, 2))


class PartyModel(nn.Module, RecognitionBaseModel):
    """
    The party fusion model with the published base architecture.

    Args:
        image_size: (height, width) canvas for page images.
        pretrained: loads pretrained encoder and decoder weights.
    """
    model_type = ['recognition']
    inference_config_cls = PartyRecognitionInferenceConfig
    _kraken_min_version = '7.3.0'
    tokenizer = OctetTokenizer()

    def __init__(self, **kwargs):
        super().__init__()
        # Older metadata may contain a variant; party has a fixed architecture.
        kwargs.pop('model_variant', None)
        pretrained = kwargs.pop('pretrained', False)

        self.user_metadata: dict[str, Any] = {'accuracy': [],
                                              'metrics': []}
        self.user_metadata.update(kwargs)

        image_size = kwargs['image_size']

        # 1. Build encoder
        timm.layers.use_fused_attn(experimental=True)
        encoder = timm.create_model(PARTY_CONFIG['encoder']['name'],
                                    pretrained=pretrained,
                                    img_size=image_size,
                                    features_only=True,
                                    out_indices=PARTY_CONFIG['encoder']['out_indices'])
        encoder_embed_dim = encoder.feature_info.channels()[0]
        reduction = encoder.feature_info.reduction()[0]
        adapter_seq_len = (image_size[0] // reduction) * (image_size[1] // reduction)
        self.encoder_max_seq_len = adapter_seq_len

        # 2. Build decoder
        decoder = bytellama_vision_decoder(
            pretrained=PARTY_CONFIG['decoder']['name'] if pretrained else None,
            num_layers=PARTY_CONFIG['decoder']['num_layers'],
            num_heads=PARTY_CONFIG['decoder']['num_heads'],
            num_kv_heads=PARTY_CONFIG['decoder']['num_kv_heads'],
            embed_dim=PARTY_CONFIG['decoder']['embed_dim'],
            intermediate_dim=PARTY_CONFIG['decoder']['intermediate_dim'],
            encoder_max_seq_len=adapter_seq_len,
            fusion_interval=PARTY_CONFIG['fusion_interval'])
        decoder_embed_dim = decoder.tok_embeddings.embedding_dim

        # 3. Build adapter
        adapter = SingleScaleAdapter(num_layers=PARTY_CONFIG['adapter']['num_layers'],
                                     num_heads=PARTY_CONFIG['adapter']['num_heads'],
                                     encoder_embed_dim=encoder_embed_dim,
                                     decoder_embed_dim=decoder_embed_dim)

        # 4. Line embedding (additive only)
        line_embedding = PromptEncoder(decoder_embed_dim)

        self.nn = nn.ModuleDict({'encoder': encoder,
                                 'decoder': decoder,
                                 'adapter': adapter,
                                 'line_embedding': line_embedding})

    def forward(self,
                tokens: torch.Tensor,
                *,
                encoder_input: Optional[torch.Tensor] = None,
                encoder_hidden_states: Optional[torch.Tensor] = None,
                encoder_curves: Optional[torch.Tensor] = None,
                encoder_boxes: Optional[torch.Tensor] = None,
                encoder_mask: Optional[torch.Tensor] = None,
                mask: Optional[torch.Tensor] = None,
                input_pos: Optional[torch.Tensor] = None) -> Union[torch.Tensor, list[torch.Tensor]]:
        """
        Args:
            tokens (torch.Tensor): input tensor with shape ``[b x s]``
            encoder_input: Optional input for the encoder.
            encoder_hidden_states: Optional encoder embeddings with curve
                                   embeddings already added.
            encoder_curves: Optional curves to be embedded and added to encoder
                            embeddings. Mutually exclusive with `encoder_boxes`.
            encoder_boxes: Optional boxes to be embedded and added to encoder
                            embeddings. Mutually exclusive with `encoder_curves`.
            input_pos: Optional tensor which contains the position ids of each
                       token. During training, this is used to indicate the
                       positions of each token relative to its sample when
                       packed, shape ``[b x s]``.  During inference, this
                       indicates the position of the current token.  If none,
                       assume the index of the token is its position id.
                       Default is None.

        Note: At the very first step of inference, when the model is provided with a prompt,
        ``input_pos`` would contain the positions of all of the tokens in the prompt
        (eg: ``torch.arange(prompt_length)``). This is because we will need to compute the
        KV values for each position.

        Returns:
            Tensor: output tensor with shape ``[b x s x v]`` or a list of layer \
                output tensors defined by ``output_hidden_states`` with the \
                final output tensor appended to the list.

        Notation used for tensor shapes:
            - b: batch size
            - s: token sequence length
            - s_e: encoder sequence length
            - v: vocab size
            - d: token embed dim
            - d_e: encoder embed dim
            - m_s: max seq len
        """
        # During decoding, encoder_input will only be provided
        # for new inputs. Previous encoder outputs are cached
        # in the decoder cache.
        if encoder_input is not None:
            adapter_output = self.forward_encoder_embeddings(encoder_input)
            line_embeddings = self.nn['line_embedding'](curves=encoder_curves,
                                                        boxes=encoder_boxes)
            encoder_hidden_states = adapter_output + line_embeddings.unsqueeze(1)

        output = self.nn['decoder'](tokens=tokens,
                                    mask=mask,
                                    encoder_input=encoder_hidden_states,
                                    encoder_mask=encoder_mask,
                                    input_pos=input_pos)
        return output

    def forward_encoder_embeddings(self, encoder_input):
        """
        Computes the encoder embeddings *without* adding the curve positional
        embeddings.
        """
        if encoder_input.dtype == torch.uint8:
            encoder_input = normalize_images(encoder_input, dtype=next(self.nn['encoder'].parameters()).dtype)
        # timm features_only returns a list; we always request a single stage.
        feature_map, = self.nn['encoder'](encoder_input)
        return self.nn['adapter'](feature_map)

    def _project_page_kv(self, adapter_output: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        Projects page-level encoder embeddings once per cross-attention layer.
        """
        b_page, s_y, _ = adapter_output.shape
        page_kv = []
        for module in self.nn['decoder'].modules():
            if isinstance(module, TransformerCrossAttentionLayer):
                attn = module.attn
                k = attn.k_proj(adapter_output).view(b_page, s_y, attn.num_kv_heads, attn.head_dim).transpose(1, 2).contiguous()
                v = attn.v_proj(adapter_output).view(b_page, s_y, attn.num_kv_heads, attn.head_dim).transpose(1, 2).contiguous()
                page_kv.append((k, v))
        return page_kv

    def _line_encoder_caches(self,
                             page_kv: list[tuple[torch.Tensor, torch.Tensor]],
                             line_embeddings: torch.Tensor,
                             start: int = 0,
                             end: Optional[int] = None) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        Combines pre-projected page K/Vs with additive per-line prompt K/Vs.
        """
        b = line_embeddings.shape[0]
        cross_layers = [m.attn for m in self.nn['decoder'].modules() if isinstance(m, TransformerCrossAttentionLayer)]
        caches = []
        for attn, (k_page, v_page) in zip(cross_layers, page_kv):
            emb = line_embeddings.to(attn.k_proj.weight.dtype)
            k_line = F.linear(emb, attn.k_proj.weight).view(b, attn.num_kv_heads, 1, attn.head_dim)
            v_line = F.linear(emb, attn.v_proj.weight).view(b, attn.num_kv_heads, 1, attn.head_dim)
            kp = k_page if len(k_page) == 1 else k_page[start:end]
            vp = v_page if len(v_page) == 1 else v_page[start:end]
            k = kp + k_line.to(kp.dtype)
            if attn.k_norm is not None:
                k = attn.k_norm(k)
            v = vp + v_line.to(vp.dtype)
            caches.append((k, v))
        return caches

    def prepare_for_inference(self, config: 'Config'):
        """
        Configures the model for inference.
        """
        if not isinstance(config, PartyRecognitionInferenceConfig):
            upgraded = PartyRecognitionInferenceConfig()
            upgraded.__dict__.update(config.__dict__)
            config = upgraded

        self._inf_config = config
        self.eval()
        self._fabric = Fabric(accelerator=config.accelerator,
                              devices=config.device,
                              precision=config.precision)
        self.nn = self._fabric.to_device(self._fabric._precision.convert_module(self.nn))
        self.m_dtype = next(self.parameters()).dtype
        self.im_transforms = get_default_transforms(self.user_metadata['image_size'], dtype=self.m_dtype)

    def page_image(self, im: Image.Image) -> torch.Tensor:
        """
        Resizes an RGB page image to ``image_size`` as a ``(3, H, W)`` uint8 tensor.
        """
        height, width = self.user_metadata['image_size']
        rgb = im.convert('RGB')
        if rgb.size != (width, height):
            rgb = rgb.resize((width, height), Image.BILINEAR)
        return torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).contiguous()

    @torch.inference_mode()
    def predict(self, im: Image.Image, segmentation: 'Segmentation') -> Generator['ocr_record', None, None]:
        if not hasattr(self, '_inf_config'):
            self.prepare_for_inference(PartyRecognitionInferenceConfig())
        if not segmentation.lines:
            return
        config = self._inf_config
        if config.prompt_mode == 'curves' and segmentation.type == 'bbox':
            raise ValueError('Prompt mode set to curves but segmentation is of bounding box type.')
        prompt_mode = config.prompt_mode or ('curves' if segmentation.type == 'baselines' else 'boxes')

        records = [None] * len(segmentation.lines)
        valid = []
        for idx, line in enumerate(segmentation.lines):
            geom = line_geometry(line, im.size)
            line_data = geom['curve'] if prompt_mode == 'curves' else geom['bbox']
            if line_data is None:
                if config.raise_on_error:
                    raise ValueError(f'Invalid {prompt_mode} prompt geometry for line {line.id}.')
                logger.warning(f'Invalid prompt for line {line.id}; skipping.')
                records[idx] = make_ocr_record(line, [], 1)
                continue
            valid.append((idx, _line_span(line, line_data, prompt_mode, im.size), line_data))

        if valid:
            if config.batch_size > 1 and len(valid) > config.batch_size:
                valid.sort(key=lambda item: item[1])
            device = next(self.nn.parameters()).device
            image_input = self.page_image(im).unsqueeze(0).to(device)
            indices = [item[0] for item in valid]
            lines = torch.tensor([item[2] for item in valid], device=device).view(-1, 4, 2)
            languages = ([segmentation.lines[i].language or segmentation.language or None for i in indices]
                         if config.add_lang_token else None)
            with self._fabric.autocast():
                preds = list(self.predict_string(encoder_input=image_input,
                                                 curves=lines if prompt_mode == 'curves' else None,
                                                 boxes=lines if prompt_mode == 'boxes' else None,
                                                 languages=languages,
                                                 batch_size=config.batch_size,
                                                 max_generated_tokens=config.max_generated_tokens))
            for idx, (pred_text, pred_confs, pred_langs) in zip(indices, preds):
                decoded = [(ch, i, i, conf) for i, (ch, conf) in enumerate(zip(pred_text, pred_confs))]
                records[idx] = make_ocr_record(segmentation.lines[idx], decoded, len(decoded),
                                               languages=pred_langs or None)
        yield from records

    @torch.inference_mode()
    def predict_tokens(self,
                       encoder_input: torch.Tensor,
                       curves: Optional[torch.FloatTensor] = None,
                       boxes: Optional[torch.FloatTensor] = None,
                       languages: Optional[list[Optional[list[str]]]] = None,
                       *,
                       batch_size: Optional[int] = None,
                       max_generated_tokens: Optional[int] = None) -> Generator[tuple[torch.Tensor, torch.Tensor], None, None]:
        """
        Predicts token IDs and confidences from an input page image and line
        prompts.

        Args:
            encoder_input: Image input for the encoder with shape ``1 x c x h x w``
                           (normalized float or 8-bit uint8).
            curves: Curves to be embedded and added to the encoder embeddings (``n x 4 x 2``)
            boxes: Boxes to be embedded and added to the encoder embeddings (``n x 4 x 2``)
            languages: Optional per-line language conditioning (list of ISO-639-3
                       codes per line, or ``None``).
            batch_size: Lines decoded in parallel per step.
            max_generated_tokens: Maximum generated tokens per line after prompts.

        Yields:
            ``(labels, confidences)`` tensors of shape ``(bsz, s)`` with BOS/EOS
            and forced prompt tokens stripped and positions from EOS onward
            padded with zeros.
        """
        if curves is not None and boxes is not None:
            raise ValueError('`curves` and `boxes` are mutually exclusive.')
        if curves is None and boxes is None:
            raise ValueError('One of `curves` or `boxes` needs to be set.')

        line_pos = curves if curves is not None else boxes
        n_lines = line_pos.size(0)
        if languages is not None and len(languages) != n_lines:
            raise ValueError(f'`languages` must contain one entry per line '
                             f'({n_lines}); got {len(languages)}.')

        config = getattr(self, '_inf_config', None)
        if batch_size is None:
            batch_size = config.batch_size if config is not None else PartyRecognitionInferenceConfig().batch_size
        if max_generated_tokens is None:
            max_generated_tokens = (config.max_generated_tokens if config is not None
                                    else PartyRecognitionInferenceConfig().max_generated_tokens)

        adapter_output = self.forward_encoder_embeddings(encoder_input)
        page_kv = self._project_page_kv(adapter_output)
        line_prompts = [self.tokenizer.encode('',
                                              langs=languages[i] if languages is not None else None,
                                              add_bos=False,
                                              add_eos=False)
                        for i in range(n_lines)]

        for start in range(0, n_lines, batch_size):
            end = min(start + batch_size, n_lines)
            batch = line_pos[start:end]
            line_embeddings = self.nn['line_embedding'](curves=batch if curves is not None else None,
                                                        boxes=batch if boxes is not None else None)
            encoder_caches = self._line_encoder_caches(page_kv, line_embeddings, start, end)
            yield self.nn['decoder'].generate(bos_id=self.tokenizer.bos_id,
                                              eos_id=self.tokenizer.eos_id,
                                              prompts=line_prompts[start:end],
                                              max_generated_tokens=max_generated_tokens,
                                              encoder_caches=encoder_caches)

    @torch.inference_mode()
    def predict_string(self,
                       encoder_input: torch.FloatTensor,
                       curves: Optional[torch.FloatTensor] = None,
                       boxes: Optional[torch.FloatTensor] = None,
                       languages: Optional[list[Optional[list[str]]]] = None,
                       *,
                       batch_size: Optional[int] = None,
                       max_generated_tokens: Optional[int] = None) -> Generator[tuple[str, list[float], list[str]], None, None]:
        """
        Predicts decoded strings, per-character confidences, and predicted
        languages from an input page image and line prompts.
        """
        for preds, confs in self.predict_tokens(encoder_input=encoder_input,
                                                curves=curves,
                                                boxes=boxes,
                                                languages=languages,
                                                batch_size=batch_size,
                                                max_generated_tokens=max_generated_tokens):
            for pred, conf in zip(preds, confs):
                mask = pred != 0
                yield self.tokenizer.decode_with_confs(pred[mask], conf[mask])
