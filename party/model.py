#
# Copyright 2024 Benjamin Kiessling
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
Training loop interception helpers
"""
import torch
import logging
import math
import torch.nn.functional as F

from copy import deepcopy
from torch import nn

from torchmetrics.aggregation import MeanMetric
from typing import Optional, TYPE_CHECKING
from lightning.pytorch.callbacks import EarlyStopping
from torch.distributed import ReduceOp, all_reduce, get_world_size, is_initialized

from kraken.train.base import KrakenTrainerModule

from party.party import PartyModel
from party.dataset import PartyTextLineDataModule
from party.optim import (configure_recognition_optimizers, get_parameter_groups,
                         step_lr_scheduler, warmup_optimizer_step)
from party.page_data import normalize_text
from party.recognition_metrics import RecognitionTestScorer
from party.configs import PartyRecognitionTrainingConfig, PartyRecognitionTrainingDataConfig
from torchmetrics.text import CharErrorRate, WordErrorRate

if TYPE_CHECKING:
    from kraken.models import BaseModel

logger = logging.getLogger(__name__)


def _shift_targets(tokens: torch.Tensor, ignore_index: int) -> torch.Tensor:
    # shift the tokens to create targets
    ignore_idxs = torch.full((tokens.shape[0], 1),
                             ignore_index,
                             dtype=tokens.dtype, device=tokens.device)
    return torch.hstack((tokens[..., 1:], ignore_idxs)).reshape(-1)


@torch.compile(dynamic=False)
def model_step(model, tokens, image, curves, boxes, ignore_index):
    targets = _shift_targets(tokens, ignore_index)

    # our tokens already contain BOS/EOS tokens so we just run them
    # through the model after replacing ignored indices.
    tokens = tokens.masked_fill(tokens == ignore_index, 0)
    logits = model(tokens=tokens,
                   encoder_input=image,
                   encoder_curves=curves,
                   encoder_boxes=boxes)

    logits = logits.reshape(-1, logits.shape[-1])
    token_loss = F.cross_entropy(logits,
                                 targets,
                                 ignore_index=ignore_index,
                                 reduction='none')
    valid_mask = targets != ignore_index
    loss_sum = token_loss.masked_fill(~valid_mask, 0).sum()
    valid_count = valid_mask.sum()
    loss = loss_sum / valid_count.clamp_min(1)
    return loss, loss_sum, valid_count


def _update_loss_metric(metric: MeanMetric,
                        loss: torch.Tensor,
                        valid_count: torch.Tensor) -> None:
    metric.update(loss.detach(), weight=valid_count.detach().to(loss.dtype))


def _compute_global_mean(metric: MeanMetric) -> torch.Tensor:
    loss_sum = metric.mean_value.detach().clone()
    weight = metric.weight.detach().clone()
    if is_initialized():
        all_reduce(loss_sum, op=ReduceOp.SUM)
        all_reduce(weight, op=ReduceOp.SUM)
    return loss_sum / weight.clamp_min(1)


def _compute_combined_mean(*metrics: MeanMetric) -> torch.Tensor:
    if not metrics:
        raise ValueError('No metrics to combine.')
    loss_sum = metrics[0].mean_value.detach().clone()
    weight = metrics[0].weight.detach().clone()
    for m in metrics[1:]:
        loss_sum = loss_sum + m.mean_value.detach()
        weight = weight + m.weight.detach()
    if is_initialized():
        all_reduce(loss_sum, op=ReduceOp.SUM)
        all_reduce(weight, op=ReduceOp.SUM)
    return loss_sum / weight.clamp_min(1)


class PartyRecognitionModel(KrakenTrainerModule):
    """
    A LightningModule encapsulating the training setup for a text
    recognition model.
    """
    _task = 'recognition'
    _arch = 'party'
    _model_class = PartyModel
    _config_class = PartyRecognitionTrainingConfig
    _data_config_class = PartyRecognitionTrainingDataConfig
    _data_module_class = PartyTextLineDataModule

    def __init__(self,
                 config: PartyRecognitionTrainingConfig,
                 model: Optional['BaseModel'] = None):
        super().__init__()
        self.save_hyperparameters(ignore=['model'])

        if model:
            self.net = model
            if 'recognition' not in self.net.model_type:
                raise ValueError(f'Model {model} is of type {self.net.model_type} while `recognition` is expected.')
        else:
            self.net = None

        self.criterion = nn.CrossEntropyLoss()
        self.train_curves_mean = MeanMetric()
        self.train_boxes_mean = MeanMetric()
        # character/word error rates of the decoded validation lines per prompt type
        self.val_cer = nn.ModuleDict({name: CharErrorRate() for name in ('curves', 'boxes', 'all')})
        self.val_wer = nn.ModuleDict({name: WordErrorRate() for name in ('curves', 'boxes', 'all')})

        self.model_step = model_step

    def forward(self, x, curves):
        return self.net(encoder_input=x, encoder_curves=curves)

    def training_step(self, batch, batch_idx):
        loss, _, valid_count = self.model_step(self.net,
                                               batch['tokens'],
                                               batch['image'],
                                               batch['curves'],
                                               batch['boxes'],
                                               self.criterion.ignore_index)
        finite_loss = torch.isfinite(loss.detach())
        if is_initialized():
            finite_flag = finite_loss.to(dtype=torch.int32)
            all_reduce(finite_flag, op=ReduceOp.MIN)
            all_ranks_finite = bool(finite_flag.item())
        else:
            all_ranks_finite = bool(finite_loss.item())

        if not all_ranks_finite:
            sample_index = batch.get('index', 'unknown')
            if not bool(finite_loss.item()):
                logger.warning(f'NaN/Inf loss detected at batch {batch_idx}, sample {sample_index}, rank {self.global_rank}; skipping optimizer signal for this batch')
            zero_loss = loss.new_zeros(())
            for parameter in self.net.parameters():
                if parameter.requires_grad:
                    zero_loss = zero_loss + parameter.sum() * 0.0
            loss = zero_loss
        else:
            if batch['curves'] is not None:
                _update_loss_metric(self.train_curves_mean, loss, valid_count)
            else:
                _update_loss_metric(self.train_boxes_mean, loss, valid_count)

        self.log('train_loss_step',
                 loss,
                 on_step=True,
                 on_epoch=False,
                 prog_bar=True,
                 logger=True)
        return loss

    def on_train_epoch_end(self):
        self.log('train_curves_loss',
                 _compute_global_mean(self.train_curves_mean),
                 on_step=False,
                 on_epoch=True,
                 prog_bar=False,
                 logger=True)
        self.log('train_boxes_loss',
                 _compute_global_mean(self.train_boxes_mean),
                 on_step=False,
                 on_epoch=True,
                 prog_bar=False,
                 logger=True)
        self.log('train_loss',
                 _compute_combined_mean(self.train_curves_mean, self.train_boxes_mean),
                 on_step=False,
                 on_epoch=True,
                 prog_bar=True,
                 logger=True)
        self.train_curves_mean.reset()
        self.train_boxes_mean.reset()

    def _eval_batch_size(self) -> int:
        data_config = self.trainer.datamodule.hparams.data_config
        return data_config.val_batch_size or data_config.batch_size

    def validation_step(self, batch, batch_idx):
        config = self.hparams.config
        languages = batch['languages'] if config.add_lang_token else None
        batch_size = self._eval_batch_size()
        for mode in ('curves', 'boxes'):
            if batch[mode] is None:
                continue
            preds = [text for text, _, _ in self.net.predict_string(encoder_input=batch['image'],
                                                                    languages=languages,
                                                                    batch_size=batch_size,
                                                                    max_generated_tokens=config.max_generated_tokens,
                                                                    **{mode: batch[mode]})]
            for name in (mode, 'all'):
                self.val_cer[name].update(preds, batch['texts'])
                self.val_wer[name].update(preds, batch['texts'])

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            # the same metrics on every process, as computing them synchronizes
            prompt_mode = self.trainer.datamodule.hparams.data_config.prompt_mode
            for name in ('curves', 'boxes'):
                if prompt_mode in (name, 'both'):
                    self.log(f'val_{name}_accuracy', 1.0 - self.val_cer[name].compute(), on_step=False, on_epoch=True)
            accuracy = 1.0 - self.val_cer['all'].compute()
            self.log('val_accuracy', accuracy, on_step=False, on_epoch=True, prog_bar=True)
            self.log('val_word_accuracy', 1.0 - self.val_wer['all'].compute(), on_step=False, on_epoch=True)
            self.log('val_metric', accuracy, on_step=False, on_epoch=True)
            self.log('global_step', self.global_step, on_step=False, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
        for metric in (*self.val_cer.values(), *self.val_wer.values()):
            metric.reset()

    def on_test_epoch_start(self):
        self._test_scorer = RecognitionTestScorer(self.device)

    def test_step(self, batch, batch_idx):
        if batch is None:
            return
        config = self.hparams.config
        data_config = self.trainer.datamodule.hparams.data_config
        languages = batch['languages'] if config.add_lang_token else None
        preds = self.net.predict_string(encoder_input=batch['image'],
                                        curves=batch['curves'],
                                        boxes=batch['boxes'],
                                        languages=languages,
                                        batch_size=self._eval_batch_size(),
                                        max_generated_tokens=config.max_generated_tokens)
        for (pred_text, _, _), target in zip(preds, batch['texts']):
            pred_text = normalize_text(pred_text, data_config.normalization,
                                       data_config.normalize_whitespace, reorder=False)
            self._test_scorer.update(pred_text, target)

    def on_test_epoch_end(self):
        self.test_metrics = self._test_scorer.compute()

    def setup(self, stage: Optional[str] = None):
        if stage in [None, 'fit']:
            if self.net is None:
                self.net = PartyModel(image_size=self.trainer.datamodule.hparams.data_config.image_size,
                                      pretrained=not self.hparams.config.train_from_scratch)

            if self.hparams.config.freeze_encoder:
                for param in self.net.nn['encoder'].parameters():
                    param.requires_grad = False
                for param in self.net.nn['adapter'].parameters():
                    param.requires_grad = False

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        # after kraken appended this validation's metrics to the model
        checkpoint['_model_metrics'] = deepcopy(self.net.user_metadata.get('metrics', []))

    def _post_load_checkpoint(self, checkpoint: dict) -> None:
        super()._post_load_checkpoint(checkpoint)
        self.net.user_metadata['metrics'] = checkpoint.get('_model_metrics', [])

    def _build_net_from_checkpoint(self, checkpoint: dict) -> PartyModel:
        """
        Reconstructs the model from the checkpoint's configuration here and
        not in setup() as otherwise the weight loading will fail.
        """
        data_config = checkpoint['datamodule_hyper_parameters']['data_config']
        return PartyModel(image_size=data_config.image_size, pretrained=False)

    @classmethod
    def load_from_repo(cls,
                       id: str,
                       config: PartyRecognitionTrainingConfig):
        """
        Loads weights from HTRMoPo.
        """
        from htrmopo import get_model

        model_path = get_model(id) / 'model.safetensors'
        return cls.load_from_weights(path=model_path, config=config)

    def configure_callbacks(self):
        callbacks = []
        if self.hparams.config.quit == 'early':
            callbacks.append(EarlyStopping(monitor='val_metric',
                                           mode='max',
                                           patience=self.hparams.config.lag,
                                           stopping_threshold=1.0))

        return callbacks

    def configure_optimizers(self):
        world_size = get_world_size() if is_initialized() else 1
        per_rank_batches = self.trainer.datamodule.train_set.dataset.num_batches // world_size
        accumulate = max(1, self.hparams.config.accumulate_grad_batches)
        steps_per_epoch = max(1, math.ceil(per_rank_batches / accumulate))
        return configure_recognition_optimizers(self, len_train_set=steps_per_epoch)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        warmup_optimizer_step(self, optimizer, optimizer_closure)

    def lr_scheduler_step(self, scheduler, metric):
        step_lr_scheduler(self, scheduler, metric)
