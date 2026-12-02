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
Shared optimizer and learning-rate scheduler configuration for party and fête.
"""
import logging
import math
from typing import Any, Optional

from torch import nn
from torch.optim import lr_scheduler

from kraken.train.optim import MuonWithAuxAdam, get_parameter_groups as _kraken_parameter_groups
from kraken.train.utils import configure_optimizer_and_lr_scheduler

logger = logging.getLogger(__name__)


def get_parameter_groups(model: nn.Module,
                         base_lr: Optional[float] = None,
                         encoder_lr_scale: float = 1.0,
                         encoder_prefix: str = 'nn.backbone.') -> list[dict[str, Any]]:
    """
    Splits trainable parameters into Muon (hidden 2-D linear weights) and
    AdamW (embeddings, output heads, and non-decayed 1-D parameters) groups,
    with optional discriminative learning-rate scaling for the vision encoder.
    """
    groups = _kraken_parameter_groups(model, base_lr=base_lr)
    if groups and groups[0]['use_muon']:
        muon = groups[0]
        keep = [not n.startswith('nn.decoder.output.') for n in muon['param_names']]
        if not all(keep):
            excluded_params = [p for p, k in zip(muon['params'], keep) if not k]
            excluded_names = [n for n, k in zip(muon['param_names'], keep) if not k]
            muon['params'] = [p for p, k in zip(muon['params'], keep) if k]
            muon['param_names'] = [n for n, k in zip(muon['param_names'], keep) if k]
            decay = next((g for g in groups[1:] if g['name'] == 'adamw_decay'), None)
            if decay is not None:
                decay['params'] = excluded_params + decay['params']
                decay['param_names'] = excluded_names + decay['param_names']
            else:
                groups.insert(1, {'params': excluded_params, 'param_names': excluded_names,
                                  'name': 'adamw_decay', 'use_muon': False})
            groups = [g for g in groups if g['params']]

    if encoder_lr_scale != 1.0 and base_lr is not None:
        split = []
        for group in groups:
            inside = [n.startswith(encoder_prefix) for n in group['param_names']]
            for flag, suffix in ((False, ''), (True, '_encoder')):
                params = [p for p, i in zip(group['params'], inside) if i == flag]
                if params:
                    split.append({**group,
                                  'params': params,
                                  'name': group['name'] + suffix,
                                  'param_names': [n for n, i in zip(group['param_names'], inside) if i == flag],
                                  **({'lr': base_lr * encoder_lr_scale} if flag else {})})
        groups = split
    return groups


def configure_recognition_optimizers(module, len_train_set: int, encoder_lr_scale: float = 1.0):
    config = module.hparams.config
    if config.optimizer != 'AdamW+Muon':
        return configure_optimizer_and_lr_scheduler(
            config,
            [p for p in module.net.parameters() if p.requires_grad],
            len_train_set=len_train_set,
            loss_tracking_mode='max',
        )
    if config.schedule not in ('cosine', 'constant'):
        raise ValueError(f'Learning rate schedule {config.schedule!r} is not supported with the AdamW+Muon '
                         'optimizer. Use `cosine` or `constant`, or select a different optimizer.')
    groups = get_parameter_groups(module.net, base_lr=config.lrate, encoder_lr_scale=encoder_lr_scale)
    for group in groups:
        logger.info(f"optimizer group '{group['name']}': {sum(p.numel() for p in group['params']):,} params "
                    f"(muon={group['use_muon']})")
    optimizer = MuonWithAuxAdam(groups, lr=config.lrate, weight_decay=config.weight_decay, momentum=config.momentum)
    warmup = max(int(config.warmup or 0), 0)
    if config.schedule == 'constant' and not warmup:
        return optimizer
    total = max(int(module.trainer.estimated_stepping_batches), 1)
    floor = config.cos_min_lr / config.lrate

    def schedule(step):
        if warmup and step < warmup:
            return step / float(max(1, warmup))
        if config.schedule == 'constant':
            return 1.0
        progress = min(1.0, max(0.0, (step - warmup) / float(max(1, total - warmup))))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return {'optimizer': optimizer,
            'lr_scheduler': {'scheduler': lr_scheduler.LambdaLR(optimizer, schedule), 'interval': 'step'}}


def warmup_optimizer_step(module, optimizer, optimizer_closure) -> None:
    optimizer.step(closure=optimizer_closure)
    config = module.hparams.config
    if config.optimizer == 'AdamW+Muon':
        return
    if config.warmup and module.trainer.global_step < config.warmup:
        scale = min(1.0, float(module.trainer.global_step + 1) / config.warmup)
        for group in optimizer.param_groups:
            group['lr'] = scale * config.lrate


def step_lr_scheduler(module, scheduler, metric) -> None:
    config = module.hparams.config
    if config.optimizer == 'AdamW+Muon':
        scheduler.step()
        return
    if not config.warmup or module.trainer.global_step >= config.warmup:
        if isinstance(scheduler, lr_scheduler.OneCycleLR):
            scheduler.step()
        elif module.trainer.is_last_batch:
            scheduler.step() if metric is None else scheduler.step(metric)
