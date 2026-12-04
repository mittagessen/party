# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Tuple

import torch
from torch import nn


class KVCache(nn.Module):
    """
    Standalone ``nn.Module`` containing a kv-cache to cache past key and values during inference.

    Args:
        batch_size (int): batch size model will be run with
        max_seq_len (int): maximum sequence length model will be run with
        num_kv_heads (int): number of key/value heads.
        head_dim (int): per-attention head embedding dimension
        dtype (torch.dtype): dtype for the caches
    """

    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        cache_shape = (batch_size, num_kv_heads, max_seq_len, head_dim)
        self.register_buffer(
            "k_cache", torch.zeros(cache_shape, dtype=dtype), persistent=False
        )
        self.register_buffer(
            "v_cache", torch.zeros(cache_shape, dtype=dtype), persistent=False
        )
        self.batch_size = batch_size
        self._size = 0

    @classmethod
    def from_tensors(cls, k: torch.Tensor, v: torch.Tensor) -> "KVCache":
        """Wrap precomputed ``(batch_size, num_kv_heads, seq_len, head_dim)`` tensors."""
        cache = cls.__new__(cls)
        nn.Module.__init__(cache)
        cache.register_buffer("k_cache", k, persistent=False)
        cache.register_buffer("v_cache", v, persistent=False)
        cache.batch_size = k.shape[0]
        cache._size = k.shape[2]
        return cache

    def reset(self) -> None:
        """Reset the cache position to zero."""
        self.k_cache.zero_()
        self.v_cache.zero_()
        self._size = 0

    @property
    def size(self) -> int:
        return self._size

    def get(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the populated prefix ``[0, size)`` of the cache."""
        return self.k_cache[:batch_size, :, :self._size], self.v_cache[:batch_size, :, :self._size]

    def update(
        self, k_val: torch.Tensor, v_val: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update KV cache with the new ``k_val``, ``v_val`` and return the populated prefix."""
        bsz, _, seq_len, _ = k_val.shape
        if bsz > self.k_cache.shape[0]:
            raise ValueError(
                f"The current cache has been setup with a batch size of {self.k_cache.shape[0]}"
                f", but found new key tensors with batch size {k_val.shape[0]}!"
            )

        end = self._size + seq_len
        assert end <= self.k_cache.shape[2]
        self.k_cache[:bsz, :, self._size:end] = k_val.to(self.k_cache.dtype)
        self.v_cache[:bsz, :, self._size:end] = v_val.to(self.v_cache.dtype)
        self._size = end
        return self.k_cache[:bsz, :, :end], self.v_cache[:bsz, :, :end]
