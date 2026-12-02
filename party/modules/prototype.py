import torch
import torch.nn.functional as F

from torch import nn


class PrototypeHead(nn.Module):
    """
    Output head based on scaled cosine similarity against class prototypes.

    Prototypes share the underlying parameter table with the decoder token
    embedding via :meth:`tie_embeddings`. The temperature is a learnable
    scalar, clamped at use time to keep logits in a numerically sane range.
    The ArcFace ``margin`` is applied by the training loss.
    """
    def __init__(self,
                 embed_dim: int,
                 vocab_size: int,
                 temperature_init: float = 10.0,
                 margin: float = 0.0):
        super().__init__()
        self.prototypes = nn.Embedding(vocab_size, embed_dim)
        self.temperature = nn.Parameter(torch.tensor(float(temperature_init)))
        self.margin = float(margin)
        self._eval_cache: tuple | None = None

    def train(self, mode: bool = True):
        if mode:
            self._eval_cache = None
        return super().train(mode)

    def _apply(self, fn, recurse: bool = True):
        self._eval_cache = None
        return super()._apply(fn, recurse=recurse)

    def clamped_temperature(self) -> torch.Tensor:
        return self.temperature.clamp(1.0, 100.0)

    def tie_embeddings(self, embeddings: nn.Embedding):
        if embeddings.embedding_dim != self.prototypes.embedding_dim:
            raise ValueError(
                f'Embedding dimension mismatch: expected {self.prototypes.embedding_dim}, '
                f'got {embeddings.embedding_dim}'
            )
        self.prototypes = embeddings
        self._eval_cache = None

    def _scaled_prototypes_t(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        w = self.prototypes.weight
        t = self.temperature
        key = (id(w), w._version, id(t), t._version, dtype, device)
        if self._eval_cache is not None and self._eval_cache[0] == key:
            return self._eval_cache[1]
        proto_norm = F.normalize(w, p=2, dim=-1, eps=1e-8).to(dtype=dtype, device=device)
        temp = self.clamped_temperature().to(dtype=dtype, device=device)
        scaled_t = (temp * proto_norm).transpose(0, 1).contiguous()
        self._eval_cache = (key, scaled_t)
        return scaled_t

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden_norm = F.normalize(hidden, p=2, dim=-1, eps=1e-8)
        if not self.training and not torch.is_grad_enabled():
            return torch.matmul(hidden_norm, self._scaled_prototypes_t(hidden_norm.dtype, hidden_norm.device))
        proto_norm = F.normalize(self.prototypes.weight, p=2, dim=-1, eps=1e-8)
        temperature = self.clamped_temperature().to(dtype=hidden_norm.dtype, device=hidden_norm.device)
        return temperature * torch.matmul(hidden_norm, proto_norm.transpose(0, 1).to(hidden_norm.dtype))
