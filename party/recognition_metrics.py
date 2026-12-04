"""Accumulates the recognition metrics reported by kraken's test."""
from collections import Counter

from torch.distributed import all_gather_object, get_world_size, is_initialized
from torchmetrics.text import CharErrorRate, WordErrorRate

from kraken.lib.dataset import compute_confusions, global_align
from kraken.train.utils import RecognitionTestMetrics


def _gather_test_state(state):
    if not is_initialized() or get_world_size() == 1:
        return [state]
    shards = [None] * get_world_size()
    all_gather_object(shards, state)
    return shards


class RecognitionTestScorer:
    def __init__(self, device):
        self._cer = CharErrorRate().to(device)
        self._cer_ci = CharErrorRate().to(device)
        self._wer = WordErrorRate().to(device)
        for metric in (self._cer, self._cer_ci, self._wer):
            # Ranks with no usable pages still participate in the reduction.
            metric.update([], [])
        self._characters = Counter()
        self._errors = 0
        self._aligned_target = []
        self._aligned_prediction = []

    def update(self, prediction: str, target: str) -> tuple[list[str], list[str]]:
        errors, aligned_target, aligned_prediction = global_align(target, prediction)
        self._characters.update(target)
        self._errors += errors
        self._aligned_target.extend(aligned_target)
        self._aligned_prediction.extend(aligned_prediction)
        self._cer.update(prediction, target)
        self._cer_ci.update(prediction.lower(), target.lower())
        self._wer.update(prediction, target)
        return aligned_target, aligned_prediction

    def compute(self) -> RecognitionTestMetrics:
        confusions, scripts, insertions, deletes, substitutions = compute_confusions(
            self._aligned_target, self._aligned_prediction)
        # TorchMetrics reduces the edit rates. Gather the remaining counts
        # once per rank, after reducing the alignments to confusion counters.
        local = RecognitionTestMetrics(character_counts=self._characters,
                                       num_errors=self._errors,
                                       cer=1.0 - float(self._cer.compute()),
                                       wer=1.0 - float(self._wer.compute()),
                                       case_insensitive_cer=1.0 - float(self._cer_ci.compute()),
                                       confusions=confusions,
                                       scripts=scripts,
                                       insertions=insertions,
                                       deletes=deletes,
                                       substitutions=substitutions)
        total, *other_ranks = _gather_test_state(local)
        for report in other_ranks:
            total.character_counts.update(report.character_counts)
            total.num_errors += report.num_errors
            total.confusions.update(report.confusions)
            total.scripts.update(report.scripts)
            total.insertions += report.insertions
            total.deletes.update(report.deletes)
            total.substitutions.update(report.substitutions)
        return total
