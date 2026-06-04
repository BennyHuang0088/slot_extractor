from __future__ import annotations

from collections import Counter

import torch
from torch.utils.data import WeightedRandomSampler


def build_domain_balanced_sampler(records, num_samples: int | None = None) -> WeightedRandomSampler:
    domains = [row["domain"] for row in records]
    counts = Counter(domains)
    weights = [1.0 / counts[domain] for domain in domains]
    sample_count = len(weights) if num_samples is None else num_samples
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=sample_count,
        replacement=True,
    )
