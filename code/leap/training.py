import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import PatchDataset
from .model import OrdinalPatchModel, ordinal_nll


@dataclass(frozen=True)
class TrainingOptions:
    grade_count: int
    dimension: int
    patch_size: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    epochs: int
    seed: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(archive: str | Path, options: TrainingOptions, destination: str | Path) -> list[float]:
    return train_dataset(PatchDataset(archive, options.grade_count), options, destination)


def train_dataset(dataset: Dataset, options: TrainingOptions, destination: str | Path) -> list[float]:
    if options.epochs < 1 or options.batch_size < 1 or options.learning_rate <= 0 or options.weight_decay < 0:
        raise ValueError('Invalid training options')
    if len(dataset) == 0:
        raise ValueError('Dataset is empty')
    set_seed(options.seed)
    loader = DataLoader(dataset, batch_size=options.batch_size, shuffle=True)
    model = OrdinalPatchModel(options.dimension, options.patch_size, options.grade_count)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate, weight_decay=options.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=options.epochs)
    history = []
    for _ in range(options.epochs):
        total = 0.
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            mask = torch.ones_like(batch['centres_nm'], dtype=torch.bool)
            probabilities = model(batch['patch'], batch['centres_nm'], batch['fwhm_nm'], mask)
            loss = ordinal_nll(probabilities, batch['grade'])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch['grade'])
        scheduler.step()
        history.append(total / len(dataset))
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
             'options': asdict(options), 'torch_rng': torch.get_rng_state()}
    handle, temporary = tempfile.mkstemp(prefix='.training-', dir=path.parent)
    try:
        with os.fdopen(handle, 'wb') as stream:
            torch.save(state, stream)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return history
