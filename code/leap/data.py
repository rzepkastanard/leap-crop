from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class BandMetadata:
    centres_nm: tuple[float, ...]
    fwhm_nm: tuple[float, ...]

    def validate(self) -> None:
        if not self.centres_nm or len(self.centres_nm) != len(self.fwhm_nm):
            raise ValueError('Band centres and widths must have the same nonzero length')
        if any(x <= 0 or not np.isfinite(x) for x in self.centres_nm + self.fwhm_nm):
            raise ValueError('Band metadata must be finite and positive')
        if len(set(self.centres_nm)) != len(self.centres_nm):
            raise ValueError('Band centres must be unique')


FIVE_BAND = BandMetadata((450., 560., 650., 730., 840.), (32., 32., 32., 32., 52.))


class PatchDataset(Dataset):
    def __init__(self, archive: str | Path, grade_count: int):
        if grade_count < 2:
            raise ValueError('At least two ordinal grades are required')
        with np.load(archive, allow_pickle=False) as data:
            self.patches = np.asarray(data['patches'], dtype=np.float32)
            labels = np.asarray(data['grades'])
            self.centres = np.asarray(data['centres_nm'], dtype=np.float32)
            self.widths = np.asarray(data['fwhm_nm'], dtype=np.float32)
        if self.patches.ndim != 4 or min(self.patches.shape) < 1:
            raise ValueError('patches must have shape N,C,H,W')
        if labels.ndim != 1 or labels.shape[0] != self.patches.shape[0]:
            raise ValueError('grades must contain one entry per patch')
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError('grades must be integers')
        self.grades = labels.astype(np.int64)
        if np.any(self.grades < 1) or np.any(self.grades > grade_count):
            raise ValueError('grades must lie in 1..K')
        if not np.isfinite(self.patches).all():
            raise ValueError('patches must be finite')
        metadata = BandMetadata(tuple(self.centres.tolist()), tuple(self.widths.tolist()))
        metadata.validate()
        if len(self.centres) != self.patches.shape[1]:
            raise ValueError('The number of bands must match band metadata')

    def __len__(self) -> int:
        return len(self.grades)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            'patch': torch.from_numpy(self.patches[index].copy()),
            'grade': torch.tensor(self.grades[index], dtype=torch.long),
            'centres_nm': torch.from_numpy(self.centres.copy()),
            'fwhm_nm': torch.from_numpy(self.widths.copy()),
        }
