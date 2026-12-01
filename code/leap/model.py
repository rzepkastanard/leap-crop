import torch
from torch import nn
from torch.nn import functional as F


class WavelengthPatchEncoder(nn.Module):
    def __init__(self, dimension: int, patch_size: int):
        super().__init__()
        if dimension < 1 or patch_size < 1:
            raise ValueError('dimension and patch_size must be positive')
        self.patch_size = patch_size
        self.patch = nn.Conv2d(1, dimension, patch_size, stride=patch_size)
        self.coordinates = nn.Sequential(nn.Linear(2, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.norm = nn.LayerNorm(dimension)

    def forward(self, images: torch.Tensor, centres: torch.Tensor, widths: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError('Expected images with shape N,C,H,W')
        batch, bands, height, width = images.shape
        if height < self.patch_size or width < self.patch_size:
            raise ValueError('Image is smaller than the spatial patch')
        if centres.shape != (batch, bands) or widths.shape != (batch, bands) or mask.shape != (batch, bands):
            raise ValueError('Band metadata and mask must have shape N,C')
        if not torch.all(mask.any(dim=1)):
            raise ValueError('Every sample needs an acquired band')
        x = self.patch(images.reshape(batch * bands, 1, height, width)).mean(dim=(-1, -2))
        x = x.reshape(batch, bands, -1)
        coord = torch.stack((centres / 1000., widths / 1000.), dim=-1)
        tokens = self.norm(x + self.coordinates(coord))
        active = mask.to(tokens.dtype).unsqueeze(-1)
        return (tokens * active).sum(dim=1) / active.sum(dim=1)


class CumulativeLink(nn.Module):
    def __init__(self, dimension: int, grade_count: int):
        super().__init__()
        if dimension < 1 or grade_count < 2:
            raise ValueError('A positive dimension and at least two grades are required')
        self.score = nn.Linear(dimension, 1)
        self.base_threshold = nn.Parameter(torch.zeros(1))
        self.threshold_increments = nn.Parameter(torch.zeros(grade_count - 2))

    def thresholds(self) -> torch.Tensor:
        offsets = torch.cat((self.base_threshold.new_zeros(1), F.softplus(self.threshold_increments)))
        return self.base_threshold + offsets.cumsum(dim=0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        cumulative = torch.sigmoid(self.thresholds() - self.score(features))
        left = torch.cat((torch.zeros_like(cumulative[..., :1]), cumulative), dim=-1)
        right = torch.cat((cumulative, torch.ones_like(cumulative[..., :1])), dim=-1)
        return right - left


class OrdinalPatchModel(nn.Module):
    def __init__(self, dimension: int, patch_size: int, grade_count: int):
        super().__init__()
        self.encoder = WavelengthPatchEncoder(dimension, patch_size)
        self.ordinal = CumulativeLink(dimension, grade_count)

    def forward(self, images: torch.Tensor, centres: torch.Tensor, widths: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.ordinal(self.encoder(images, centres, widths, mask))


def ordinal_nll(probabilities: torch.Tensor, grades: torch.Tensor) -> torch.Tensor:
    if probabilities.ndim != 2 or grades.shape != probabilities.shape[:1]:
        raise ValueError('Invalid probability or grade shape')
    if torch.any(grades < 1) or torch.any(grades > probabilities.shape[1]):
        raise ValueError('grades must lie in 1..K')
    chosen = probabilities.gather(1, (grades - 1).unsqueeze(1)).squeeze(1)
    return -chosen.clamp_min(torch.finfo(probabilities.dtype).tiny).log().mean()
