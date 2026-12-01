import csv
import re
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

from .data import FIVE_BAND


RASTER_CLASSES = {
    0: 'Unlabeled',
    1: 'Others',
    2: 'Low-severity',
    3: 'High-severity',
    4: 'Healthy',
}


def _files_by_patch(folder: Path, prefix: str) -> dict[str, Path]:
    if not folder.is_dir():
        raise ValueError(f'Missing directory: {folder.name}')
    result = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in ('.tif', '.tiff'):
            continue
        match = re.fullmatch(rf'{prefix}_patch_(\d+)\.tiff?', path.name, flags=re.IGNORECASE)
        if match is None:
            raise ValueError(f'Unexpected raster filename: {path.name}')
        patch_id = str(int(match.group(1)))
        if patch_id in result:
            raise ValueError(f'Duplicate patch ID: {patch_id}')
        result[patch_id] = path
    return result


def _read_tiff(path: Path) -> tuple[np.ndarray, str]:
    with tifffile.TiffFile(path) as image:
        if len(image.series) != 1:
            raise ValueError(f'Expected one image series: {path.name}')
        return image.asarray(), image.series[0].axes


def _image_chw(path: Path) -> np.ndarray:
    data, axes = _read_tiff(path)
    if data.ndim != 3 or len(axes) != 3 or axes.count('Y') != 1 or axes.count('X') != 1:
        raise ValueError(f'Expected a three-dimensional raster: {path.name}')
    band_axis = next(i for i, axis in enumerate(axes) if axis not in ('Y', 'X'))
    if data.shape[band_axis] != 5:
        raise ValueError(f'Expected the five-band D1 raster: {path.name}')
    data = np.transpose(data, (band_axis, axes.index('Y'), axes.index('X'))).astype(np.float32)
    if not np.isfinite(data).all():
        raise ValueError(f'Non-finite raster values: {path.name}')
    return np.ascontiguousarray(data)


def _mask_hw(path: Path, shape: tuple[int, int]) -> np.ndarray:
    data, axes = _read_tiff(path)
    if axes != 'YX' or data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f'Invalid mask shape or values: {path.name}')
    if not np.all(np.isin(data, list(RASTER_CLASSES))):
        raise ValueError(f'Unknown segmentation class: {path.name}')
    return data.astype(np.int64)


class RiceBLBDataset(Dataset):
    def __init__(self, d1: str | Path, split: str):
        if split not in {'train', 'val', 'test'}:
            raise ValueError('split must be train, val or test')
        self.split = split
        root = Path(d1)
        images = _files_by_patch(root / split, 'image')
        masks = _files_by_patch(root / f'{split}_labels', 'label')
        if not images:
            raise ValueError('No image patches were found')
        if images.keys() != masks.keys():
            raise ValueError('Image and mask patch IDs do not match')
        self.patches = [(key, images[key], masks[key]) for key in sorted(images, key=int)]

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        patch_id, image_path, mask_path = self.patches[index]
        image = _image_chw(image_path)
        mask = _mask_hw(mask_path, image.shape[1:])
        return {'patch_id': patch_id, 'split': self.split, 'patch': torch.from_numpy(image),
                'mask': torch.from_numpy(mask),
                'centres_nm': torch.tensor(FIVE_BAND.centres_nm, dtype=torch.float32),
                'fwhm_nm': torch.tensor(FIVE_BAND.fwhm_nm, dtype=torch.float32)}


class RiceBLBOrdinalDataset(Dataset):
    def __init__(self, d1: str | Path, split: str, annotations: str | Path, grade_count: int):
        if grade_count < 2:
            raise ValueError('grade_count must be at least two')
        self.data = RiceBLBDataset(d1, split)
        available = {item[0]: i for i, item in enumerate(self.data.patches)}
        self.selected = []
        seen = set()
        with open(annotations, newline='', encoding='utf-8-sig') as stream:
            rows = csv.DictReader(stream)
            if rows.fieldnames is None or not {'patch_id', 'grade'} <= set(rows.fieldnames):
                raise ValueError('Annotation CSV needs patch_id and grade columns')
            for row in rows:
                if not row['patch_id'].isdigit() or not row['grade'].isdigit():
                    raise ValueError('Patch IDs and grades must be nonnegative integers')
                patch_id = str(int(row['patch_id']))
                grade = int(row['grade'])
                if patch_id not in available or patch_id in seen or not 1 <= grade <= grade_count:
                    raise ValueError(f'Invalid or duplicate annotation for patch {patch_id}')
                seen.add(patch_id)
                self.selected.append((available[patch_id], grade))
        if not self.selected:
            raise ValueError('No ordinal annotations were found')

    def __len__(self) -> int:
        return len(self.selected)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        source_index, grade = self.selected[index]
        item = self.data[source_index]
        item['grade'] = torch.tensor(grade, dtype=torch.long)
        return item
