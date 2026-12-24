import numpy as np
import torch
from torch.utils.data import Dataset


class ImageArrayDataset(Dataset):
    def __init__(self, images: np.ndarray) -> None:
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError(
                "Images must be a 4-D array shaped (count, height, width, 3)"
            )

        self.images = torch.from_numpy(images).permute(0, 3, 1, 2).float()
        self.images = 2.0 * self.images / 255.0 - 1.0

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.images[index]

    def __len__(self) -> int:
        return len(self.images)
