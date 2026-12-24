import numpy as np
import torch

from auto_encoder.dataset import ImageArrayDataset
from auto_encoder.model import ConvAutoencoder


def test_model_reconstructs_input_shape() -> None:
    model = ConvAutoencoder()
    images = torch.rand(2, 3, 16, 16)

    reconstructed = model(images)

    assert reconstructed.shape == images.shape


def test_dataset_normalizes_and_changes_channel_order() -> None:
    images = np.full((2, 16, 16, 3), 255, dtype=np.uint8)
    dataset = ImageArrayDataset(images)

    assert dataset[0].shape == (3, 16, 16)
    assert torch.equal(dataset[0], torch.ones(3, 16, 16))
