import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, SequentialSampler

from .dataset import ImageArrayDataset
from .model import ConvAutoencoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score images with an autoencoder")
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def infer() -> None:
    args = parse_args()
    test_array = np.load(args.test_data)
    if args.limit is not None:
        test_array = test_array[:args.limit]

    dataset = ImageArrayDataset(test_array)
    sampler = SequentialSampler(dataset)
    dataloader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.batch_size,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvAutoencoder().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    criterion = nn.MSELoss(reduction="none")
    scores = []
    with torch.no_grad():
        for images in dataloader:
            images = images.to(device)
            reconstructed = model(images)
            losses = criterion(reconstructed, images).sum(dim=(1, 2, 3))
            scores.append(torch.sqrt(losses).cpu())

    anomaly_scores = torch.cat(scores).numpy().reshape(-1, 1)
    predictions = pd.DataFrame(anomaly_scores, columns=["Predicted"])
    predictions.to_csv(args.output, index_label="Id")


if __name__ == "__main__":
    infer()
