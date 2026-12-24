import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from .dataset import ImageArrayDataset
from .model import ConvAutoencoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a convolutional autoencoder")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def train() -> None:
    args = parse_args()
    train_array = np.load(args.train_data)
    if args.limit is not None:
        train_array = train_array[:args.limit]

    dataset = ImageArrayDataset(train_array)
    sampler = RandomSampler(dataset)
    dataloader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.batch_size,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_loss = float("inf")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for images in tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}"):
            images = images.to(device)
            optimizer.zero_grad()
            reconstructed = model(images)
            loss = criterion(reconstructed, images)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        mean_loss = float(np.mean(losses))
        print(f"Epoch: {epoch + 1}, loss: {mean_loss:.6f}")
        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(model.state_dict(), args.output_dir / "best_model.pt")

    torch.save(model.state_dict(), args.output_dir / "last_model.pt")


if __name__ == "__main__":
    train()
