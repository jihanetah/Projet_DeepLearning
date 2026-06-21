"""Chargement du dataset Fashion-MNIST."""

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from config import DATA_DIR, SEED


def get_train_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


def get_inference_transform():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


def get_fashion_loaders(batch_size=64, download=True):
    transform = get_train_transform()

    train_full = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=True,
        download=download,
        transform=transform,
    )
    test_set = datasets.FashionMNIST(
        root=str(DATA_DIR),
        train=False,
        download=download,
        transform=transform,
    )

    train_set, val_set = random_split(
        train_full,
        [50000, 10000],
        generator=__import__("torch").Generator().manual_seed(SEED),
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    test_loader = DataLoader(test_set, batch_size=batch_size)

    return train_loader, val_loader, test_loader
