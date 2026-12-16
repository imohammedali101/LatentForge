"""Fashion-MNIST loading, preprocessing and the train/validation split.

- Pixels are scaled to [0, 1] (required for the Bernoulli / BCE likelihood).
- 5,000 training images are held out as a validation set, chosen with the
  group seed so the split is reproducible.
- The test set is returned separately and must only be used for final numbers.
"""
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

SEED = 1628  # group seed s: last four digits of smallest ID (19101628)
VAL_SIZE = 5000


def build_transform(image_size: int = 28):
    """ToTensor() converts uint8 [0,255] -> float32 [0,1], shape (1, H, W).

    image_size=14 is the optional downsampling for CPU-only groups
    (state it clearly in the report if used).
    """
    steps = []
    if image_size != 28:
        steps.append(transforms.Resize((image_size, image_size), antialias=True))
    steps.append(transforms.ToTensor())
    return transforms.Compose(steps)


def get_datasets(seed: int = SEED, val_size: int = VAL_SIZE, root: str = "data",
                 image_size: int = 28, download: bool = True):
    """Return (train_set, val_set, test_set)."""
    tf = build_transform(image_size)
    full_train = datasets.FashionMNIST(root, train=True, download=download, transform=tf)
    test_set = datasets.FashionMNIST(root, train=False, download=download, transform=tf)

    split_gen = torch.Generator().manual_seed(seed)  # same seed -> same split
    train_set, val_set = random_split(
        full_train, [len(full_train) - val_size, val_size], generator=split_gen
    )
    return train_set, val_set, test_set


def get_loaders(seed: int = SEED, batch_size: int = 128, val_size: int = VAL_SIZE,
                root: str = "data", image_size: int = 28, download: bool = True,
                num_workers: int = 0):
    """Return (train_loader, val_loader, test_loader)."""
    train_set, val_set, test_set = get_datasets(seed, val_size, root, image_size, download)

    # Dedicated, seeded generator => the shuffle order is reproducible, which
    # is what makes "same seed -> same first-epoch loss" possible.
    shuffle_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              generator=shuffle_gen, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Sanity check on the REAL dataset: python -m src.data
    tr, va, te = get_loaders()
    x, y = next(iter(tr))
    print(f"train={len(tr.dataset)} val={len(va.dataset)} test={len(te.dataset)}")
    print(f"batch={tuple(x.shape)} dtype={x.dtype} min={x.min():.3f} max={x.max():.3f}")
