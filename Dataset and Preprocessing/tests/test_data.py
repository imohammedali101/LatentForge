"""Data tests. A tiny fake FashionMNIST (same shape/dtype) is used so the tests
run offline and fast; the real dataset is exercised by `python -m src.data`."""
import torch
from PIL import Image
from torch.utils.data import Dataset

import src.data as data


class FakeFashionMNIST(Dataset):
    def __init__(self, root, train=True, download=False, transform=None):
        self.n = 60000 if train else 10000
        g = torch.Generator().manual_seed(0 if train else 1)
        self.imgs = torch.randint(0, 256, (self.n, 28, 28), dtype=torch.uint8, generator=g)
        self.transform = transform

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        img = Image.fromarray(self.imgs[i].numpy(), mode="L")
        return (self.transform(img) if self.transform else img), int(i % 10)


def _patch(monkeypatch):
    monkeypatch.setattr(data.datasets, "FashionMNIST", FakeFashionMNIST)


def test_split_sizes(monkeypatch):
    _patch(monkeypatch)
    tr, va, te = data.get_datasets()
    assert (len(tr), len(va), len(te)) == (55000, 5000, 10000)


def test_pixels_in_unit_range_and_shape(monkeypatch):
    _patch(monkeypatch)
    tr, _, _ = data.get_datasets()
    x, _ = tr[0]
    assert x.shape == (1, 28, 28) and x.dtype == torch.float32
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_split_reproducible_and_disjoint(monkeypatch):
    _patch(monkeypatch)
    a_tr, a_va, _ = data.get_datasets(seed=1628)
    b_tr, b_va, _ = data.get_datasets(seed=1628)
    c_tr, c_va, _ = data.get_datasets(seed=1629)
    assert a_va.indices == b_va.indices and a_tr.indices == b_tr.indices
    assert a_va.indices != c_va.indices
    assert set(a_tr.indices).isdisjoint(a_va.indices)


def test_batch_shape(monkeypatch):
    _patch(monkeypatch)
    tr, _, _ = data.get_loaders(batch_size=128)
    x, y = next(iter(tr))
    assert x.shape == (128, 1, 28, 28)


def test_same_seed_same_batches(monkeypatch):
    _patch(monkeypatch)
    x1, _ = next(iter(data.get_loaders(seed=1628)[0]))
    x2, _ = next(iter(data.get_loaders(seed=1628)[0]))
    assert torch.equal(x1, x2)


def test_downsample_14(monkeypatch):
    _patch(monkeypatch)
    tr, _, _ = data.get_datasets(image_size=14)
    assert tr[0][0].shape == (1, 14, 14)
