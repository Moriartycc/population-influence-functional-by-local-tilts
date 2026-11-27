"""Extract the 50,000 frozen CIFAR-10 training features used by Section 7.3."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

import numpy as np
import torch
from torchvision import datasets, models, transforms
from torchvision.datasets.utils import extract_archive


DATA_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
DATA_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
WEIGHTS_URL = ("https://drive.usercontent.google.com/download"
               "?id=17fmN8eQdLpq2jIMQ_X0IXDPXfI9oVWgq&export=download&confirm=t")
WEIGHTS_SHA256 = "72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0"
LABELS_SHA256 = "5c3178cf31b80c19ceb25069e6edd27f8444f42f183ab6d7b468bfa7b5ba15fe"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: expected {expected}, found {actual}")


def training_images(cache):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((.4914, .4822, .4465), (.2471, .2435, .2616)),
    ])
    try:
        return datasets.CIFAR10(cache, train=True, transform=transform)
    except RuntimeError:
        # torchvision also verifies the individual batches when it opens the dataset.
        archive = cache / "cifar-10-python.tar.gz"
        if not archive.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                partial = Path(tmp) / archive.name
                with urllib.request.urlopen(DATA_URL, timeout=120) as source, partial.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                verify(partial, DATA_SHA256)
                partial.replace(archive)
        verify(archive, DATA_SHA256)
        extract_archive(str(archive), str(cache))
        return datasets.CIFAR10(cache, train=True, transform=transform)


def checkpoint(cache, supplied):
    path = supplied or cache / "resnet18.pt"
    if supplied is None and not path.exists():
        # The author distributes multiple models in one ZIP. Range reads retrieve
        # only the central directory and this model's compressed member.
        import fsspec
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            partial = Path(tmp) / "resnet18.pt"
            with fsspec.open(WEIGHTS_URL, "rb", block_size=2**20) as remote:
                with zipfile.ZipFile(remote) as archive, archive.open("state_dicts/resnet18.pt") as source:
                    with partial.open("wb") as dest:
                        shutil.copyfileobj(source, dest)
            verify(partial, WEIGHTS_SHA256)
            partial.replace(path)
    verify(path, WEIGHTS_SHA256)
    return path


def prepare(run, cache, weights, device):
    run.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    dataset = training_images(cache)
    model = models.resnet18(weights=None, num_classes=10)
    # The CIFAR variant retains the ResNet18 max-pool after this smaller first convolution.
    model.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    state = torch.load(checkpoint(cache, weights), weights_only=True, map_location="cpu")
    model.load_state_dict(state)
    model.fc = torch.nn.Identity()
    model.to(device).eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    labels = np.asarray(dataset.targets, dtype=np.float64).reshape(-1, 1)
    if len(dataset) != 50_000:
        raise ValueError("Expected the 50,000 training images")
    names = ("labels.npy", "features.npy")
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        stage = Path(tmp)
        np.save(stage / names[0], labels)
        verify(stage / names[0], LABELS_SHA256)
        features = np.lib.format.open_memmap(stage / names[1], mode="w+", dtype=np.float64,
                                             shape=(len(dataset), 512))
        row = 0
        with torch.inference_mode():
            for images, _ in loader:
                values = model(images.to(device)).cpu().numpy()
                features[row:row+len(images)] = values
                row += len(images)
        if row != len(dataset) or not np.isfinite(features).all():
            raise ValueError("Feature extraction did not yield one finite vector per image")
        features.flush()
        del features
        digests = {name:sha256(stage / name) for name in names}
        for name in names:
            if (run / name).exists():
                verify(run / name, digests[name])
        for name in names:
            if not (run / name).exists():
                (stage / name).replace(run / name)
            print(f"{digests[name]}  {run/name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory for features.npy and labels.npy")
    parser.add_argument("--cache", type=Path, help="Download cache (default: RUN/cache)")
    parser.add_argument("--checkpoint", type=Path, help="Use the original resnet18.pt from the author's archive")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4, help="CPU inference threads")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    prepare(args.run, args.cache or args.run / "cache", args.checkpoint, args.device)
