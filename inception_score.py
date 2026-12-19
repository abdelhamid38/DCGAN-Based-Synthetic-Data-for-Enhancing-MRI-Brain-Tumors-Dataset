"""Compute the Inception Score (IS) of a folder of generated images.

IS = exp(E_x[ KL(p(y|x) || p(y)) ])  (Salimans et al., 2016)

Not part of the original notebook: it was added for the repository,
following the standard implementation with torchvision's InceptionV3.

Example:
    python inception_score.py --images outputs/generated --splits 10
"""

import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import entropy
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3

from dcgan_mri.utils import get_device


def load_images(folder):
    paths = sorted(p for ext in ("png", "jpg", "jpeg")
                   for p in glob.glob(os.path.join(folder, f"*.{ext}"))
                   if not os.path.basename(p).startswith("_"))
    if not paths:
        raise FileNotFoundError(f"No images found in {folder}")
    return paths


def inception_score(paths, device, batch_size=32, splits=10):
    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1,
                         transform_input=False).to(device).eval()
    tf = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    preds = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch = torch.stack([tf(Image.open(p).convert("RGB"))
                                 for p in paths[i:i + batch_size]]).to(device)
            preds.append(F.softmax(model(batch), dim=1).cpu().numpy())
    preds = np.concatenate(preds, axis=0)

    scores = []
    n = len(preds)
    for k in range(splits):
        part = preds[k * n // splits:(k + 1) * n // splits]
        py = part.mean(axis=0)
        scores.append(np.exp(np.mean([entropy(pyx, py) for pyx in part])))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    p = argparse.ArgumentParser(description="Inception Score of generated images.")
    p.add_argument("--images", required=True, help="Folder of generated images")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--splits", type=int, default=10)
    args = p.parse_args()

    paths = load_images(args.images)
    mean, std = inception_score(paths, get_device(), args.batch_size, args.splits)
    print(f"Images: {len(paths)} | Inception Score: {mean:.4f} ± {std:.4f}")


if __name__ == "__main__":
    main()
