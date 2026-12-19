"""Seeding, device selection, checkpoints and plotting helpers."""

import json
import os
import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def save_checkpoint(path, netG, netD, optimizerG, optimizerD, params, epoch=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "generator": netG.state_dict(),
        "discriminator": netD.state_dict(),
        "optimizerG": optimizerG.state_dict(),
        "optimizerD": optimizerD.state_dict(),
        "params": params,
        "epoch": epoch,
    }, path)


def load_checkpoint(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def save_losses(path, G_losses, D_losses):
    with open(path, "w") as f:
        json.dump({"G": G_losses, "D": D_losses}, f)


def plot_losses(G_losses, D_losses, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(G_losses, label="G")
    plt.plot(D_losses, label="D")
    plt.xlabel("iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_grid(images, out_path, nrow=8):
    import torchvision.utils as vutils
    vutils.save_image(images, out_path, nrow=nrow, padding=2, normalize=True)
