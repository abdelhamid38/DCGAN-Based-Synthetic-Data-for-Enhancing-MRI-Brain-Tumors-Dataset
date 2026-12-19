"""Generate synthetic MRI images from a trained checkpoint.

Example:
    python generate.py --checkpoint outputs/checkpoints/model256_epoch_144.pth --num 1200
"""

import argparse
import os

import torch
import torchvision.utils as vutils

from dcgan_mri.models import Generator
from dcgan_mri.utils import get_device, load_checkpoint, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Generate images with a trained DCGAN generator.")
    p.add_argument("--checkpoint", required=True, help="Path to a .pth checkpoint")
    p.add_argument("--num", type=int, default=1200, help="Number of images to generate")
    p.add_argument("--out-dir", default="outputs/generated")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--grid", action="store_true", help="Also save an 8x8 preview grid")
    return p.parse_args()


def main():
    args = parse_args()
    if args.seed is not None:
        set_seed(args.seed)
    device = get_device()

    state = load_checkpoint(args.checkpoint, device)
    params = state["params"]
    netG = Generator(params).to(device)
    netG.load_state_dict(state["generator"])
    netG.eval()

    os.makedirs(args.out_dir, exist_ok=True)
    count = 0
    with torch.no_grad():
        while count < args.num:
            n = min(args.batch_size, args.num - count)
            noise = torch.randn(n, params["nz"], 1, 1, device=device)
            imgs = netG(noise).cpu()
            for img in imgs:
                vutils.save_image(img, os.path.join(args.out_dir, f"generated_image_{count}.png"),
                                  normalize=True)
                count += 1
            if args.grid and count == n:
                vutils.save_image(imgs[:64], os.path.join(args.out_dir, "_grid.png"),
                                  nrow=8, padding=2, normalize=True)
    print(f"Saved {count} images to {args.out_dir}")


if __name__ == "__main__":
    main()
