"""Train the DCGAN on brain MRI images.

Example:
    python train.py --data-root data/brain-tumor-mri-dataset/Training --epochs 125
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils

from dcgan_mri.config import DEFAULT_PARAMS, SEED
from dcgan_mri.data import get_dataloader
from dcgan_mri.models import Discriminator, Generator, weights_init
from dcgan_mri.utils import (get_device, plot_losses, save_checkpoint,
                             save_losses, set_seed)


def parse_args():
    p = argparse.ArgumentParser(description="Train a 256x256 DCGAN on brain MRI images.")
    p.add_argument("--data-root", required=True,
                   help="ImageFolder directory (one sub-folder per class), e.g. .../Training")
    p.add_argument("--out-dir", default="outputs", help="Where checkpoints, samples and logs go")
    p.add_argument("--epochs", type=int, default=DEFAULT_PARAMS["nepochs"])
    p.add_argument("--batch-size", type=int, default=DEFAULT_PARAMS["bsize"])
    p.add_argument("--lr", type=float, default=DEFAULT_PARAMS["lr"])
    p.add_argument("--beta1", type=float, default=DEFAULT_PARAMS["beta1"])
    p.add_argument("--save-epoch", type=int, default=DEFAULT_PARAMS["save_epoch"])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--fixed-init", action="store_true",
                   help="Apply the intended DCGAN weight init (the notebook's init never ran)")
    p.add_argument("--resume", default=None, help="Checkpoint to resume from")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Random seed: {args.seed} | device: {device}")

    params = dict(DEFAULT_PARAMS)
    params.update(bsize=args.batch_size, nepochs=args.epochs, lr=args.lr,
                  beta1=args.beta1, save_epoch=args.save_epoch)

    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    sample_dir = os.path.join(args.out_dir, "samples")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)

    dataloader = get_dataloader(args.data_root, params, num_workers=args.num_workers)
    print(f"Training images: {len(dataloader.dataset)} | batches/epoch: {len(dataloader)}")

    netG = Generator(params).to(device)
    netD = Discriminator(params).to(device)
    netG.apply(lambda m: weights_init(m, fixed=args.fixed_init))
    netD.apply(lambda m: weights_init(m, fixed=args.fixed_init))

    criterion = nn.BCELoss()
    optimizerD = optim.Adam(netD.parameters(), lr=params["lr"], betas=(params["beta1"], 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=params["lr"], betas=(params["beta1"], 0.999))

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        netG.load_state_dict(ckpt["generator"])
        netD.load_state_dict(ckpt["discriminator"])
        optimizerG.load_state_dict(ckpt["optimizerG"])
        optimizerD.load_state_dict(ckpt["optimizerD"])
        start_epoch = (ckpt.get("epoch") or 0) + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    fixed_noise = torch.randn(64, params["nz"], 1, 1, device=device)
    real_label, fake_label = 1.0, 0.0
    G_losses, D_losses = [], []
    iters = 0

    print("Starting training loop...")
    for epoch in range(start_epoch, params["nepochs"]):
        for i, data in enumerate(dataloader):
            real_data = data[0].to(device)
            b_size = real_data.size(0)

            # ---- Update D: maximize log(D(x)) + log(1 - D(G(z))) ----
            netD.zero_grad()
            label = torch.full((b_size,), real_label, device=device)
            output = netD(real_data).view(-1)
            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            noise = torch.randn(b_size, params["nz"], 1, 1, device=device)
            fake_data = netG(noise)
            label.fill_(fake_label)
            output = netD(fake_data.detach()).view(-1)
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_G_z1 = output.mean().item()

            errD = errD_real + errD_fake
            optimizerD.step()

            # ---- Update G: maximize log(D(G(z))) ----
            netG.zero_grad()
            label.fill_(real_label)
            output = netD(fake_data).view(-1)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()
            optimizerG.step()

            if i % 10 == 0:
                print(f"[{epoch}/{params['nepochs']}][{i}/{len(dataloader)}] "
                      f"Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} "
                      f"D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f} / {D_G_z2:.4f}")

            G_losses.append(errG.item())
            D_losses.append(errD.item())

            last_step = epoch == params["nepochs"] - 1 and i == len(dataloader) - 1
            if iters % 100 == 0 or last_step:
                with torch.no_grad():
                    samples = netG(fixed_noise).detach().cpu()
                vutils.save_image(samples, os.path.join(sample_dir, f"iter_{iters:06d}.png"),
                                  padding=2, normalize=True)
            iters += 1

        if epoch % params["save_epoch"] == 0:
            save_checkpoint(os.path.join(ckpt_dir, f"model256_epoch_{epoch}.pth"),
                            netG, netD, optimizerG, optimizerD, params, epoch)

    save_checkpoint(os.path.join(ckpt_dir, "model256_final.pth"),
                    netG, netD, optimizerG, optimizerD, params, params["nepochs"] - 1)
    save_losses(os.path.join(args.out_dir, "losses.json"), G_losses, D_losses)
    plot_losses(G_losses, D_losses, os.path.join(args.out_dir, "losses.png"))
    print("Done.")


if __name__ == "__main__":
    main()
