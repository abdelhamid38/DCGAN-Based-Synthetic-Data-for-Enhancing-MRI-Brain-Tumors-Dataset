"""Data loading and preprocessing."""

import torch
import torchvision.datasets as dset
import torchvision.transforms as transforms


def get_transform(imsize):
    """Resize, center-crop, convert to tensor and scale pixels to [-1, 1]."""
    return transforms.Compose([
        transforms.Resize(imsize),
        transforms.CenterCrop(imsize),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def get_dataloader(root, params, num_workers=2):
    """Return a shuffled DataLoader over an ImageFolder directory.

    `root` must contain one sub-folder per class (e.g. the dataset's
    `Training/` folder with glioma, meningioma, notumor, pituitary).
    Class labels are ignored by the GAN; all images are used together.
    """
    dataset = dset.ImageFolder(root=root, transform=get_transform(params["imsize"]))
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=params["bsize"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
