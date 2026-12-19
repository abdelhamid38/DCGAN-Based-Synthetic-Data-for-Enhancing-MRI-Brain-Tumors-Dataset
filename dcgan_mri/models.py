"""DCGAN generator and discriminator for 256x256 RGB images."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def weights_init(m, fixed=False):
    """DCGAN weight initialization: N(0, 0.02) for conv, N(1, 0.02) for BatchNorm.

    The original notebook compared lower-case names ('conv', 'bn') against
    class names such as 'Conv2d' and 'BatchNorm2d', so this init never ran
    and PyTorch's default init was used. `fixed=False` reproduces that
    behaviour; pass `fixed=True` (train.py --fixed-init) for the intended init.
    """
    name = m.__class__.__name__
    conv_key, bn_key = ("Conv", "BatchNorm") if fixed else ("conv", "bn")
    if name.find(conv_key) != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif name.find(bn_key) != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class Generator(nn.Module):
    """Maps z (nz x 1 x 1) to an image (nc x 256 x 256) in [-1, 1]."""

    def __init__(self, params):
        super().__init__()
        nz, ngf, nc = params["nz"], params["ngf"], params["nc"]

        # z -> (ngf*32) x 4 x 4
        self.tconv1 = nn.ConvTranspose2d(nz, ngf * 32, 4, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(ngf * 32)
        # -> (ngf*16) x 8 x 8
        self.tconv2 = nn.ConvTranspose2d(ngf * 32, ngf * 16, 4, 2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(ngf * 16)
        # -> (ngf*8) x 16 x 16
        self.tconv3 = nn.ConvTranspose2d(ngf * 16, ngf * 8, 4, 2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(ngf * 8)
        # -> (ngf*4) x 32 x 32
        self.tconv4 = nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False)
        self.bn4 = nn.BatchNorm2d(ngf * 4)
        # -> (ngf*2) x 64 x 64
        self.tconv5 = nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False)
        self.bn5 = nn.BatchNorm2d(ngf * 2)
        # -> ngf x 128 x 128
        self.tconv6 = nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False)
        self.bn6 = nn.BatchNorm2d(ngf)
        # -> nc x 256 x 256
        self.tconv7 = nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False)

    def forward(self, x):
        x = F.relu(self.bn1(self.tconv1(x)))
        x = F.relu(self.bn2(self.tconv2(x)))
        x = F.relu(self.bn3(self.tconv3(x)))
        x = F.relu(self.bn4(self.tconv4(x)))
        x = F.relu(self.bn5(self.tconv5(x)))
        x = F.relu(self.bn6(self.tconv6(x)))
        return torch.tanh(self.tconv7(x))


class Discriminator(nn.Module):
    """Maps an image (nc x 256 x 256) to the probability that it is real."""

    def __init__(self, params):
        super().__init__()
        nc, ndf = params["nc"], params["ndf"]

        # nc x 256 x 256 -> ndf x 128 x 128
        self.conv1 = nn.Conv2d(nc, ndf, 4, 2, 1, bias=False)
        # -> (ndf*2) x 64 x 64
        self.conv2 = nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(ndf * 2)
        # -> (ndf*4) x 32 x 32
        self.conv3 = nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(ndf * 4)
        # -> (ndf*8) x 16 x 16
        self.conv4 = nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False)
        self.bn4 = nn.BatchNorm2d(ndf * 8)
        # -> (ndf*16) x 8 x 8
        self.conv5 = nn.Conv2d(ndf * 8, ndf * 16, 4, 2, 1, bias=False)
        self.bn5 = nn.BatchNorm2d(ndf * 16)
        # -> (ndf*32) x 4 x 4
        self.conv6 = nn.Conv2d(ndf * 16, ndf * 32, 4, 2, 1, bias=False)
        self.bn6 = nn.BatchNorm2d(ndf * 32)
        # -> 1 x 1 x 1
        self.conv7 = nn.Conv2d(ndf * 32, 1, 4, 1, 0, bias=False)

    def forward(self, x):
        x = F.leaky_relu(self.conv1(x), 0.2, True)
        x = F.leaky_relu(self.bn2(self.conv2(x)), 0.2, True)
        x = F.leaky_relu(self.bn3(self.conv3(x)), 0.2, True)
        x = F.leaky_relu(self.bn4(self.conv4(x)), 0.2, True)
        x = F.leaky_relu(self.bn5(self.conv5(x)), 0.2, True)
        x = F.leaky_relu(self.bn6(self.conv6(x)), 0.2, True)
        return torch.sigmoid(self.conv7(x))
