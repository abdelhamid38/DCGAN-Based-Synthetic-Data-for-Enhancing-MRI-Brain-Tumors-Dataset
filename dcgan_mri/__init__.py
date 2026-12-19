"""DCGAN for synthetic brain-tumor MRI generation (256x256)."""

from .config import DEFAULT_PARAMS
from .models import Generator, Discriminator, weights_init

__all__ = ["DEFAULT_PARAMS", "Generator", "Discriminator", "weights_init"]
