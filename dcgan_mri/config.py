"""Default hyperparameters, taken from the original notebook."""

DEFAULT_PARAMS = {
    "bsize": 128,       # Batch size during training.
    "imsize": 256,      # Training images are resized and center-cropped to this size.
    "nc": 3,            # Number of image channels.
    "nz": 100,          # Size of the latent vector z (generator input).
    "ngf": 64,          # Base number of generator feature maps.
    "ndf": 64,          # Base number of discriminator feature maps.
    "nepochs": 125,     # Number of training epochs.
    "lr": 0.0001,       # Adam learning rate for both networks.
    "beta1": 0.5,       # Adam beta1.
    "save_epoch": 16,   # Save a checkpoint every `save_epoch` epochs.
}

SEED = 369
