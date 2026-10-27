"""Explicit, portable experiment configuration."""
from pathlib import Path
from omegaconf import OmegaConf


def load_config(path, overrides=()):
    config = OmegaConf.load(path)
    if config.get('base'):
        base = OmegaConf.load(Path(path).parent / config.base)
        del config['base']
        config = OmegaConf.merge(base, config)
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    if config.model.window_size != 256 or config.model.patch_size != 16:
        raise ValueError('The pretrained VQGAN/TiTok pipeline requires window_size=256, patch_size=16')
    if config.data.crop_size <= 0 or config.data.crop_size % config.model.window_size:
        raise ValueError('data.crop_size must be divisible by model.window_size')
    sizes = config.data.get('train_sizes')
    if sizes is not None:
        from omegaconf import ListConfig
        if not isinstance(sizes, (list, ListConfig)) or not sizes:
            raise ValueError('data.train_sizes must be a non-empty list, or null for fixed-size training')
        if any(type(size) is not int or size <= 0 or size % config.model.window_size for size in sizes):
            raise ValueError('Every data.train_sizes entry must be a positive multiple of model.window_size')
        if len(set(sizes)) != len(sizes):
            raise ValueError('data.train_sizes must not contain duplicates')
    if config.model.get('depth', 24) % 4:
        raise ValueError('MRT depth must be divisible by four')
    if not 1 <= config.model.hyper_dim <= 16:
        raise ValueError('hyper_dim must be between 1 and 16 for the bitstream format')
    return config
