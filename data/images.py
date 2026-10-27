"""Image-only datasets for MRT; no text generation or pretokenized branches."""
import math
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}


def image_files(root):
    root = Path(root)
    paths = [root] if root.is_file() and root.suffix.lower() in EXTENSIONS else sorted(
        p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError(f'No images found: {root}')
    return paths


def training_transform(size, flip):
    steps = [transforms.Resize(size, interpolation=InterpolationMode.BICUBIC), transforms.RandomCrop(size)]
    if flip:
        steps.append(transforms.RandomHorizontalFlip())
    return transforms.Compose(steps + [transforms.ToTensor()])


class RandomResolutionBatchCollator:
    """PiD-style batch-wide resolution sampling, aspect-preserving resize and crop.

    Unlike PiD's diffusion inputs, MRT tensors remain in [0, 1]. Each microbatch
    samples independently; every image within that microbatch has the same H/W.
    """
    def __init__(self, sizes=(512, 768, 1024), rectangular=True,
                 horizontal_flip=True, vertical_flip=True):
        self.sizes = tuple(sizes)
        if not self.sizes or any(type(size) is not int or size <= 0 for size in self.sizes):
            raise ValueError('Training sizes must be positive integers')
        if len(set(self.sizes)) != len(self.sizes):
            raise ValueError('Training sizes must be unique')
        self.rectangular = rectangular
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip

    def sample_shape(self):
        target_h = self.sizes[torch.randint(len(self.sizes), (1,)).item()]
        target_w = self.sizes[torch.randint(len(self.sizes), (1,)).item()] if self.rectangular else target_h
        return target_h, target_w

    def __call__(self, samples):
        target_h, target_w = self.sample_shape()
        images = []
        for sample in samples:
            image = sample[0] if isinstance(sample, (tuple, list)) else sample
            src_w, src_h = image.size
            scale = max(target_h / src_h, target_w / src_w)
            resized_h = max(target_h, math.ceil(src_h * scale))
            resized_w = max(target_w, math.ceil(src_w * scale))
            image = TF.resize(image, [resized_h, resized_w],
                              interpolation=InterpolationMode.BILINEAR, antialias=True)
            top, left, crop_h, crop_w = transforms.RandomCrop.get_params(image, (target_h, target_w))
            image = TF.crop(image, top, left, crop_h, crop_w)
            if self.horizontal_flip and torch.rand(()) < 0.5:
                image = TF.hflip(image)
            if self.vertical_flip and torch.rand(()) < 0.5:
                image = TF.vflip(image)
            images.append(TF.to_tensor(image))
        return torch.stack(images)


class ImageFolder(Dataset):
    def __init__(self, root, transform=None):
        self.paths = image_files(root)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            image = image.convert('RGB')
            return self.transform(image) if self.transform is not None else image


def training_loader(config):
    cfg = config.data
    if bool(cfg.train_images) == bool(cfg.train_shards):
        raise ValueError('Set exactly one of data.train_images and data.train_shards')
    sizes = cfg.get('train_sizes')
    collator = None
    transform = training_transform(cfg.crop_size, cfg.random_flip)
    if sizes is not None:
        collator = RandomResolutionBatchCollator(
            sizes, rectangular=cfg.get('rectangular_batches', True),
            horizontal_flip=cfg.random_flip, vertical_flip=cfg.get('random_vertical_flip', True))
        transform = None
    if cfg.train_images:
        dataset = ImageFolder(cfg.train_images, transform)
        if len(dataset) < config.training.batch_size:
            raise ValueError('Dataset has fewer images than one batch')
        return DataLoader(dataset, batch_size=config.training.batch_size, shuffle=True,
                          drop_last=True, num_workers=cfg.num_workers, pin_memory=True, collate_fn=collator)
    import webdataset as wds
    dataset = (wds.WebDataset(cfg.train_shards, resampled=True, shardshuffle=False)
               .shuffle(1000).decode('pilrgb').to_tuple('jpg;jpeg;png;webp'))
    if collator is not None:
        dataset = dataset.batched(config.training.batch_size, partial=False, collation_fn=collator)
    else:
        dataset = dataset.map_tuple(transform).batched(config.training.batch_size, partial=False)
    return wds.WebLoader(dataset, batch_size=None, num_workers=cfg.num_workers, pin_memory=True)


def batches(loader):
    while True:
        seen = False
        for batch in loader:
            seen = True
            yield batch[0] if isinstance(batch, (tuple, list)) else batch
        if not seen:
            raise RuntimeError('Training loader yielded no batches')
