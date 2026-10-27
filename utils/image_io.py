"""RGB image IO shared by the codec and evaluator."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image


def read_image(path, device):
    with Image.open(path) as image:
        array = np.array(image.convert('RGB'), copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255


def image_uint8(tensor):
    return tensor.detach().clamp(0, 1).mul(255).round().to(torch.uint8)


def save_image(tensor, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = image_uint8(tensor)[0].permute(1, 2, 0).cpu().numpy()
    Image.fromarray(array).save(path)
