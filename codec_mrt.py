"""Compress or decompress a single image using a Stage-2 MRT checkpoint."""
import argparse
from pathlib import Path
import torch
from utils.checkpoint import inference_model
from utils.config import load_config
from utils.image_io import read_image, save_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['compress', 'decompress'])
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', help='Required only for legacy raw weights')
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--no-ema', action='store_true')
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('MRT entropy coding requires a CUDA GPU')
    torch.cuda.set_device(device.index if device.index is not None else 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = load_config(args.config) if args.config else None
    model = inference_model(args.checkpoint, config, not args.no_ema, args.device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.operation == 'compress':
        output.write_bytes(model.compress(read_image(args.input, args.device)))
        print(f'{output}: {output.stat().st_size} bytes')
    else:
        save_image(model.decompress(Path(args.input).read_bytes()), output)
        print(output)


if __name__ == '__main__':
    main()
