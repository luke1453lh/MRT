"""Evaluate actual MRT bitstreams: bitrate, PSNR, LPIPS, DISTS and optional FID."""
import argparse
import json
import time
from pathlib import Path
import torch
from data.images import image_files
from utils.bitstream import decode_container
from utils.checkpoint import inference_model
from utils.config import load_config
from utils.image_io import read_image, save_image, image_uint8


def load_metrics(names, device):
    metrics = {}
    if 'lpips' in names:
        from lpips import LPIPS
        metrics['lpips'] = LPIPS(net='vgg').to(device).eval().requires_grad_(False)
    if 'dists' in names:
        from DISTS_pytorch import DISTS
        metrics['dists'] = DISTS().to(device).eval().requires_grad_(False)
    return metrics


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate(model, input_path, output_dir, metric_names=('psnr', 'lpips', 'dists'), limit=None, fid=False):
    device = next(model.parameters()).device
    files = image_files(input_path)
    if limit is not None:
        if limit < 1:
            raise ValueError('--limit must be positive')
        files = files[:limit]
    root = Path(input_path)
    output = Path(output_dir)
    # FID uses only this evaluation's flat image set, excluding stale output files.
    if (output / 'summary.json').exists() or (output / 'reconstructions').exists():
        raise FileExistsError(f'Use a new evaluation output directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics(metric_names, device)
    records = []
    for index, path in enumerate(files):
        relative = path.relative_to(root) if root.is_dir() else Path(path.name)
        image = read_image(path, device)
        if index == 0:
            # Exclude JIT compilation and first-use kernel setup from codec timings.
            model.decompress(model.compress(image))
            synchronize(device)
        start = time.perf_counter()
        data = model.compress(image)
        synchronize(device)
        encode_seconds = time.perf_counter() - start
        stream_path = output / 'bitstreams' / (str(relative) + '.mrt')
        stream_path.parent.mkdir(parents=True, exist_ok=True)
        stream_path.write_bytes(data)
        disk_data = stream_path.read_bytes()
        synchronize(device)
        start = time.perf_counter()
        reconstruction = model.decompress(disk_data)
        synchronize(device)
        decode_seconds = time.perf_counter() - start
        # Metrics and PNG exports use the same rounded uint8 RGB reconstruction.
        reconstruction = image_uint8(reconstruction).float() / 255
        save_image(reconstruction, output / 'reconstructions' / (str(relative) + '.png'))
        info = decode_container(disk_data)
        pixels = image.shape[-2] * image.shape[-1]
        record = {'image': str(relative), 'pixels': pixels, 'bytes': len(disk_data),
                  'bpp': len(disk_data) * 8 / pixels,
                  'payload_bpp': (info['main_bytes'] + info['hyper_bytes']) * 8 / pixels,
                  'y_bpp': info['main_bytes'] * 8 / pixels,
                  'z_bpp': info['hyper_bytes'] * 8 / pixels,
                  'header_bpp': info['header_bytes'] * 8 / pixels,
                  'encode_seconds': encode_seconds, 'decode_seconds': decode_seconds}
        if 'psnr' in metric_names:
            record['psnr'] = (-10 * (image - reconstruction).square().mean().clamp_min(1e-12).log10()).item()
        if 'lpips' in metrics:
            record['lpips'] = metrics['lpips'](image, reconstruction, normalize=True).mean().item()
        if 'dists' in metrics:
            record['dists'] = metrics['dists'](image, reconstruction).mean().item()
        if fid:
            save_image(image, output / 'fid_reference' / f'{index:06d}.png')
            save_image(reconstruction, output / 'fid_reconstruction' / f'{index:06d}.png')
        records.append(record)
        print(json.dumps(record), flush=True)
        with (output / 'images.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
    summary = {'num_images': len(records), 'averaging': 'arithmetic mean per image',
               'metrics_on': 'rounded uint8 RGB',
               **{key: sum(row[key] for row in records) / len(records)
                  for key in records[0] if key not in ('image', 'pixels', 'bytes')}}
    summary['dataset_bpp'] = sum(row['bytes'] for row in records) * 8 / sum(row['pixels'] for row in records)
    if fid:
        if len(records) < 2:
            raise ValueError('FID requires at least two images and is unsuitable for small datasets such as Kodak')
        import torch_fidelity
        summary['fid'] = torch_fidelity.calculate_metrics(
            input1=str(output / 'fid_reference'), input2=str(output / 'fid_reconstruction'),
            cuda=device.type == 'cuda', fid=True, isc=False, kid=False, verbose=False)['frechet_inception_distance']
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', help='Required only for legacy raw weights')
    parser.add_argument('--input', required=True, help='Image or image directory, searched recursively')
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--no-ema', action='store_true')
    parser.add_argument('--metrics', nargs='+', choices=['psnr', 'lpips', 'dists'], default=['psnr', 'lpips', 'dists'])
    parser.add_argument('--fid', action='store_true', help='Dataset-level FID; intended for CLIC/DIV2K, not Kodak')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('MRT entropy coding requires a CUDA GPU')
    torch.cuda.set_device(device.index if device.index is not None else 0)
    config = load_config(args.config) if args.config else None
    model = inference_model(args.checkpoint, config, not args.no_ema, args.device)
    summary = evaluate(model, args.input, args.output, args.metrics, args.limit, args.fid)
    summary.update(checkpoint=str(Path(args.checkpoint).resolve()), weights_source=model.weights_source,
                   model_config=dict(model.config.model))
    (Path(args.output) / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
