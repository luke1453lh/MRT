# [AAAI 2026] MRT: Learning Compact Representations with Mixed RWKV-Transformer for Extreme Image Compression

**Han Liu, Hengyu Man, Xingtao Wang, Wenrui Li, Debin Zhao**

[Paper](https://arxiv.org/abs/2511.06717) | [AAAI Proceedings](https://doi.org/10.1609/aaai.v40i9.37650)

## Introduction

This repository provides a PyTorch implementation of **MRT** for extreme image
compression. MRT combines local Transformer attention and cross-window bidirectional
RWKV to learn compact image representations. A RWKV Compression Model compresses
these representations, and a generative decoder reconstructs the image.

[![MRT architecture](assets/fig3.png)](assets/fig3.pdf)

## Visual Results

[![Visual comparison on CLIC2020 and Kodak](assets/fig7.png)](assets/fig7.pdf)

Visual comparison of MS-ILLM, VTM, DiffEIC, and MRT on CLIC2020 (top) and Kodak
(bottom). The bitrate of each reconstruction is shown below the image. Click the
figure to view the full-resolution PDF.

## Environment

```bash
conda create -n mrt python=3.10
conda activate mrt
pip install -r requirements.txt
```

Use a CUDA-enabled PyTorch build compatible with your GPU and a matching CUDA
toolkit. The Bi-RWKV extension compiles automatically on first use. Run all commands
from the repository root. Training currently supports a single GPU.

## Pretrained Models

### Base Models

Training requires the original **TiTok-L32 tokenizer** and **MaskGIT-VQGAN** weights:

| Model | Download | Local path |
|---|---|---|
| TiTok-L32 | [Hugging Face](https://huggingface.co/yucornetto/tokenizer_titok_l32_imagenet) | `weights/titok-l32/model.safetensors` |
| MaskGIT-VQGAN | [Hugging Face](https://huggingface.co/fun-research/TiTok/blob/main/maskgit-vqgan-imagenet-f16-256.bin) | `weights/maskgit-vqgan-imagenet-f16-256.bin` |

```bash
pip install -U huggingface_hub
hf download yucornetto/tokenizer_titok_l32_imagenet model.safetensors \
  --local-dir weights/titok-l32
hf download fun-research/TiTok maskgit-vqgan-imagenet-f16-256.bin \
  --local-dir weights
```

### MRT Checkpoints

Testing uses a trained MRT Stage-2 checkpoint (`final.pt`), containing the model
weights, EMA weights, and configuration. The training commands below save it to
`runs/stage2-lambda5/final.pt`. Base-model weights are needed for training only.

## Usage

### Quick Start

```bash
python eval_mrt.py \
  --checkpoint /path/to/mrt/final.pt \
  --input /path/to/Kodak \
  --output results/kodak
```

The input can be a single image or an image directory, including Kodak, CLIC, or
DIV2K. Images are evaluated at their original dimensions. The script performs real
entropy coding and saves bitstreams, reconstructed PNGs, and metric summaries.

### Testing Options

| Argument | Default | Description |
|---|---|---|
| `--checkpoint` | Required | Trained MRT checkpoint |
| `--input` | Required | Image or directory; directories are searched recursively |
| `--output` | Required | Output directory; use a separate directory for each run |
| `--device` | `cuda` | CUDA device, e.g. `cuda:0` |
| `--metrics` | `psnr lpips dists` | Image-quality metrics to compute |
| `--fid` | Disabled | Additionally compute dataset-level FID |
| `--limit` | All images | Maximum number of images to evaluate |
| `--no-ema` | Disabled | Use online weights instead of EMA |
| `--config` | Embedded in checkpoint | Configuration file for historical raw weights |

### Evaluation Metrics

The evaluator reports **PSNR, LPIPS, DISTS, and BPP**. Add `--fid` for dataset-level
FID on CLIC or DIV2K. BPP is computed from the complete compressed file, including
side information and the file header.

Results are saved in `reconstructions/`, `bitstreams/`, `images.jsonl` (per-image
metrics), and `summary.json` (aggregate metrics).

### Compress and Decompress

```bash
python codec_mrt.py compress \
  --checkpoint /path/to/mrt/final.pt \
  --input image.png --output image.mrt

python codec_mrt.py decompress \
  --checkpoint /path/to/mrt/final.pt \
  --input image.mrt --output reconstruction.png
```

Use the same checkpoint and EMA selection for encoding and decoding, with the same
numerical backend/GPU environment.

## Training

### Data Preparation

Prepare a directory of training images and set `data.train_images` as shown below.
For WebDataset input, replace this argument with a quoted shard pattern:

```text
'data.train_shards=/path/to/OpenImages/shard-{0000..0290}.tar'
```

### Stage 1

Initialize the encoder and decoder with TiTok-L32 and train compact representations
using the frozen VQGAN teacher.

```bash
python train_mrt.py --config configs/stage1.yaml \
  data.train_images=/path/to/images \
  training.init_titok=weights/titok-l32/model.safetensors \
  training.teacher_weights=weights/maskgit-vqgan-imagenet-f16-256.bin \
  training.output_dir=runs/stage1
```

### Stage 2

Initialize from Stage 1, freeze the encoder, and optimize the compression model and
decoder with perceptual rate–distortion and adversarial losses.

```bash
python train_mrt.py --config configs/stage2.yaml \
  data.train_images=/path/to/images \
  training.init_stage1=runs/stage1/final.pt \
  training.teacher_weights=weights/maskgit-vqgan-imagenet-f16-256.bin \
  training.output_dir=runs/stage2-lambda5 \
  loss.rate_weight=5
```

The rate weights used in the paper are **λ ∈ {2.5, 5, 10, 20}**. Change
`loss.rate_weight` and the output directory to train another operating point.

### Training Options

Append these overrides to either training command:

| Setting | Override |
|---|---|
| Batch size | `training.batch_size=4` |
| Gradient accumulation | `training.accumulation_steps=1` |
| Random square crops: 512, 768, or 1024 | `data.rectangular_batches=false` |
| Fixed 512×512 crops | `data.train_sizes=null data.crop_size=512` |

By default, height and width are sampled independently from **512, 768, and 1024**
for each microbatch, giving nine possible shapes. Images are resized and randomly
cropped to the selected shape. This extends the paper's fixed 512×512 training.
Choose the batch size to fit the largest resolution.

To resume from a full training checkpoint:

```bash
python train_mrt.py --config runs/stage2-lambda5/config.yaml \
  --resume runs/stage2-lambda5/checkpoint-20000.pt
```

Use `checkpoint-N.pt` to resume training and `final.pt` for testing.

## Citation

```bibtex
@article{liu2026mrt,
  title   = {MRT: Learning Compact Representations with Mixed RWKV-Transformer for Extreme Image Compression},
  author  = {Liu, Han and Man, Hengyu and Wang, Xingtao and Li, Wenrui and Zhao, Debin},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume  = {40},
  number  = {9},
  pages   = {7141--7149},
  year    = {2026},
  doi     = {10.1609/aaai.v40i9.37650}
}
```

## Acknowledgement

This implementation builds on and draws inspiration from the following projects:

- [TiTok](https://github.com/bytedance/1d-tokenizer)
- [MaskGIT](https://github.com/google-research/maskgit)
- [CompressAI](https://github.com/InterDigitalInc/CompressAI)
- [TCM](https://github.com/jmliu206/LIC_TCM)
- [RWKV](https://github.com/BlinkDL/RWKV-LM)
- [Vision-RWKV](https://github.com/OpenGVLab/Vision-RWKV)

We thank the authors for sharing their code and models.

## License

See [LICENSE](LICENSE) for the Apache-2.0 license. Third-party models and components
retain their respective licenses.
