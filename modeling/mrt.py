# Copyright (2024) Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Mixed RWKV-Transformer for extreme image compression.

Based on the original MRT and TiTok implementations (Apache-2.0).
"""
from contextlib import nullcontext
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange
from omegaconf import OmegaConf
from .modules.blocks import MRTEncoder, MRTDecoder
from .modules.rcm import RWKVCompressionModel
from .modules.maskgit_vqgan import Encoder, Decoder, VectorQuantizer
from utils.bitstream import encode_container, decode_container


def vqgan_config():
    return OmegaConf.create(dict(channel_mult=[1, 1, 2, 2, 4], num_resolutions=5,
        dropout=0., hidden_channels=128, num_channels=3, num_res_blocks=2,
        resolution=256, z_channels=256))


class VQGANTeacher(nn.Module):
    """Frozen VQGAN encoder and codebook providing Stage-1 proxy targets."""
    def __init__(self, weight_path):
        super().__init__()
        self.encoder = Encoder(vqgan_config())
        self.quantize = VectorQuantizer(num_embeddings=1024, embedding_dim=256, commitment_cost=0.25)
        state = torch.load(weight_path, map_location='cpu', weights_only=True)
        self.load_state_dict({k: v for k, v in state.items() if not k.startswith('decoder.')}, strict=True)
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def encode(self, images):
        _, indices, _ = self.quantize(self.encoder(images))
        return indices


class MRT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.stage = config.training.stage
        if self.stage not in (1, 2):
            raise ValueError('training.stage must be 1 or 2')
        self.encoder = MRTEncoder(config)
        self.decoder = MRTDecoder(config)
        self.rcm = RWKVCompressionModel(config)
        self.latent_tokens = nn.Parameter(self.encoder.width ** -0.5 *
            torch.randn(config.model.latent_tokens_count, self.encoder.width))
        self.apply(self._init_weights)
        from .modules.rwkv import SpatialMix
        for module in self.modules():
            if isinstance(module, SpatialMix):
                module.legacy_rwkv = config.model.get("legacy_rwkv", True)
        if self.stage == 2:
            self.pixel_codebook = nn.Embedding(1024, 256)
            self.pixel_generator = Decoder(vqgan_config())
            self.encoder.requires_grad_(False)
            self.latent_tokens.requires_grad_(False)
        self.train()

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Embedding)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if getattr(module, 'bias', None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def train(self, mode=True):
        super().train(mode)
        if self.stage == 2:
            self.encoder.eval()
        return self

    def _encode_windows(self, images):
        size = self.config.model.window_size
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError('Expected BCHW RGB images')
        h, w = images.shape[-2:]
        if h % size or w % size:
            raise ValueError(f'Training/forward dimensions must be divisible by {size}; compress() pads automatically.')
        rows, cols = h // size, w // size
        windows = rearrange(images, 'b c (h p) (w q) -> (b h w) c p q', p=size, q=size)
        with torch.no_grad() if self.stage == 2 else nullcontext():
            features = self.encoder(windows, self.latent_tokens, rows, cols)
        return features.squeeze(2).transpose(1, 2), rows, cols

    def decode(self, tokens, image_shape):
        logits = self.decoder(tokens.transpose(1, 2).unsqueeze(2), image_shape)
        if self.stage == 1:
            return logits
        features = torch.einsum('nchw,cd->ndhw', logits.softmax(1), self.pixel_codebook.weight)
        return self.pixel_generator(features)

    def forward(self, images):
        tokens, rows, cols = self._encode_windows(images)
        # Gaussian probabilities and LFQ entropy are computed in float32.
        with torch.autocast(device_type=images.device.type, enabled=False):
            result = self.rcm(tokens.float(), rows, cols)
            result['latent_loss'] = F.mse_loss(result['x_hat'], tokens.detach().float())
        result['num_pixels'] = images.shape[0] * images.shape[2] * images.shape[3]
        return self.decode(result['x_hat'], images.shape), result

    def update(self, force=False):
        return self.rcm.update(force=force)

    @torch.no_grad()
    def compress(self, images):
        if self.training or self.stage != 2:
            raise RuntimeError('Image compression requires a Stage-2 model in eval mode.')
        if images.shape[0] != 1:
            raise ValueError('Compress one image at a time.')
        height, width = images.shape[-2:]
        size = self.config.model.window_size
        padded = F.pad(images, (0, (-width) % size, 0, (-height) % size))
        with torch.autocast(device_type=images.device.type, enabled=False):
            tokens, rows, cols = self._encode_windows(padded.float())
            main, indices = self.rcm.compress(tokens, rows, cols)
        return encode_container(height, width, size, self.config.model.latent_tokens_count,
            self.config.model.hyper_dim, main, indices.cpu().numpy())

    @torch.no_grad()
    def decompress(self, data):
        if self.training or self.stage != 2:
            raise RuntimeError('Image decompression requires a Stage-2 model in eval mode.')
        packet = decode_container(data)
        cfg = self.config.model
        if (packet['window'], packet['tokens'], packet['bits']) != (cfg.window_size, cfg.latent_tokens_count, cfg.hyper_dim):
            raise ValueError('Bitstream and model architecture differ')
        h, w = packet['height'], packet['width']
        rows, cols = (h + cfg.window_size - 1) // cfg.window_size, (w + cfg.window_size - 1) // cfg.window_size
        device = next(self.parameters()).device
        indices = torch.as_tensor(packet['indices'], device=device, dtype=torch.long)
        with torch.autocast(device_type=device.type, enabled=False):
            tokens = self.rcm.decompress(packet['main'], indices, rows, cols)
            image = self.decode(tokens, (1, 3, rows * cfg.window_size, cols * cfg.window_size))
        return image[:, :, :h, :w].clamp(0, 1)
