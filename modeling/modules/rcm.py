"""RWKV Compression Model: LFQ hyperprior and channel-wise Gaussian context."""
import torch
from torch import nn
from einops import rearrange
from timm.layers import Mlp
from compressai.entropy_models import GaussianConditional
from compressai.models import CompressionModel
from compressai.ops import quantize_ste
from compressai.ans import BufferedRansEncoder, RansDecoder
from .rwkv import BiRWKVBlock, BiRWKVStack
from modeling.quantizer.lfq import LookupFreeQuantizer


class HyperEncoder(nn.Module):
    def __init__(self, channels, hyper_dim):
        super().__init__()
        self.blocks = nn.ModuleList([BiRWKVBlock(channels) for _ in range(2)])
        self.mlp = Mlp(channels, out_features=hyper_dim)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.mlp(x)


class HyperDecoder(nn.Module):
    def __init__(self, hyper_dim, channels):
        super().__init__()
        self.mlp = Mlp(hyper_dim, out_features=channels * 2)
        self.blocks = nn.ModuleList([BiRWKVBlock(channels * 2) for _ in range(2)])

    def forward(self, x):
        x = self.mlp(x)
        for block in self.blocks:
            x = block(x)
        return x


class AnalysisTransform(nn.Module):
    def __init__(self, latent_dim, channels, depth):
        super().__init__()
        self.input_projection = nn.Linear(latent_dim, channels)
        self.ln_pre = nn.LayerNorm(channels)
        self.blocks = nn.ModuleList([BiRWKVBlock(channels) for _ in range(depth)])

    def forward(self, x):
        x = self.ln_pre(self.input_projection(x))
        for block in self.blocks:
            x = block(x)
        return x


class SynthesisTransform(nn.Module):
    def __init__(self, channels, latent_dim, depth):
        super().__init__()
        self.ln_pre = nn.LayerNorm(channels)
        self.blocks = nn.ModuleList([BiRWKVBlock(channels) for _ in range(depth)])
        self.ln_post = nn.LayerNorm(channels)
        self.output_projection = Mlp(channels, out_features=latent_dim)

    def forward(self, x):
        x = self.ln_pre(x)
        for block in self.blocks:
            x = block(x)
        return self.output_projection(self.ln_post(x))


class RWKVCompressionModel(CompressionModel):
    def __init__(self, config):
        super().__init__()
        cfg = config.model
        channels, hyper_dim = cfg.rcm_channels, cfg.hyper_dim
        self.hyper_dim = hyper_dim
        self.num_slices = cfg.channel_slices
        if channels % self.num_slices:
            raise ValueError('rcm_channels must be divisible by channel_slices')
        self.slice_channels = channels // self.num_slices
        self.analysis = AnalysisTransform(cfg.latent_dim, channels, cfg.rcm_depth)
        self.synthesis = SynthesisTransform(channels, cfg.latent_dim, cfg.rcm_depth)
        self.hyper_encoder = HyperEncoder(channels, hyper_dim)
        self.hyper_decoder = HyperDecoder(hyper_dim, channels)
        self.hyper_quantizer = LookupFreeQuantizer(dim=hyper_dim, codebook_size=2**hyper_dim)
        self.gaussian_conditional = GaussianConditional(None)
        self.compute_auxiliary = config.training.stage == 1 or config.loss.stage2_lfq_weight > 0
        self.entropy_weight = config.loss.entropy_weight
        self.commitment_weight = config.loss.commitment_weight
        self.mean_context = nn.ModuleList()
        self.scale_context = nn.ModuleList()
        self.mean_prediction = nn.ModuleList()
        self.scale_prediction = nn.ModuleList()
        self.residual_prediction = nn.ModuleList()
        for i in range(self.num_slices):
            support = channels + i * self.slice_channels
            self.mean_context.append(nn.Sequential(BiRWKVStack(support)))
            self.scale_context.append(nn.Sequential(BiRWKVStack(support)))
            self.mean_prediction.append(nn.Sequential(Mlp(support, hidden_features=128, out_features=self.slice_channels)))
            self.scale_prediction.append(nn.Sequential(Mlp(support, hidden_features=128, out_features=self.slice_channels)))
            self.residual_prediction.append(nn.Sequential(
                BiRWKVStack(support + self.slice_channels),
                Mlp(support + self.slice_channels, hidden_features=128, out_features=self.slice_channels)))

    def _hyper(self, y):
        z = self.hyper_encoder(y).transpose(1, 2)
        (z_hat, entropy, indices), breakdown = self.hyper_quantizer(z, return_loss_breakdown=True, return_loss=self.compute_auxiliary)
        return z_hat.transpose(1, 2), indices, entropy, breakdown.commitment

    def _context(self, i, means, scales, decoded):
        support = self.mean_context[i](torch.cat([means] + decoded, dim=-1))
        mu = self.mean_prediction[i](support).transpose(1, 2).unsqueeze(-1)
        scale = self.scale_prediction[i](self.scale_context[i](torch.cat([scales] + decoded, dim=-1)))
        return support, mu, scale.transpose(1, 2).unsqueeze(-1)

    def _refine(self, i, support, y_hat):
        y_hat = y_hat.squeeze(-1).transpose(1, 2)
        return y_hat + 0.5 * self.residual_prediction[i](torch.cat([support, y_hat], dim=-1)).tanh()

    def forward(self, tokens, rows, cols):
        tokens = rearrange(tokens, '(b h w) n c -> b (n h w) c', h=rows, w=cols)
        y = self.analysis(tokens)
        z_hat, _, entropy, commitment = self._hyper(y)
        scales, means = self.hyper_decoder(z_hat).chunk(2, dim=-1)
        decoded, likelihoods = [], []
        for i, part in enumerate(y.chunk(self.num_slices, dim=-1)):
            support, mu, scale = self._context(i, means, scales, decoded)
            part = part.transpose(1, 2).unsqueeze(-1)
            _, likelihood = self.gaussian_conditional(part, scale, mu)
            decoded.append(self._refine(i, support, quantize_ste(part - mu) + mu))
            likelihoods.append(likelihood)
        restored = self.synthesis(torch.cat(decoded, dim=-1))
        return {
            'x_hat': rearrange(restored, 'b (n h w) c -> (b h w) n c', h=rows, w=cols),
            'likelihoods': likelihoods,
            'lfq_loss': self.entropy_weight * entropy + self.commitment_weight * commitment,
            'entropy_loss': entropy, 'commitment_loss': commitment,
            'hyper_bits': y.shape[0] * y.shape[1] * self.hyper_dim,
        }

    def _cdf(self):
        if self.gaussian_conditional.quantized_cdf.numel() == 0:
            raise RuntimeError('Call model.update() before entropy coding.')
        gc = self.gaussian_conditional
        return gc.quantized_cdf.tolist(), gc.cdf_length.tolist(), gc.offset.tolist()

    @torch.no_grad()
    def compress(self, tokens, rows, cols):
        if self.training:
            raise RuntimeError('Entropy coding requires model.eval().')
        tokens = rearrange(tokens, '(b h w) n c -> b (n h w) c', h=rows, w=cols)
        if tokens.shape[0] != 1:
            raise ValueError('Compress one image per bitstream.')
        y = self.analysis(tokens)
        z_hat, indices, _, _ = self._hyper(y)
        scales, means = self.hyper_decoder(z_hat).chunk(2, dim=-1)
        decoded, symbols, indexes = [], [], []
        for i, part in enumerate(y.chunk(self.num_slices, dim=-1)):
            support, mu, scale = self._context(i, means, scales, decoded)
            part = part.transpose(1, 2).unsqueeze(-1)
            index = self.gaussian_conditional.build_indexes(scale)
            quantized = self.gaussian_conditional.quantize(part, 'symbols', mu)
            symbols.extend(quantized.flatten().tolist())
            indexes.extend(index.flatten().tolist())
            decoded.append(self._refine(i, support, quantized + mu))
        encoder = BufferedRansEncoder()
        encoder.encode_with_indexes(symbols, indexes, *self._cdf())
        return encoder.flush(), indices

    @torch.no_grad()
    def decompress(self, payload, indices, rows, cols):
        # Decode LFQ directly from transmitted indices; no encoder-side tensor is needed.
        z_hat = self.hyper_quantizer.indices_to_bits(indices).float().mul(2).sub(1).unsqueeze(0)
        scales, means = self.hyper_decoder(z_hat).chunk(2, dim=-1)
        decoder = RansDecoder()
        decoder.set_stream(payload)
        cdf = self._cdf()
        decoded = []
        for i in range(self.num_slices):
            support, mu, scale = self._context(i, means, scales, decoded)
            indexes = self.gaussian_conditional.build_indexes(scale)
            symbols = decoder.decode_stream(indexes.flatten().tolist(), *cdf)
            quantized = torch.tensor(symbols, device=mu.device, dtype=mu.dtype).reshape_as(mu)
            decoded.append(self._refine(i, support, quantized + mu))
        restored = self.synthesis(torch.cat(decoded, dim=-1))
        return rearrange(restored, 'b (n h w) c -> (b h w) n c', h=rows, w=cols)
