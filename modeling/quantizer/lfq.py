"""Single-codebook lookup-free quantization for the MRT hyperprior.

Adapted from the original SEED-Voken / vector-quantize-pytorch LFQ implementation.
Codes are +/-1; integer indices store channel zero in the least significant bit.
"""
from collections import namedtuple
import torch
from torch import nn
from torch.nn import functional as F

LossBreakdown = namedtuple('LossBreakdown', ['per_sample_entropy', 'codebook_entropy', 'commitment'])


class LookupFreeQuantizer(nn.Module):
    def __init__(self, dim, codebook_size):
        super().__init__()
        if codebook_size != 2**dim:
            raise ValueError('LFQ alphabet must have 2**dim entries')
        self.dim = dim
        self.codebook_size = codebook_size
        self.register_buffer('mask', 2**torch.arange(dim), persistent=False)
        codes = ((torch.arange(codebook_size)[:, None] & self.mask) != 0).float() * 2 - 1
        self.register_buffer('codebook', codes, persistent=False)

    def indices_to_bits(self, indices):
        return (indices.unsqueeze(-1) & self.mask) != 0

    def forward(self, features, return_loss_breakdown=True, return_loss=True):
        # features: B x hyper_dim x sequence. Auxiliary entropy always uses float32.
        values = features.transpose(1, 2).float()
        codes = torch.where(values > 0, 1., -1.)
        indices = ((codes > 0).long() * self.mask).sum(-1).flatten()
        sample_entropy = codebook_entropy = commitment = values.new_zeros(())
        if self.training and return_loss:
            logits = 20 * (values @ self.codebook.t()) # Original LFQ temperature=0.1.
            probabilities = logits.softmax(-1)
            sample_entropy = -(probabilities * logits.log_softmax(-1)).sum(-1).mean()
            average = probabilities.mean(dim=(0, 1))
            codebook_entropy = -(average * (average + 1e-5).log()).sum()
            commitment = F.mse_loss(values, codes.detach())
        quantized = values + (codes - values).detach()
        result = (quantized.transpose(1, 2), sample_entropy - codebook_entropy, indices)
        if return_loss_breakdown:
            return result, LossBreakdown(sample_entropy, codebook_entropy, commitment)
        return result
