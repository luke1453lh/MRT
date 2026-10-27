# Copyright (2024) Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""MRT paper objectives: Eq. 7 (latent alignment) and Eq. 8 (pixel tuning)."""
import torch
from torch import nn
from torch.nn import functional as F
from .discriminator import NLayerDiscriminator


def rates(result):
    y_bpp = sum(-p.float().clamp_min(1e-9).log2().sum() for p in result['likelihoods']) / result['num_pixels']
    z_bpp = y_bpp.new_tensor(result['hyper_bits'] / result['num_pixels'])
    return y_bpp, z_bpp


class Stage1Loss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.rate_weight = config.loss.rate_weight

    def forward(self, targets, logits, result):
        ce = F.cross_entropy(logits.float().flatten(2), targets.long().reshape(logits.shape[0], -1))
        y_bpp, z_bpp = rates(result)
        total = ce + result['lfq_loss'] + result['latent_loss'] + self.rate_weight * y_bpp
        return total, {'loss': total.detach(), 'cross_entropy': ce.detach(),
                      'latent_mse': result['latent_loss'].detach(), 'lfq': result['lfq_loss'].detach(),
                      'y_bpp': y_bpp.detach(), 'z_bpp': z_bpp, 'estimated_bpp': (y_bpp + z_bpp).detach()}


class Stage2Loss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.cfg = config.loss
        self.discriminator = NLayerDiscriminator()
        self.perceptual = None
        if self.cfg.perceptual_weight:
            from lpips import LPIPS
            self.perceptual = LPIPS(net='vgg').eval().requires_grad_(False)

    def adversarial_active(self, step):
        return step >= self.cfg.discriminator_start and self.cfg.adversarial_weight > 0

    def forward(self, images, reconstructed, result, step):
        images, reconstructed = images.float(), reconstructed.float()
        l1 = F.l1_loss(reconstructed, images)
        perceptual = l1.new_zeros(())
        if self.perceptual is not None:
            self.perceptual.eval()
            perceptual = self.perceptual(reconstructed, images, normalize=True).mean()
        adversarial = l1.new_zeros(())
        self.discriminator.requires_grad_(False)
        if self.adversarial_active(step):
            adversarial = -self.discriminator(reconstructed).mean()
        y_bpp, z_bpp = rates(result)
        total = (l1 + self.cfg.perceptual_weight * perceptual + self.cfg.adversarial_weight * adversarial
                 + self.cfg.rate_weight * y_bpp + self.cfg.stage2_lfq_weight * result['lfq_loss'])
        return total, {'loss': total.detach(), 'l1': l1.detach(), 'perceptual': perceptual.detach(),
                      'adversarial': adversarial.detach(), 'y_bpp': y_bpp.detach(),
                      'z_bpp': z_bpp, 'estimated_bpp': (y_bpp + z_bpp).detach()}

    def discriminator_loss(self, images, reconstructed):
        self.discriminator.requires_grad_(True)
        real = self.discriminator(images.detach().float())
        fake = self.discriminator(reconstructed.detach().float())
        return 0.5 * (F.relu(1 - real).mean() + F.relu(1 + fake).mean())
