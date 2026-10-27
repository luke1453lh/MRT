"""CPU bitstream checks and opt-in CUDA integration tests (no external weights)."""
import os
import unittest
from pathlib import Path
import tempfile
import numpy as np
import torch
from omegaconf import OmegaConf
from utils.bitstream import pack_indices, unpack_indices, encode_container, decode_container, HEADER
from utils.config import load_config
from utils.checkpoint import migrate_state, atomic_save, inference_model


class BitstreamTests(unittest.TestCase):
    def test_lfq_roundtrip_and_total_rate(self):
        for bits in (1, 4, 14, 16):
            values = np.random.default_rng(42).integers(0, 2**bits, size=3*2*32)
            blob = encode_container(513, 257, 256, 32, bits, b'abcd', values)
            packet = decode_container(blob)
            np.testing.assert_array_equal(packet['indices'], values)
            self.assertEqual(len(blob), HEADER.size + 4 + (len(values) * bits + 7)//8)
        for count in (1, 3, 7):
            values = np.arange(count)
            np.testing.assert_array_equal(unpack_indices(pack_indices(values, 14), count, 14), values)

    def test_bad_streams_rejected(self):
        valid = encode_container(256, 256, 256, 32, 14, b'a', np.arange(32))
        for data in (b'', valid[:-1], valid + b'x', b'BAD!' + valid[4:]):
            with self.assertRaises(ValueError):
                decode_container(data)
        with self.assertRaises(ValueError):
            pack_indices([16384], 14)

    def test_legacy_parameter_mapping(self):
        value = torch.zeros(1)
        result = migrate_state({'compress_model.hyperEncoder.mlp.fc1.weight': value,
                                'pixel_decoder.conv_in.weight': value,
                                'pixel_quantize.embedding.weight': value})
        self.assertEqual(set(result), {'rcm.hyper_encoder.mlp.fc1.weight',
                         'pixel_generator.conv_in.weight', 'pixel_codebook.weight'})

    def test_stage2_inherits_paper_config(self):
        config = load_config('configs/stage2.yaml')
        self.assertEqual(config.training.stage, 2)
        self.assertEqual(config.data.crop_size, 512)
        self.assertEqual(config.loss.entropy_weight, 0.25)
        self.assertEqual(config.loss.stage2_lfq_weight, 0.)


@unittest.skipUnless(os.environ.get('MRT_TEST_CUDA') == '1' and torch.cuda.is_available(), 'Set MRT_TEST_CUDA=1 for CUDA integration')
class CudaTests(unittest.TestCase):
    @staticmethod
    def config(stage):
        return load_config(f'configs/stage{stage}.yaml', [
            'model.width=64', 'model.depth=4', 'model.heads=4',
            'model.rcm_channels=64', 'model.rcm_depth=1',
            'training.gradient_checkpointing=true',
            'loss.perceptual_weight=0', 'loss.adversarial_weight=0.05', 'loss.discriminator_start=0'])

    def test_paper_biwkv_matches_reference_and_gradients(self):
        from modeling.modules.rwkv import run_biwkv
        for length in (17, 32, 65, 289):
            torch.manual_seed(4)
            w = (torch.rand(16, device='cuda') * .1).requires_grad_()
            u = (torch.rand(16, device='cuda') * .1).requires_grad_()
            k = (torch.randn(2, length, 16, device='cuda') * .2).requires_grad_()
            v = torch.randn_like(k, requires_grad=True)
            actual = run_biwkv(w.expand(2, length, -1), u.expand(2, length, -1), k, v)
            positions = torch.arange(length, device='cuda')
            distance = (positions[:, None] - positions).abs()
            logits = k[:, None] - (distance - 1)[None, :, :, None] * w
            diagonal = torch.eye(length, device='cuda', dtype=torch.bool)[None, :, :, None]
            logits = torch.where(diagonal, k[:, None] + u, logits)
            expected = (logits.softmax(2) * v[:, None]).sum(2)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            grad = torch.randn_like(actual)
            actual_grads = torch.autograd.grad(actual, (w, u, k, v), grad)
            expected_grads = torch.autograd.grad(expected, (w, u, k, v), grad)
            for a, b in zip(actual_grads, expected_grads):
                torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    def test_stage1_gradients(self):
        from modeling.mrt import MRT
        from modeling.modules.losses import Stage1Loss
        model = MRT(self.config(1)).cuda().train()
        image = torch.rand(1, 3, 256, 512, device='cuda')
        logits, result = model(image)
        self.assertEqual(tuple(logits.shape), (1, 1024, 16, 32))
        target = torch.randint(1024, (1, 16, 32), device='cuda')
        loss, metrics = Stage1Loss(model.config)(target, logits, result)
        loss.backward()
        for parameter in (model.latent_tokens, model.encoder.patch_embed.weight,
                          model.rcm.analysis.input_projection.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(metrics['z_bpp'].item(), 0)

    def test_stage2_freeze_and_adversarial_gradients(self):
        from modeling.mrt import MRT
        from modeling.modules.losses import Stage2Loss
        model = MRT(self.config(2)).cuda().train()
        objective = Stage2Loss(model.config).cuda()
        image = torch.rand(1, 3, 256, 256, device='cuda')
        reconstructed, result = model(image)
        loss, _ = objective(image, reconstructed, result, 0)
        loss.backward()
        self.assertFalse(model.encoder.training)
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
        self.assertIsNone(model.latent_tokens.grad)
        self.assertTrue(torch.isfinite(model.rcm.analysis.input_projection.weight.grad).all())
        self.assertTrue(all(p.grad is None for p in objective.discriminator.parameters()))
        objective.discriminator_loss(image, reconstructed).backward()
        self.assertTrue(any(p.grad is not None for p in objective.discriminator.parameters()))

    def test_legacy_weight_migration_and_codec(self):
        from modeling.mrt import MRT
        from utils.checkpoint import RENAMES
        config = self.config(2)
        model = MRT(config).cuda().eval()
        old_state = {}
        for key, value in model.state_dict().items():
            for old, new in reversed(RENAMES):
                key = key.replace(new, old)
            old_state[key] = value
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'legacy.bin'
            atomic_save(old_state, path)
            del model
            legacy = inference_model(path, config=config)
            self.assertTrue(legacy.config.model.legacy_rwkv)
            image = torch.rand(1, 3, 256, 256, device='cuda')
            payload = legacy.compress(image)
            with torch.no_grad():
                expected, _ = legacy(image)
            torch.testing.assert_close(legacy.decompress(payload), expected.clamp(0, 1), atol=2e-5, rtol=2e-5)

    def test_independent_decoder_and_checkpoint_roundtrip(self):
        from modeling.mrt import MRT
        from eval_mrt import evaluate
        from PIL import Image
        config = self.config(2)
        model = MRT(config).cuda().eval()
        model.update(force=True)
        image = torch.rand(1, 3, 257, 129, device='cuda')
        payload = model.compress(image)
        decoded = model.decompress(payload)
        self.assertEqual(decoded.shape, image.shape)
        padded = torch.nn.functional.pad(image, (0, 127, 0, 255))
        with torch.no_grad():
            forward, _ = model(padded)
        torch.testing.assert_close(decoded, forward[:, :, :257, :129].clamp(0, 1), atol=2e-5, rtol=2e-5)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint = directory / 'model.pt'
            atomic_save({'model': model.state_dict(), 'config': OmegaConf.to_container(config)}, checkpoint)
            del model
            restored = inference_model(checkpoint)
            torch.testing.assert_close(restored.decompress(payload), decoded, atol=1e-6, rtol=1e-6)
            image_path = directory / 'input.png'
            Image.fromarray(np.zeros((257, 129, 3), dtype=np.uint8)).save(image_path)
            result = evaluate(restored, image_path, directory/'eval', ['psnr'])
            self.assertGreater(result['bpp'], result['payload_bpp'])
            self.assertTrue((directory/'eval'/'summary.json').is_file())


if __name__ == '__main__':
    unittest.main()
