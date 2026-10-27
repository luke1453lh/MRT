"""Batch-wide PiD-style augmentation, including folder and shard inputs."""
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torchvision.transforms import functional as TF
from data.images import RandomResolutionBatchCollator, training_loader, batches
from utils.config import load_config


class MultiscaleTests(unittest.TestCase):
    def test_independent_axes_and_square_option(self):
        torch.manual_seed(42)
        rectangular = RandomResolutionBatchCollator()
        shapes = {rectangular.sample_shape() for _ in range(200)}
        self.assertEqual(shapes, {(h, w) for h in (512, 768, 1024) for w in (512, 768, 1024)})
        square = RandomResolutionBatchCollator(rectangular=False)
        self.assertEqual({square.sample_shape() for _ in range(100)}, {(s, s) for s in (512, 768, 1024)})

    def test_aspect_preserving_resize_and_batch_consistency(self):
        collator = RandomResolutionBatchCollator(horizontal_flip=False, vertical_flip=False)
        samples = [Image.new('RGB', (600, 300), (255, 0, 0)), Image.new('RGB', (300, 600), (0, 255, 0))]
        with patch.object(collator, 'sample_shape', return_value=(768, 512)), patch('data.images.TF.resize', wraps=TF.resize) as resize:
            batch = collator(samples)
        self.assertEqual(tuple(batch.shape), (2, 3, 768, 512))
        self.assertEqual([call.args[1] for call in resize.call_args_list], [[768, 1536], [1024, 512]])
        self.assertTrue(torch.all(batch[0, 0] == 1))
        self.assertTrue(torch.all(batch[1, 1] == 1))
        self.assertGreaterEqual(batch.min().item(), 0)
        self.assertLessEqual(batch.max().item(), 1)

    def test_all_three_square_sizes(self):
        collator = RandomResolutionBatchCollator(rectangular=False, horizontal_flip=False, vertical_flip=False)
        for size in (512, 768, 1024):
            with patch.object(collator, 'sample_shape', return_value=(size, size)):
                batch = collator([Image.new('RGB', (700, 900))])
            self.assertEqual(tuple(batch.shape), (1, 3, size, size))

    def test_folder_and_webdataset_batches(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for i, shape in enumerate([(600, 800), (900, 500), (300, 400), (800, 600)]):
                Image.new('RGB', shape, (i * 30, 100, 0)).save(directory / f'{i}.png')
            folder = load_config('configs/stage1.yaml', [f'data.train_images={directory}', 'data.num_workers=0', 'training.batch_size=2'])
            batch = next(batches(training_loader(folder)))
            self.assertEqual(tuple(batch.shape[:2]), (2, 3))
            self.assertIn(batch.shape[-2], (512, 768, 1024))
            self.assertIn(batch.shape[-1], (512, 768, 1024))
            shard = directory / 'images.tar'
            with tarfile.open(shard, 'w') as archive:
                for path in sorted(directory.glob('*.png')):
                    archive.add(path, arcname=path.name)
            config = load_config('configs/stage2.yaml', [f'data.train_shards={shard}', 'data.num_workers=0', 'training.batch_size=2'])
            batch = next(batches(training_loader(config)))
            self.assertEqual(tuple(batch.shape[:2]), (2, 3))
            self.assertIn(batch.shape[-2], (512, 768, 1024))
            self.assertIn(batch.shape[-1], (512, 768, 1024))
            # Old configs and explicit opt-out still use the existing fixed transform.
            folder.data.train_sizes = None
            folder.data.crop_size = 256
            self.assertEqual(tuple(next(batches(training_loader(folder))).shape), (2, 3, 256, 256))

    def test_config_inheritance_and_invalid_sizes(self):
        config = load_config('configs/stage2.yaml')
        self.assertEqual(list(config.data.train_sizes), [512, 768, 1024])
        for value in ('[]', '[512,700]', '[512,512]', '[0,512]', '512', '[512.0]'):
            with self.assertRaises(ValueError):
                load_config('configs/stage1.yaml', [f'data.train_sizes={value}'])


@unittest.skipUnless(os.environ.get('MRT_TEST_CUDA') == '1' and torch.cuda.is_available(),
                     'Set MRT_TEST_CUDA=1 for CUDA integration')
class MultiscaleCudaTests(unittest.TestCase):
    def test_three_sizes_and_rectangular_gradients(self):
        from modeling.mrt import MRT
        from modeling.modules.losses import Stage1Loss
        config = load_config('configs/stage1.yaml', [
            'model.width=64', 'model.depth=4', 'model.heads=4',
            'model.rcm_channels=64', 'model.rcm_depth=1'])
        model = MRT(config).cuda().train()
        objective = Stage1Loss(config)
        for height, width in ((512, 512), (768, 768), (1024, 1024), (512, 1024)):
            model.zero_grad(set_to_none=True)
            image = torch.rand(1, 3, height, width, device='cuda')
            logits, result = model(image)
            self.assertEqual(tuple(logits.shape), (1, 1024, height // 16, width // 16))
            targets = torch.randint(1024, (1, height // 16, width // 16), device='cuda')
            loss, _ = objective(targets, logits, result)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(model.latent_tokens.grad).all())
            self.assertEqual(result['num_pixels'], height * width)


if __name__ == '__main__':
    unittest.main()
