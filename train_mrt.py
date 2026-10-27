"""Single-GPU, two-stage MRT training with EMA and resumable optimizer state."""
import argparse
import json
import math
import os
import random
from pathlib import Path
import torch
from omegaconf import OmegaConf
from utils.config import load_config
from utils.checkpoint import (EMA, atomic_save, read_checkpoint, load_model_state,
                              initialize_stage1, initialize_stage2, migrate_state)
from data.images import training_loader, batches
from modeling.mrt import MRT, VQGANTeacher
from modeling.modules.losses import Stage1Loss, Stage2Loss


def learning_rate(config, step):
    opt, train = config.optimizer, config.training
    if step < opt.warmup_steps:
        return opt.learning_rate * (step + 1) / max(1, opt.warmup_steps)
    progress = min(1., (step - opt.warmup_steps) / max(1, train.max_steps - opt.warmup_steps))
    return opt.end_learning_rate + (opt.learning_rate - opt.end_learning_rate) * (1 + math.cos(math.pi * progress)) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', help='Full checkpoint-N.pt, including optimizer state')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--allow-random-init', action='store_true', help='For smoke tests only; skips TiTok initialization')
    parser.add_argument('overrides', nargs='*', help='OmegaConf key=value overrides')
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    if args.resume:
        config.training.resume = args.resume
    cfg = config.training
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('This trainer implements the paper single-GPU recipe; launch with python, not torchrun.')
    if not args.device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('MRT training requires a CUDA GPU and CUDA toolkit')
    if cfg.accumulation_steps < 1 or cfg.batch_size < 1 or cfg.save_every < 1 or cfg.log_every < 1:
        raise ValueError('Batch, accumulation, save and log intervals must be positive')
    device = torch.device(args.device)
    torch.cuda.set_device(device.index if device.index is not None else 0)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    # Keep entropy coding compatible with eval, which uses float32 without TF32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(cfg.output_dir)
    if (output / 'config.yaml').exists() and not cfg.resume:
        raise FileExistsError(f'Existing training run: {output}. Use --resume or a new output directory.')
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = read_checkpoint(cfg.resume) if cfg.resume else None
    if checkpoint:
        if 'optimizer' not in checkpoint:
            raise ValueError('Resume requires a full training checkpoint, not exported model weights')
        previous = checkpoint['config']
        if previous['model'] != OmegaConf.to_container(config.model) or previous['training']['stage'] != cfg.stage:
            raise ValueError('Cannot resume with a different model or training stage')
        if previous['loss'] != OmegaConf.to_container(config.loss):
            raise ValueError('Cannot resume with a different loss recipe')
    model = MRT(config)
    if checkpoint:
        load_model_state(model, checkpoint['model'])
    elif cfg.stage == 1:
        if cfg.init_titok:
            initialize_stage1(model, cfg.init_titok)
        elif not args.allow_random_init:
            raise ValueError('Stage 1 requires training.init_titok=/path/to/TiTok-L32/model.safetensors')
    else:
        initialize_stage2(model, cfg.init_stage1, cfg.teacher_weights)
    model.to(device).train()
    teacher = VQGANTeacher(cfg.teacher_weights).to(device) if cfg.stage == 1 else None
    objective = (Stage1Loss(config) if cfg.stage == 1 else Stage2Loss(config)).to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.optimizer.learning_rate,
        betas=tuple(config.optimizer.betas), weight_decay=config.optimizer.weight_decay)
    d_optimizer = None
    if cfg.stage == 2 and config.loss.adversarial_weight > 0:
        d_optimizer = torch.optim.AdamW(objective.discriminator.parameters(),
            lr=config.optimizer.discriminator_learning_rate, betas=tuple(config.optimizer.betas),
            weight_decay=config.optimizer.weight_decay)
    if cfg.precision not in ('fp32', 'fp16', 'bf16'):
        raise ValueError('training.precision must be fp32, fp16 or bf16')
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.precision == 'fp16')
    ema = EMA(model, cfg.ema_decay) if cfg.ema_decay > 0 else None
    step = 0
    if checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        objective.load_state_dict(checkpoint['objective'])
        if d_optimizer is not None:
            d_optimizer.load_state_dict(checkpoint['discriminator_optimizer'])
        scaler.load_state_dict(checkpoint['scaler'])
        if ema is not None:
            if checkpoint['ema'] is None:
                raise ValueError('Resume checkpoint does not contain EMA state')
            ema.shadow = {k: v.to(device) for k, v in migrate_state(checkpoint['ema']).items()}
        step = checkpoint['step']
        torch.set_rng_state(checkpoint['torch_rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        random.setstate(checkpoint['python_rng'])
        del checkpoint
    OmegaConf.save(config, output / 'config.yaml')
    data = batches(training_loader(config))
    dtype = torch.bfloat16 if cfg.precision == 'bf16' else torch.float16

    def save(final=False):
        payload = {'format_version': 1, 'config': OmegaConf.to_container(config, resolve=True),
                   'step': step, 'model': model.state_dict(), 'ema': ema.shadow if ema else None,
                   'optimizer': optimizer.state_dict(), 'objective': objective.state_dict(),
                   'discriminator_optimizer': d_optimizer.state_dict() if d_optimizer else None,
                   'scaler': scaler.state_dict(), 'torch_rng': torch.get_rng_state(),
                   'cuda_rng': torch.cuda.get_rng_state_all(), 'python_rng': random.getstate()}
        path = output / f'checkpoint-{step}.pt'
        atomic_save(payload, path)
        if final:
            atomic_save({k: payload[k] for k in ('format_version', 'config', 'step', 'model', 'ema')}, output / 'final.pt')
        print(f'Saved {path}', flush=True)

    print(f'MRT stage={cfg.stage}, rate_weight={config.loss.rate_weight}, start_step={step}, device={device}', flush=True)
    while step < cfg.max_steps:
        optimizer.zero_grad(set_to_none=True)
        if d_optimizer:
            d_optimizer.zero_grad(set_to_none=True)
        logs = {}
        batch_shapes = []
        d_active = d_optimizer is not None and objective.adversarial_active(step)
        lr = learning_rate(config, step)
        for group in optimizer.param_groups:
            group['lr'] = lr
        if d_optimizer:
            for group in d_optimizer.param_groups:
                group['lr'] = lr * config.optimizer.discriminator_learning_rate / config.optimizer.learning_rate
        for _ in range(cfg.accumulation_steps):
            images = next(data).to(device, non_blocking=True)
            batch_shapes.append(list(images.shape[-2:]))
            targets = teacher.encode(images) if teacher is not None else None
            with torch.autocast('cuda', dtype=dtype, enabled=cfg.precision != 'fp32'):
                reconstructed, result = model(images)
            # Pixel/entropy losses in float32; casts preserve generator gradients.
            if cfg.stage == 1:
                loss, values = objective(targets, reconstructed, result)
            else:
                loss, values = objective(images, reconstructed, result, step)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite generator loss at step {step}')
            scaler.scale(loss / cfg.accumulation_steps).backward()
            if d_active:
                d_loss = objective.discriminator_loss(images, reconstructed)
                scaler.scale(d_loss / cfg.accumulation_steps).backward()
                values['discriminator'] = d_loss.detach()
            for key, value in values.items():
                logs[key] = logs.get(key, 0.) + value.item() / cfg.accumulation_steps
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, cfg.max_grad_norm)
        d_norm = norm.new_zeros(())
        if d_active:
            scaler.unscale_(d_optimizer)
            d_norm = torch.nn.utils.clip_grad_norm_(objective.discriminator.parameters(), cfg.max_grad_norm)
        if not torch.isfinite(norm) or not torch.isfinite(d_norm):
            if scaler.is_enabled():
                scaler.update()
                print(f'Overflow at step {step}; reduced loss scale and skipped both optimizers.', flush=True)
                continue
            raise FloatingPointError(f'Non-finite gradients at step {step}')
        scaler.step(optimizer)
        if d_active:
            scaler.step(d_optimizer)
        scaler.update()
        if ema:
            ema.update(model)
        step += 1
        if step % cfg.log_every == 0 or step == 1:
            logs.update(step=step, learning_rate=lr, grad_norm=norm.item(), batch_shapes=batch_shapes)
            print(json.dumps(logs), flush=True)
            with (output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(logs) + '\n')
        if step % cfg.save_every == 0 and step < cfg.max_steps:
            save()
    save(final=True)


if __name__ == '__main__':
    main()
