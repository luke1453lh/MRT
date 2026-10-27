"""Checkpoint IO and explicit migration of historical MRT parameter names."""
from pathlib import Path
import warnings
import torch
from omegaconf import OmegaConf


RENAMES = (
    ('.control_transformer.', '.global_rwkv.'),
    ('compress_model.', 'rcm.'), ('pixel_decoder.', 'pixel_generator.'),
    ('pixel_quantize.embedding.', 'pixel_codebook.'),
    ('rcm.encoder.', 'rcm.analysis.'), ('rcm.decoder.', 'rcm.synthesis.'),
    ('rcm.hyperEncoder.', 'rcm.hyper_encoder.'), ('rcm.hyperDecoder.', 'rcm.hyper_decoder.'),
    ('rcm.quntizer.', 'rcm.hyper_quantizer.'),
    ('rcm.atten_mean.', 'rcm.mean_context.'), ('rcm.atten_scale.', 'rcm.scale_context.'),
    ('rcm.cc_mean_transforms.', 'rcm.mean_prediction.'),
    ('rcm.cc_scale_transforms.', 'rcm.scale_prediction.'),
    ('rcm.lrp_transforms.', 'rcm.residual_prediction.'),
    ('rcm.analysis.in_latent.', 'rcm.analysis.input_projection.'),
    ('rcm.analysis.transformer.', 'rcm.analysis.blocks.'),
    ('rcm.synthesis.fusion.', 'rcm.synthesis.blocks.'),
    ('rcm.synthesis.out.', 'rcm.synthesis.output_projection.'),
)


def read_checkpoint(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        return load_file(str(path), device='cpu')
    return torch.load(path, map_location='cpu', weights_only=True)


def model_state(checkpoint, use_ema=True):
    if use_ema and checkpoint.get('ema') is not None:
        return checkpoint['ema']
    return checkpoint.get('model', checkpoint)


def migrate_state(state):
    result, removed = {}, []
    for key, value in state.items():
        key = key.removeprefix('module.')
        for old, new in RENAMES:
            key = key.replace(old, new)
        if key.startswith('quantize.') or key in (
            'rcm.encoder_global_mebedding', 'rcm.decoder_global_mebedding',
            'rcm.analysis.ln_post.weight', 'rcm.analysis.ln_post.bias'):
            removed.append(key)
            continue
        result[key] = value
    if removed:
        warnings.warn(f'Removed {len(removed)} obsolete, unused legacy parameters.')
    return result


def load_model_state(model, state, stage1_init=False):
    state = migrate_state(state)
    # Entropy CDF buffers have data-dependent shapes; resize before strict loading.
    gc = model.rcm.gaussian_conditional
    for name in ('_quantized_cdf', '_offset', '_cdf_length', 'scale_table'):
        key = 'rcm.gaussian_conditional.' + name
        if key in state:
            setattr(gc, name, torch.empty_like(state[key], device=next(model.parameters()).device))
    report = model.load_state_dict(state, strict=False)
    allowed = ('pixel_codebook.', 'pixel_generator.') if stage1_init else ()
    missing = [k for k in report.missing_keys if not k.startswith(allowed)]
    if missing or report.unexpected_keys:
        raise RuntimeError(f'Checkpoint mismatch: missing={missing}, unexpected={report.unexpected_keys}')


def initialize_stage1(model, path):
    state = migrate_state(model_state(read_checkpoint(path)))
    own = model.state_dict()
    # TiTok supplies the local Transformer and latent embeddings; RWKV/RCM start fresh.
    expected = {k for k in own if (k.startswith(('encoder.', 'decoder.')) and
                '.global_rwkv.' not in k) or k == 'latent_tokens'}
    missing = sorted(expected - state.keys())
    mismatch = [k for k in expected & state.keys() if own[k].shape != state[k].shape]
    if missing or mismatch:
        raise RuntimeError(f'Expected original TiTok-L32 checkpoint: missing={missing}, shape_mismatch={mismatch}')
    model.load_state_dict({k: state[k] for k in expected}, strict=False)


def initialize_stage2(model, stage1_path, teacher_path):
    checkpoint = read_checkpoint(stage1_path)
    if 'config' in checkpoint and checkpoint['config']['training']['stage'] != 1:
        raise ValueError('init_stage1 must contain Stage-1 weights; use --resume for Stage 2.')
    if 'config' in checkpoint:
        source_model = dict(checkpoint['config']['model'])
        source_model.setdefault('legacy_rwkv', True)
        if source_model != OmegaConf.to_container(model.config.model):
            raise ValueError('Stage-1 and Stage-2 model configurations must match, including legacy_rwkv.')
    elif not model.config.model.legacy_rwkv:
        raise ValueError('Raw historical Stage-1 weights require model.legacy_rwkv=true for Stage 2.')
    load_model_state(model, model_state(checkpoint), stage1_init=True)
    teacher = read_checkpoint(teacher_path)
    model.pixel_generator.load_state_dict({k.removeprefix('decoder.'): v for k, v in teacher.items()
                                          if k.startswith('decoder.')}, strict=True)
    model.pixel_codebook.load_state_dict({'weight': teacher['quantize.embedding.weight']}, strict=True)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.parameter_names = set(dict(model.named_parameters()))

    @torch.no_grad()
    def update(self, model):
        for name, value in model.state_dict().items():
            if name in self.parameter_names and value.is_floating_point():
                self.shadow[name].lerp_(value.detach(), 1 - self.decay)
            else:
                self.shadow[name].copy_(value)


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def inference_model(checkpoint_path, config=None, use_ema=True, device='cuda'):
    from modeling.mrt import MRT
    checkpoint = read_checkpoint(checkpoint_path)
    if config is None:
        if 'config' not in checkpoint:
            raise ValueError('Legacy raw weights need --config configs/stage2.yaml')
        config = OmegaConf.create(checkpoint['config'])
    if config.training.stage != 2:
        raise ValueError('Evaluation requires a Stage-2 checkpoint')
    if 'config' not in checkpoint:
        config = OmegaConf.create(OmegaConf.to_container(config))
        config.model.legacy_rwkv = True
        warnings.warn('Raw historical MRT weights: enabling legacy Bi-RWKV numerical behavior.')
    model = MRT(config)
    load_model_state(model, model_state(checkpoint, use_ema))
    model.weights_source = "ema" if use_ema and checkpoint.get("ema") is not None else "model"
    model = model.to(device).eval()
    model.update(force=True)
    return model
