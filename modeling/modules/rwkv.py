"""Bi-directional RWKV, adapted from the original MRT/LALIC implementation."""
from functools import lru_cache
from pathlib import Path
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

@lru_cache(maxsize=2)
def load_biwkv(legacy=False):
    from torch.utils.cpp_extension import load
    root = Path(__file__).parent / "cuda"
    return load(name="mrt_biwkv_legacy" if legacy else "mrt_biwkv_paper", sources=[str(root / "biwkv4_op_new.cpp"),
                str(root / "biwkv4_cuda_new.cu")],
                extra_cuda_cflags=["-O3", "--use_fast_math", "--maxrregcount=60", f"-DMRT_LEGACY_RWKV={int(legacy)}"],
                verbose=False)

def run_biwkv(w, u, k, v, legacy=False):
    if not k.is_cuda:
        raise RuntimeError("MRT Bi-RWKV requires CUDA. Use --device cuda.")
    if k.shape[-1] < 16 or k.shape[-1] % 16:
        raise ValueError('Bi-RWKV channels must be positive multiples of 16')
    return BiWKV4.apply(w, u, k, v, legacy)

class BiWKV4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, u, k, v, legacy):
        half_mode = w.dtype == torch.half
        bf_mode = w.dtype == torch.bfloat16
        ctx.save_for_backward(w, u, k, v)
        w = w.float().contiguous()
        u = u.float().contiguous()
        k = k.float().contiguous()
        v = v.float().contiguous()
        ctx.extension = load_biwkv(legacy)
        y = ctx.extension.forward(w, u, k, v)
        if half_mode:
            y = y.half()
        elif bf_mode:
            y = y.bfloat16()
        return y

    @staticmethod
    def backward(ctx, gy):
        w, u, k, v = ctx.saved_tensors
        half_mode = w.dtype == torch.half
        bf_mode = w.dtype == torch.bfloat16
        gw, gu, gk, gv = ctx.extension.backward(
            w.float().contiguous(),
            u.float().contiguous(),
            k.float().contiguous(),
            v.float().contiguous(),
            gy.float().contiguous(),
        )
        if half_mode:
            return (gw.half(), gu.half(), gk.half(), gv.half(), None)
        elif bf_mode:
            return (gw.bfloat16(), gu.bfloat16(), gk.bfloat16(), gv.bfloat16(), None)
        else:
            return (gw, gu, gk, gv, None)


class SpatialMix(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)

        self.decay = nn.Parameter(torch.randn((dim,)))
        self.boost = nn.Parameter(torch.randn((dim,)))
        self.legacy_rwkv = False


    def forward(self, x):
        B, T, C = x.size()
        k = self.key(x)
        v = self.value(x)
        r = self.receptance(x)
        sr = torch.sigmoid(r)

        decay = self.decay.view(1, 1, -1).expand(B, T, -1) / T
        boost = self.boost.view(1, 1, -1).expand(B, T, -1)
        if self.legacy_rwkv:
            boost = boost / T

        x = run_biwkv(decay, boost, k, v, self.legacy_rwkv)
        x = sr * x
        x = self.output(x)
        return x


class ChannelMix(nn.Module):
    def __init__(self, dim, hidden_rate=4):
        super().__init__()
        self.dim = dim
        hidden_dim = int(hidden_rate * dim)

        self.key = nn.Linear(dim, hidden_dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        k = self.key(x)
        k = torch.square(torch.relu(k))
        kv = self.value(k)
        x = torch.sigmoid(self.receptance(x)) * kv
        return x


class BiRWKVBlock(nn.Module):
    def __init__(self, dim, hidden_rate=4, with_ckpt=False):
        super().__init__()
        self.with_ckpt = with_ckpt

        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.att = SpatialMix(dim)
        self.ffn = ChannelMix(dim, hidden_rate)
        self.gamma1 = nn.Parameter(torch.ones((dim)), requires_grad=True)
        self.gamma2 = nn.Parameter(torch.ones((dim)), requires_grad=True)

    def _forward(self, x):
        x = x + self.gamma1 * self.att(self.ln1(x))
        x = x + self.gamma2 * self.ffn(self.ln2(x))
        return x

    def forward(self, x):
        if self.with_ckpt and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        else:
            return self._forward(x)


class BiRWKVStack(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.depth = 2
        self.blocks = nn.ModuleList()
        for _ in range(self.depth):
            self.blocks.append(BiRWKVBlock(
                dim
            ))
    
    def forward(self, x):
        
        for idx in range(self.depth):
            x = self.blocks[idx](x)

        return x

