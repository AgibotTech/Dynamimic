from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _native_add(a, b):
        if a.dtype == tl.float32:
            return tl.inline_asm_elementwise(
                "add.rn.ftz.f32 $0, $1, $2;", constraints="=f,f,f",
                args=[a, b], dtype=tl.float32, is_pure=True, pack=1)
        return a + b

    @triton.jit
    def _tree_kernel(X, Y, FEATURES: tl.constexpr, BODIES: tl.constexpr,
                     PAD_BODIES: tl.constexpr, BLOCK: tl.constexpr,
                     ORDER: tl.constexpr, TRANSPOSE: tl.constexpr):
        pid = tl.program_id(0)
        chunks = tl.cdiv(FEATURES, BLOCK)
        batch = pid // chunks
        f = (pid % chunks) * BLOCK + tl.arange(0, BLOCK)
        b = tl.arange(0, PAD_BODIES)
        offsets = (batch * BODIES + b[:, None]) * FEATURES + f[None, :]
        mask = (b[:, None] < BODIES) & (f[None, :] < FEATURES)
        values = tl.load(X + offsets, mask, other=0)
        if TRANSPOSE:
            values = _native_add(values, tl.full(values.shape, 0, values.dtype))
        for k in tl.static_range(len(ORDER)):
            child = ORDER[k][0]
            parent = ORDER[k][1]
            if TRANSPOSE:
                source, target = parent, child
            else:
                source, target = child, parent
            src = tl.gather(values, tl.full((1, BLOCK), source, tl.int32), axis=0)
            if TRANSPOSE:
                summed = values + src
            else:
                summed = _native_add(values, src)
            values = tl.where(b[:, None] == target, summed, values)
        if TRANSPOSE:
            values = _native_add(values, tl.full(values.shape, 0, values.dtype))
        tl.store(Y + offsets, values, mask)


def native_subtree_sum(x, spec, dim):
    levels, parents, inverse, _, _ = spec
    values = [x.index_select(dim, idx) for idx in levels]
    for level in range(len(values) - 1, 0, -1):
        values[level - 1] = values[level - 1].index_add(dim, parents[level], values[level])
    return torch.cat(values, dim).index_select(dim, inverse)


def _native_transpose(x, spec, dim):
    dim %= x.ndim
    values = list((x + torch.zeros_like(x)).unbind(dim))
    for child, parent in spec[4]:
        values[child] = values[child] + values[parent]
    result = torch.stack(values, dim)
    return result + torch.zeros_like(result)


def _launch(x, spec, dim, transpose):
    if not x.is_cuda:
        return _native_transpose(x, spec, dim) if transpose else native_subtree_sum(x, spec, dim)
    if triton is None:
        raise RuntimeError("The fused PHYS CUDA tree kernels require Triton")
    dim %= x.ndim
    shape = x.shape
    features = math.prod(shape[dim + 1:])
    batches = math.prod(shape[:dim])
    bodies = shape[dim]
    x = x.contiguous()
    y = torch.empty_like(x)
    order = spec[4] if transpose else spec[3]
    block = min(8, triton.next_power_of_2(features))
    _tree_kernel[(batches * triton.cdiv(features, block),)](
        x, y, features, bodies, triton.next_power_of_2(bodies), block,
        order, transpose, num_warps=4, enable_fp_fusion=False)
    return y


class _Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, spec, dim, fused_forward):
        ctx.spec, ctx.dim, ctx.fused_forward = spec, dim, fused_forward
        return _launch(x, spec, dim, False) if fused_forward else native_subtree_sum(x, spec, dim)

    @staticmethod
    def backward(ctx, grad):
        return _Transpose.apply(grad, ctx.spec, ctx.dim, ctx.fused_forward), None, None, None


class _Transpose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, spec, dim, fused_forward):
        ctx.spec, ctx.dim, ctx.fused_forward = spec, dim, fused_forward
        return _launch(grad, spec, dim, True)

    @staticmethod
    def backward(ctx, grad):
        return _Sum.apply(grad, ctx.spec, ctx.dim, ctx.fused_forward), None, None, None


def subtree_sum(x, spec, dim, fused_forward=True):
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError("PHYS fused tree sums accept FP32/FP64 only; no BF16/FP16 path")
    return _Sum.apply(x, spec, dim, fused_forward)
