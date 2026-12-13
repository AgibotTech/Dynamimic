from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from .spd_solve import spd_solve

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _fixed_solve_kernel(L, B, Y, X, DA,
                            LBS: tl.constexpr, LRS: tl.constexpr, LCS: tl.constexpr,
                            BBS: tl.constexpr, BRS: tl.constexpr,
                            XBS: tl.constexpr, XRS: tl.constexpr,
                            WRITE_RHS: tl.constexpr, WRITE_MATRIX: tl.constexpr,
                            BLOCK: tl.constexpr):
        batch = tl.program_id(0)
        row = tl.arange(0, BLOCK)
        valid = row < 35
        residual = tl.load(B + batch * BBS + row * BRS, valid, other=0)
        for i in tl.static_range(35):
            diagonal = tl.load(L + batch * LBS + i * LRS + i * LCS)
            value = tl.sum(tl.where(row == i, residual, 0), axis=0)
            solved = tl.div_rn(value, diagonal)
            active = valid & (row > i)
            column = tl.load(L + batch * LBS + row * LRS + i * LCS, active, other=0)
            residual = tl.where(active, residual - column * solved, residual)
            residual = tl.where(row == i, solved, residual)
        for j in tl.static_range(35):
            i = 34 - j
            diagonal = tl.load(L + batch * LBS + i * LRS + i * LCS)
            value = tl.sum(tl.where(row == i, residual, 0), axis=0)
            solved = tl.div_rn(value, diagonal)
            active = valid & (row < i)
            column = tl.load(L + batch * LBS + i * LRS + row * LCS, active, other=0)
            residual = tl.where(active, residual - column * solved, residual)
            residual = tl.where(row == i, solved, residual)
        if WRITE_RHS:
            tl.store(Y + batch * 35 + row, residual, valid)
        if WRITE_MATRIX:
            solution = tl.load(X + batch * XBS + row * XRS, valid, other=0)
            raw = -(residual[:, None] * solution[None, :])
            raw_transpose = -(solution[:, None] * residual[None, :])
            grad = (raw + raw_transpose) * 0.5
            tl.store(DA + batch * 1225 + row[:, None] * 35 + row[None, :],
                     grad, valid[:, None] & valid[None, :])


def supported(matrix: torch.Tensor, rhs: torch.Tensor, factor: torch.Tensor) -> bool:
    return bool(
        triton is not None and matrix.is_cuda
        and matrix.dtype == rhs.dtype == factor.dtype == torch.float32
        and matrix.device == rhs.device == factor.device
        and matrix.ndim == rhs.ndim == factor.ndim == 3
        and matrix.shape[-2:] == factor.shape[-2:] == (35, 35)
        and rhs.shape[-2:] == (35, 1)
        and matrix.shape[0] == rhs.shape[0] == factor.shape[0]
    )


def _launch(factor, rhs, *, solution=None, matrix_gradient=False,
            rhs_gradient=True):
    output = torch.empty(rhs.shape, device=rhs.device, dtype=torch.float32) if rhs_gradient else None
    grad_matrix = torch.empty((rhs.shape[0], 35, 35), device=rhs.device, dtype=torch.float32) if matrix_gradient else None
    if rhs.shape[0] > 0:
        x = solution if solution is not None else rhs
        arguments = (
            factor, rhs, output if output is not None else rhs, x,
            grad_matrix if grad_matrix is not None else rhs,
            factor.stride(0), factor.stride(1), factor.stride(2),
            rhs.stride(0), rhs.stride(1), x.stride(0), x.stride(1),
            rhs_gradient, matrix_gradient, 64,
        )
        _fixed_solve_kernel[(rhs.shape[0],)](
            *arguments, num_warps=1, enable_fp_fusion=False
        )
    return output, grad_matrix


class _FixedCachedSolve(torch.autograd.Function):
    @staticmethod
    def forward(matrix, rhs, factor):
        return _launch(factor, rhs)[0]

    @staticmethod
    def setup_context(ctx, inputs, output):
        matrix, rhs, factor = inputs
        ctx.save_for_backward(factor, output)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        factor, solution = ctx.saved_tensors
        need_matrix, need_rhs = ctx.needs_input_grad[:2]
        if not need_matrix and not need_rhs:
            return None, None, None
        grad_rhs, grad_matrix = _launch(
            factor, grad_output, solution=solution, matrix_gradient=need_matrix,
            rhs_gradient=need_rhs,
        )
        return grad_matrix, grad_rhs, None


def fixed_spd_solve(
    matrix: torch.Tensor, rhs: torch.Tensor, *, L: torch.Tensor
) -> torch.Tensor:
    if supported(matrix, rhs, L):
        return _FixedCachedSolve.apply(matrix, rhs, L)
    return spd_solve(matrix, rhs, L=L)
