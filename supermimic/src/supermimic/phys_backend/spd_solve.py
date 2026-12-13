from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable


class _CachedSPDSolve(torch.autograd.Function):
    @staticmethod
    def forward(matrix: torch.Tensor, rhs: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
        return torch.cholesky_solve(rhs, factor, upper=False)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        matrix, rhs, factor = inputs
        ctx.save_for_backward(factor, output)
        ctx.matrix_shape = matrix.shape
        ctx.rhs_shape = rhs.shape

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        factor, solution = ctx.saved_tensors
        adjoint = torch.cholesky_solve(grad_output, factor, upper=False)
        grad_matrix = None
        if ctx.needs_input_grad[0]:
            if solution.shape[-1] == 1:
                raw = -(adjoint * solution.transpose(-1, -2))
            else:
                raw = -(adjoint @ solution.transpose(-1, -2))
            grad_matrix = ((raw + raw.transpose(-1, -2)) * 0.5).sum_to_size(ctx.matrix_shape)
        grad_rhs = adjoint.sum_to_size(ctx.rhs_shape) if ctx.needs_input_grad[1] else None
        return grad_matrix, grad_rhs, None


def spd_solve(matrix: torch.Tensor, rhs: torch.Tensor, L: torch.Tensor | None = None) -> torch.Tensor:
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError('SPD matrix must have shape (..., n, n)')
    if rhs.ndim < 2 or rhs.shape[-2] != matrix.shape[-1]:
        raise ValueError('SPD rhs must have shape (..., n, k); unsqueeze vector right-hand sides')
    if matrix.dtype not in (torch.float32, torch.float64):
        raise TypeError('PHYS SPD solve supports FP32 and FP64, with no reduced-precision path')
    if rhs.dtype != matrix.dtype or rhs.device != matrix.device:
        raise ValueError('SPD matrix and rhs must share dtype and device')
    if L is None:
        L = torch.linalg.cholesky_ex(matrix)[0]
    if L.shape[-2:] != matrix.shape[-2:] or L.dtype != matrix.dtype or L.device != matrix.device:
        raise ValueError('Cached factor must match the matrix dimensions, dtype and device')
    return _CachedSPDSolve.apply(matrix, rhs, L)
