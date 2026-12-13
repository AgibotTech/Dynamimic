from __future__ import annotations

import torch


def _unrolled_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
  out = left[..., :, :1] * right[..., :1, :]
  for column in range(1, left.shape[-1]):
    out = out + left[..., :, column : column + 1] * right[..., column : column + 1, :]
  return out


class _SmallMatmul(torch.autograd.Function):
  @staticmethod
  def forward(ctx, left, right):
    ctx.save_for_backward(left, right)
    return _unrolled_product(left, right)

  @staticmethod
  def backward(ctx, grad):
    left, right = ctx.saved_tensors
    grad_left = grad_right = None
    if ctx.needs_input_grad[0]:
      grad_left = physical_matmul(grad, right.transpose(-1, -2)).sum_to_size(left.shape)
    if ctx.needs_input_grad[1]:
      grad_right = physical_matmul(left.transpose(-1, -2), grad).sum_to_size(right.shape)
    return grad_left, grad_right


def physical_matmul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
  if (
    left.ndim >= 2
    and right.ndim >= 2
    and left.dtype == right.dtype == torch.float32
    and 0 < left.shape[-1] <= 6
    and left.shape[-1] == right.shape[-2]
  ):
    return _SmallMatmul.apply(left, right)
  return torch.matmul(left, right)
