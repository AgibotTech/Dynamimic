from __future__ import annotations

import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F


class _BF16ReverseLinear(torch.autograd.Function):
    @staticmethod
    def forward(input: torch.Tensor, weight: torch.Tensor,
                bias: torch.Tensor | None) -> torch.Tensor:
        return F.linear(input, weight, bias)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        input, weight, bias = inputs
        ctx.save_for_backward(input, weight)
        ctx.has_bias = bias is not None

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        input, weight = ctx.saved_tensors
        rows = math.prod(input.shape[:-1])
        grad_2d = grad_output.reshape(rows, weight.shape[0])
        grad_input = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            grad_bf16 = grad_2d.to(torch.bfloat16)
            if ctx.needs_input_grad[0]:
                if rows == 0 or weight.shape[0] == 0 or weight.shape[1] == 0:
                    grad_input = torch.zeros_like(input)
                else:
                    grad_input = torch.mm(
                        grad_bf16, weight.to(torch.bfloat16),
                        out_dtype=torch.float32,
                    ).reshape(input.shape)
            if ctx.needs_input_grad[1]:
                if rows == 0 or weight.shape[0] == 0 or weight.shape[1] == 0:
                    grad_weight = torch.zeros_like(weight)
                else:
                    grad_weight = torch.mm(
                        grad_bf16.transpose(0, 1),
                        input.reshape(rows, weight.shape[1]).to(torch.bfloat16),
                        out_dtype=torch.float32,
                    )
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = grad_2d.sum(dim=0)
        return grad_input, grad_weight, grad_bias


class BF16ReverseLinear(nn.Linear):

    _bf16_reverse_linear = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if (
            input.is_cuda and input.dtype == torch.float32
            and self.weight.dtype == torch.float32
            and (self.bias is None or self.bias.dtype == torch.float32)
            and torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda")
            and (input.requires_grad or self.weight.requires_grad
                 or (self.bias is not None and self.bias.requires_grad))
        ):
            return _BF16ReverseLinear.apply(input, self.weight, self.bias)
        return F.linear(input, self.weight, self.bias)
