from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch


def finite_scalar(tensors: Iterable[torch.Tensor], device: torch.device) -> torch.Tensor:
    checks = [torch.isfinite(t.detach()).all() for t in tensors]
    return torch.stack(checks).all() if checks else torch.ones((), dtype=torch.bool, device=device)


def safe_metric(value: torch.Tensor) -> torch.Tensor:
    value = value.detach()
    return torch.where(torch.isfinite(value), value, torch.zeros_like(value))


def initialize_optimizer_state(optimizers: Sequence[torch.optim.Optimizer]) -> None:
    for optimizer in optimizers:
        if not isinstance(optimizer, (torch.optim.Adam, torch.optim.Muon)):
            raise TypeError(f"Atomic optimizer supports Adam/Muon, got {type(optimizer).__name__}")
        for group in optimizer.param_groups:
            params = group["params"]
            old_grads = [p.grad for p in params]
            try:
                for p in params:
                    p.grad = torch.zeros_like(p, memory_format=torch.preserve_format)
                if isinstance(optimizer, torch.optim.Adam):
                    optimizer._init_group(group, [], [], [], [], [], [])
                else:
                    optimizer._init_group(group, [], [], [])
            finally:
                for p, old_grad in zip(params, old_grads, strict=True):
                    p.grad = old_grad


class AtomicOptimizerGroup:

    def __init__(self, optimizers: Sequence[torch.optim.Optimizer], parameters: Iterable[torch.nn.Parameter]):
        self.optimizers = list(optimizers)
        self.parameters = list(parameters)
        if not self.parameters:
            raise ValueError("Atomic optimizer requires parameters")
        ids = [id(p) for p in self.parameters]
        owned = [p for opt in self.optimizers for group in opt.param_groups for p in group["params"]]
        if len(ids) != len(set(ids)) or len(owned) != len({id(p) for p in owned}):
            raise ValueError("Each parameter must have exactly one optimizer owner")
        if set(ids) != {id(p) for p in owned}:
            raise ValueError("Atomic parameter list must cover the entire optimizer group")
        self.device = self.parameters[0].device
        if any(p.device != self.device for p in self.parameters):
            raise ValueError("All atomic parameters must share one device")
        self.attempts = torch.zeros((), dtype=torch.long, device=self.device)
        self.rejections = torch.zeros_like(self.attempts)
        self.refresh_after_load()

    def refresh_after_load(self) -> None:
        initialize_optimizer_state(self.optimizers)
        state_tensors = []
        for opt in self.optimizers:
            for group in opt.param_groups:
                for p in group["params"]:
                    for value in opt.state[p].values():
                        if isinstance(value, torch.Tensor):
                            if value.device != self.device:
                                raise ValueError("Capturable optimizer-state tensors must share the parameter device")
                            state_tensors.append(value)
                        else:
                            raise TypeError("Non-tensor optimizer state is not supported in a captured transaction")
        self._tracked = [*self.parameters, *state_tensors]
        self._snapshots = [torch.empty_like(t) for t in self._tracked]

    def counters(self, name: str) -> dict[str, torch.Tensor]:
        return {
            f"Numerics/{name}_attempted": self.attempts,
            f"Numerics/{name}_committed": self.attempts - self.rejections,
            f"Numerics/{name}_rejected": self.rejections,
        }

    def graph_tensors(self) -> list[torch.Tensor]:
        return [*self._snapshots, self.attempts, self.rejections]

    def step(
        self,
        loss: torch.Tensor,
        *,
        max_norm: float = 1.0,
        clip_value: float = 0.0,
        allow_commit: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if loss.numel() != 1:
            raise ValueError("Atomic optimizer requires a scalar loss")
        with torch.no_grad():
            for live, saved in zip(self._tracked, self._snapshots, strict=True):
                saved.copy_(live)
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss.backward()

        grads = [p.grad for p in self.parameters if p.grad is not None]
        loss_finite = torch.isfinite(loss.detach()).all()
        grad_finite = finite_scalar(grads, self.device)
        norm = (torch.nn.utils.clip_grad_norm_(self.parameters, max_norm=max_norm, error_if_nonfinite=False)
                if grads else torch.zeros((), device=self.device))
        norm_finite = torch.isfinite(norm.detach())
        if clip_value > 0 and grads:
            torch.nn.utils.clip_grad_value_(self.parameters, clip_value)
        clipped_finite = finite_scalar(grads, self.device)
        permitted = torch.ones((), dtype=torch.bool, device=self.device) if allow_commit is None else allow_commit.detach().to(device=self.device, dtype=torch.bool)
        raw_finite = loss_finite & grad_finite & norm_finite & clipped_finite
        pre_finite = finite_scalar(self._snapshots, self.device)
        safe_to_evaluate = raw_finite & pre_finite & permitted
        with torch.no_grad():
            for grad in grads:
                grad.copy_(torch.where(safe_to_evaluate, grad, torch.zeros_like(grad)))
        for optimizer in self.optimizers:
            optimizer.step()
        candidate_finite = finite_scalar(self._tracked, self.device)
        accepted = safe_to_evaluate & candidate_finite
        with torch.no_grad():
            for live, saved in zip(self._tracked, self._snapshots, strict=True):
                live.copy_(torch.where(accepted, live, saved))
            self.attempts.add_(1)
            self.rejections.add_((~accepted).to(torch.long))
        return dict(
            accepted=accepted.detach(), loss_finite=loss_finite.detach(), grad_finite=grad_finite.detach(),
            grad_norm_finite=norm_finite.detach(), candidate_finite=candidate_finite.detach(),
            pre_finite=pre_finite.detach(), permitted=permitted.detach(), raw_finite=raw_finite.detach(),
            grad_norm=safe_metric(norm), grad_norm_raw=norm.detach(),
        )
