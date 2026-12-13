from __future__ import annotations

from collections.abc import Iterable

import torch
from tensordict import TensorDict

from supermimic.learners.wm_learner import WorldModelLearner


class PhysWorldModelLearner(WorldModelLearner):

  def __init__(
    self, dynamics, representation, cfg, device="cpu", *,
    contact_weight=1.0, res_weight=1e-3,
  ):
    super().__init__(dynamics, representation, cfg, device)
    self.contact_weight = float(contact_weight)
    self.res_weight = float(res_weight)

  def update_normalization(self, states, actions, sim_ctx):
    self.dynamics.update_normalization(states, actions, sim_ctx)

  def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    self.dynamics.train()
    for parameter in self._all_params:
      parameter.requires_grad_(True)
    batches = torch.stack(
      [td.select("state", "action", "sim_ctx", "contact") for td in data]
    )
    return self._captured_update(batches)

  def _rollout(self, init_rep_state, actions, init_aux, sim_ctx):
    rep, aux = init_rep_state, init_aux
    reps, poses, wrenches, residuals, origins = [], [], [], [], []
    for step in range(actions.shape[1] - 1):
      aux, rep, info = self.dynamics.forward_with_aux(
        rep, actions[:, step], aux, sim_ctx
      )
      reps.append(rep)
      poses.append(aux)
      wrenches.append(info["wrench_w"])
      residuals.append(info["res"])
      origins.append(info["foot_origin"])
    return tuple(
      torch.stack(values, dim=1)
      for values in (reps, poses, wrenches, residuals, origins)
    )

  def _update_from(self, batches: TensorDict) -> dict[str, torch.Tensor]:
    stats = []
    for td in batches.unbind(0):
      states, actions = td["state"], td["action"]
      truth = self._compiled_represent(states)
      aux_truth = self.representation.extract_aux_state(states)
      pred, poses, wrench, residual, origins = self._compiled_rollout(
        truth[:, 0], actions, aux_truth[:, 0], td["sim_ctx"][:, 0]
      )
      state_loss, group_mse = self._compiled_compute_losses(
        pred, poses, truth[:, 1:], aux_truth[:, 1:]
      )
      contacts = []
      for step in range(actions.shape[1] - 1):
        info = {
          "wrench_w": wrench[:, step],
          "res": residual[:, step],
          "foot_origin": origins[:, step],
        }
        contacts.append(self.dynamics.contact_loss(info, td["contact"][:, step]))
      contact_loss = torch.stack(contacts).mean()
      residual_loss = (residual / self.dynamics.res_scale).square().mean()
      loss = state_loss + self.contact_weight * contact_loss + self.res_weight * residual_loss
      self.atomic.step(loss, max_norm=1.0)
      extra_losses = torch.stack((contact_loss, residual_loss, loss))
      stats.append(torch.cat((state_loss.unsqueeze(0), group_mse, extra_losses)).detach())

    names = ("state", *self.loss_group_weights, "contact", "residual", "total")
    return {
      f"Loss/{name}": value
      for name, value in zip(names, torch.stack(stats).mean(0), strict=True)
    }
