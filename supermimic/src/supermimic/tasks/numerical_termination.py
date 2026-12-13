import torch


def _bad_state(env):
  data = env.sim.data
  bad = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  for name in ("qpos", "qvel", "qacc", "xpos", "cvel"):
    value = getattr(data, name)
    bad |= ~torch.isfinite(value).flatten(start_dim=1).all(-1)
  velocity = data.qvel
  bad |= (velocity[:, :3].abs() > 15.0).any(-1)
  bad |= (velocity[:, 3:6].abs() > 40.0).any(-1)
  bad |= (velocity[:, 6:].abs() > 80.0).any(-1)
  return bad


def track_substep(env):
  bad = _bad_state(env)
  if (env._sim_step_counter - 1) % env.cfg.decimation == 0:
    env._invalid_physics_latch = bad.clone()
  else:
    env._invalid_physics_latch |= bad
  return torch.zeros(env.num_envs, device=env.device)


def invalid_physics(env):
  bad = _bad_state(env)
  latch = getattr(env, "_invalid_physics_latch", None)
  if latch is not None:
    bad |= latch
  recorder = getattr(env, "_phys_contact_recorder", None)
  if recorder is not None:
    bad |= ~torch.isfinite(recorder.buffer).flatten(start_dim=1).all(-1)
  env._invalid_physics_last = bad.clone()
  if not hasattr(env, "_invalid_physics_count"):
    env._invalid_physics_count = torch.zeros((), dtype=torch.long, device=env.device)
  env._invalid_physics_count.add_(bad.sum())
  return bad
