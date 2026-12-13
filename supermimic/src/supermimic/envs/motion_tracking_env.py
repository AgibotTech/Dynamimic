from __future__ import annotations

from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv


class MotionTrackingEnv(WorldModelEnv):

  def get_observations(self) -> TensorDict:
    actor = self.representation.build_actor_obs(
      self._sensor_history(), self._actor_goal_obs
    )
    return TensorDict(
      {"actor": actor, "critic": self._critic_obs()},
      batch_size=[self.num_envs],
      device=self.device,
    )
