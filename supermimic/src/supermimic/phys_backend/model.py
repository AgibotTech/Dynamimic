from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from .constants import *
from .dynamics import A3Dynamics
from supermimic.terrain_encoder import HEIGHTMAP_DIM, HEIGHTMAP_LATENT, HeightmapEncoder
from .fixed_spd import fixed_spd_solve
from .matrix_ops import physical_matmul
from .neural_linear import BF16ReverseLinear
from .rotations import quat_to_mat, mat_to_quat, mat_to_6d, yaw_mat, so3_exp


def denormalize_xi(xi_n):
  return torch.cat((xi_n[..., :1]*0.45+0.75, xi_n[..., 1:30]*0.01, xi_n[..., 30:33]*0.05),-1)


def invariant_features(S):
  p,R,v,w,q,qd = S
  H = yaw_mat(R)
  Rt = R.transpose(-1,-2)
  return torch.cat((
    p[..., 2:3], mat_to_6d(physical_matmul(H.transpose(-1, -2), R)),
    physical_matmul(Rt, v.unsqueeze(-1)).squeeze(-1),
    physical_matmul(Rt, w.unsqueeze(-1)).squeeze(-1), q, qd,
  ), -1)


def run_mlp(net,x):
  return net(x)


class RunningNorm(nn.Module):

  def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
    super().__init__()
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.zeros(()))
    self.max_count, self.eps = max_count, eps

  @torch.no_grad()
  def update(self, x: torch.Tensor, mask: torch.Tensor | None = None):
    x = x.reshape(-1, x.shape[-1]).float()
    valid = torch.isfinite(x).all(-1)
    if mask is not None:
      valid = valid & mask.reshape(-1).bool()
    safe = torch.where(valid[:, None], x, torch.zeros_like(x))
    frozen = self.count >= self.max_count
    n = valid.float().sum()
    m = safe.sum(0) / n.clamp(min=1)
    centered = torch.where(valid[:, None], safe - m, torch.zeros_like(safe))
    v = centered.square().sum(0) / n.clamp(min=1)
    tot = self.count + n
    delta = m - self.mean
    denom = tot.clamp(min=1)
    mean = self.mean + delta * n / denom
    var = (self.var * self.count + v * n + delta**2 * self.count * n / denom) / denom
    finite = torch.isfinite(mean).all() & torch.isfinite(var).all() & (var >= 0).all()
    commit = (~frozen) & (n > 0) & finite
    self.mean.copy_(torch.where(commit, mean, self.mean))
    self.var.copy_(torch.where(commit, var, self.var))
    self.count.copy_(torch.where(commit, tot, self.count))
    return (~frozen) & (n > 0) & (~finite)

  def forward(self, x):
    return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

  def std(self):
    return torch.sqrt(self.var + self.eps**2)


class PhysDynamics(nn.Module):
  def __init__(self, representation, num_actions, sim_context, action_scale, action_offset, env,
               hidden_dims=(1024,1024,1024), *, res_scale=5.0, model_substeps=2,
               refresh_every=4, factor_once=True, contact_bodies=CONTACT_BODIES,
               dtype=torch.float32, cached_spd_backward: bool = True):
    super().__init__()
    physical_env = env.unwrapped if hasattr(env,'unwrapped') else env
    robot = physical_env.scene['robot']
    device = action_scale.device
    if num_actions != NUM_J or representation.rep_state_dim != 68 or representation.full_state_dim != 71:
      raise ValueError('PHYS adapter requires A3 GenCoord full71/rep68/action29')
    if abs(representation.dt-CONTROL_DT)>1e-10:
      raise ValueError('PHYS dynamics requires a 20ms control period')
    if SUBSTEPS % refresh_every or SUBSTEPS % model_substeps:
      raise ValueError('Integration and refresh periods must divide four physical substeps')
    self.num_rep_state = representation.rep_state_dim
    self.num_actions = num_actions
    self.dt = representation.dt
    self.model_substeps = model_substeps
    self.refresh_every = refresh_every
    self.factor_once = factor_once
    self.cached_spd_backward = bool(cached_spd_backward)
    self.res_scale = res_scale
    self.hidden_dims = tuple(hidden_dims)
    self._represent = representation.represent
    self._extract_aux_state = representation.extract_aux_state
    self._reconstruct_full_state = representation.reconstruct_full_state
    self.dyn = A3Dynamics(physical_env.sim.mj_model,robot.joint_names,device=device,dtype=dtype)
    if not set(contact_bodies) <= set(CONTACT_BODIES):
      raise ValueError('Each contact body must have an existing label group')
    self.contact_bodies = tuple(contact_bodies)
    self.label_idx = [CONTACT_BODIES.index(n) for n in contact_bodies]
    self.cb = [self.dyn.body_names.index(n) for n in contact_bodies]
    self.nc = len(self.cb)
    self.register_buffer('cb_idx',torch.tensor(self.cb,dtype=torch.long,device=device))
    self.register_buffer('label_idx_t',torch.tensor(self.label_idx,dtype=torch.long,device=device))
    self.register_buffer('cb_chain',self.dyn.chain_matrix(self.cb))
    self.register_buffer('default_q',action_offset.reshape(-1).clone().to(dtype=dtype))
    self.register_buffer('alpha',action_scale.reshape(-1).clone().to(dtype=dtype))
    if self.default_q.numel()!=NUM_J or self.alpha.numel()!=NUM_J:
      raise ValueError('Action scale and offset must contain exactly 29 entries')
    self.register_buffer('context_mean',sim_context.mean.clone().to(device=device,dtype=dtype))
    self.register_buffer('context_scale',sim_context.scale.clone().to(device=device,dtype=dtype))
    self._mu_columns = sim_context.find('foot_friction')
    self._com_columns = sim_context.find('base_com')
    self._bias_columns = sim_context.find('encoder_bias')
    if any(x is None for x in (self._mu_columns,self._com_columns,self._bias_columns)):
      raise ValueError('PHYS requires friction, COM offset and encoder bias contexts')
    self.terrain = getattr(representation, 'terrain', None)
    self.terrain_enc = HeightmapEncoder().to(device=device, dtype=dtype) if self.terrain is not None else None
    self.in_dim = INV_DIM+NUM_J+XI_DIM+self.nc*FOOT_FEAT
    if self.terrain is not None:
      self.in_dim += HEIGHTMAP_DIM
    self.out_dim = SUBSTEPS*self.nc*WRENCH+NV
    layers=[]
    width = self.in_dim if self.terrain is None else self.in_dim - HEIGHTMAP_DIM + HEIGHTMAP_LATENT
    for size in hidden_dims:
      layers.extend((BF16ReverseLinear(width, size), nn.LayerNorm(size), nn.SiLU()))
      width=size
    layers.append(BF16ReverseLinear(width, self.out_dim))
    self.net=nn.Sequential(*layers).to(device=device,dtype=dtype)
    nn.init.zeros_(self.net[-1].weight)
    nn.init.zeros_(self.net[-1].bias)
    self.in_norm=RunningNorm(self.in_dim).to(device=device,dtype=dtype)
    self.register_buffer('mg',self.dyn.mass.sum()*(-self.dyn.gravity[2]))
    self.register_buffer('torque_arm',torch.tensor(
      [TORQUE_ARM_FOOT if name in FEET else TORQUE_ARM_POINT for name in contact_bodies],dtype=dtype,device=device))

  def proc(self, action):
    return self.default_q+self.alpha*action

  @property
  def action_scale(self):
    return self.alpha

  @property
  def action_offset(self):
    return self.default_q

  def configuration_metadata(self):
    metadata = {'backend':'phys','hidden_dims':list(self.hidden_dims),
      'activation':'SiLU','layer_norm':True,'zero_initialized_output_head':True,
      'input_dim':self.in_dim,'output_dim':self.out_dim,'res_scale':self.res_scale,
      'integrator':{'control_dt':self.dt,'substeps':SUBSTEPS,
        'model_substeps':self.model_substeps,'refresh_every':self.refresh_every,
        'factor_once':self.factor_once,'centered_origin':True},
      'contact_bodies':list(self.contact_bodies),'contact_label_dim':CONTACT_DIM,
      'execution_optimizations':{
        'cached_spd_backward':self.cached_spd_backward,
        'fixed35_cuda_fp32_solve':self.cached_spd_backward,
        'small_physical_matmul':True,
        'skip_identity_fk_rotations':True,
        'contact_net_reverse_gemm':'cuda_bf16_inputs_fp32_output',
      },
      'context_mapping':'official [friction,COM,encoder_bias] -> PHYS [friction,-encoder_bias,COM]',
      'compiled_robot_binding':self.dyn.binding_metadata}
    if self.terrain is not None:
      metadata['terrain_input'] = 'yaw_local_21x21_contact_height_at_link_xy'
    return metadata

  def normalizers(self):
    return [self.in_norm]

  def _legacy_context(self, sim_ctx):
    raw=sim_ctx*self.context_scale+self.context_mean
    mu=raw[...,self._mu_columns]
    com=raw[...,self._com_columns]
    offset=-raw[...,self._bias_columns]
    return torch.cat(((mu-0.75)/0.45,offset/0.01,com/0.05),-1)

  @staticmethod
  def _full_to_state(full):
    return (full[...,0:3],quat_to_mat(full[...,3:7]),full[...,36:39],
            full[...,39:42],full[...,7:36],full[...,42:71])

  def _from_rep(self,rep_state,aux_state):
    return self._full_to_state(self._reconstruct_full_state(aux_state,rep_state))

  def _to_rep(self,S):
    p,R,v,w,q,qd=S
    full=torch.cat((p,mat_to_quat(R),q,v,w,qd),-1)
    return self._extract_aux_state(full),self._represent(full)

  @torch.no_grad()
  def update_normalization(self,full_states,actions,sim_ctx):
    S=self._full_to_state(full_states)
    xi_n=self._legacy_context(sim_ctx)
    self.in_norm.update(self.inputs(S,actions,xi_n))

  def forward(self,rep_state,action,aux_state,sim_ctx):
    S=self._from_rep(rep_state,aux_state)
    next_state=self.step(S,action,self._legacy_context(sim_ctx))
    return self._to_rep(next_state)

  def forward_with_aux(self,rep_state,action,aux_state,sim_ctx):
    S=self._from_rep(rep_state,aux_state)
    next_state,aux=self.step(S,action,self._legacy_context(sim_ctx),return_aux=True)
    next_aux,next_rep=self._to_rep(next_state)
    return next_aux,next_rep,aux

  def foot_features(self, S, kin=None, kin_origin=None) -> torch.Tensor:
    p, R, v, w, q, qd = S
    if kin is None:
      kin_origin = p
      kin = self.dyn.kinematics(p, R, q, origin=kin_origin)
    frame_p = p if kin_origin is None else p - kin_origin
    P, _, _, _, Sub = kin
    qvel = self.dyn.generalized_velocity(R, v, w, qd)
    tw = physical_matmul(Sub * qvel.unsqueeze(-2), self.cb_chain)
    pb = P[..., self.cb_idx, :]
    vb = tw[..., 3:, :].transpose(-1, -2) + torch.cross(tw[..., :3, :].transpose(-1, -2), pb, dim=-1)
    Ht = yaw_mat(R).transpose(-1, -2).unsqueeze(-3)
    rel = physical_matmul(Ht, (pb - frame_p.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
    vh = physical_matmul(Ht, vb.unsqueeze(-1)).squeeze(-1)
    height = pb[..., 2:3] if kin_origin is None else pb[..., 2:3] + kin_origin[..., None, 2:3]
    if self.terrain is not None:
      world_pb = pb if kin_origin is None else pb + kin_origin.unsqueeze(-2)
      height = height - self.terrain.height(world_pb[..., :2]).unsqueeze(-1)
    return torch.cat((height, rel, vh), -1).flatten(-2)

  def inputs(self, S, a, xi_n, kin=None, kin_origin=None):
    patch = self.terrain.patch(S) if self.terrain is not None else None
    features = [invariant_features(S), a, xi_n, self.foot_features(S, kin, kin_origin)]
    if patch is not None:
      features.append(patch)
    return torch.cat(features, -1)

  def heads(self, S, a, xi_n, mu, kin=None, kin_origin=None):
    features = self.in_norm(self.inputs(S, a, xi_n, kin, kin_origin))
    if self.terrain_enc is not None:
      features = torch.cat((features[..., :-HEIGHTMAP_DIM], self.terrain_enc(features[..., -HEIGHTMAP_DIM:])), dim=-1)
    y = run_mlp(self.net, features)
    B = y.shape[:-1]
    u = y[..., : SUBSTEPS * self.nc * WRENCH].reshape(B + (SUBSTEPS, self.nc, WRENCH))
    fn = self.mg * F.softplus(u[..., 0] - 2.0)
    t = u[..., 1:3]
    tn = t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    ft = mu[..., None, None, None] * fn.unsqueeze(-1) * t * torch.tanh(tn) / tn
    n = fn.unsqueeze(-1) * self.torque_arm * torch.tanh(u[..., 3:6])
    n = torch.cat((n[..., :2], n[..., 2:3] * mu[..., None, None, None]), -1)
    wrench_h = torch.cat((ft, fn.unsqueeze(-1), n), -1)
    res = self.res_scale * y[..., -NV:]
    return wrench_h, res


  def integrate(self, S, target, com_offset, wrench_h, res, return_aux: bool = False, ext_wrench=None, kin0=None,
                *, kin0_centered: bool = False):
    dyn = self.dyn
    nsub = self.model_substeps
    grp = SUBSTEPS // nsub
    dt = CONTROL_DT / nsub
    p, R, v, w, q, qd = S
    frame_origin = p
    H = yaw_mat(R)
    qvel = dyn.generalized_velocity(R, v, w, qd)
    if ext_wrench is not None:
      f_all, n_all, pt_all = ext_wrench[..., 0:3], ext_wrench[..., 3:6], ext_wrench[..., 6:9]
    else:
      Hb = H.unsqueeze(-3).unsqueeze(-3)
      f_all = physical_matmul(Hb, wrench_h[..., :3].unsqueeze(-1)).squeeze(-1)
      n_all = physical_matmul(Hb, wrench_h[..., 3:].unsqueeze(-1)).squeeze(-1)
    wl, ol = [], []
    for k in range(nsub):
      refresh = (k * grp) % self.refresh_every == 0
      if refresh:
        kin = kin0 if (k == 0 and kin0 is not None and kin0_centered) else dyn.kinematics(
          p, R, q, com_offset, origin=frame_origin)
        M, bias, Sub, P, _ = dyn.terms_from_kin(kin, qvel)
      qd = qvel[..., 6:]
      act = dyn.actuator_force(q, qd, target)
      raw = dyn.kp * target + dyn.b0 + dyn.b1 * q + dyn.b2 * qd
      kv = torch.where((raw > dyn.frc_lo) & (raw < dyn.frc_hi), -dyn.b2, torch.zeros_like(raw))
      tau = torch.cat((torch.zeros_like(qvel[..., :6]), act + dyn.passive_force(qd)), -1) - bias + res
      sl = slice(k * grp, (k + 1) * grp)
      origin = P[..., self.cb_idx, :]
      f = f_all[..., sl, :, :]
      pt = pt_all[..., sl, :, :] - frame_origin[..., None, None, :] if ext_wrench is not None else origin.unsqueeze(-3)
      nO = (n_all[..., sl, :, :] + torch.cross(pt.expand_as(f), f, dim=-1)).mean(-3)
      tau = tau + dyn.wrenches_from_subspace(Sub, self.cb_idx, torch.zeros_like(origin), f.mean(-3), nO)
      for g in range(k * grp, (k + 1) * grp):
        wl.append(torch.cat((f_all[..., g, :, :], n_all[..., g, :, :]), -1))
        ol.append(origin + frame_origin.unsqueeze(-2))
      if self.factor_once:
        if refresh:
          D = torch.cat((torch.zeros_like(qvel[..., :6]), kv + dyn.damping), -1)
          A = M + dt * torch.diag_embed(D)
          L = torch.linalg.cholesky_ex(A.detach() if self.cached_spd_backward else A)[0]
        if self.cached_spd_backward:
          dq = fixed_spd_solve(A, tau.unsqueeze(-1), L=L).squeeze(-1)
        else:
          dq = torch.cholesky_solve(tau.unsqueeze(-1), L).squeeze(-1)
      else:
        D = torch.cat((torch.zeros_like(qvel[..., :6]), kv + dyn.damping), -1)
        dq = torch.linalg.solve_ex(M + dt * torch.diag_embed(D), tau.unsqueeze(-1))[0].squeeze(-1)
      qvel = qvel + dt * dq
      p = p + dt * qvel[..., :3]
      R = physical_matmul(R, so3_exp(dt * qvel[..., 3:6]))
      q = q + dt * qvel[..., 6:]
    w_world = physical_matmul(R, qvel[..., 3:6].unsqueeze(-1)).squeeze(-1)
    S1 = (p, R, qvel[..., :3], w_world, q, qvel[..., 6:])
    if return_aux:
      return S1, {"wrench_w": torch.stack(wl, -3), "foot_origin": torch.stack(ol, -3)}
    return S1

  def step(self, S, a, xi_n, return_aux: bool = False):
    xi = denormalize_xi(xi_n)
    target = self.default_q + xi[..., 1:30] + self.alpha * a
    kin0 = self.dyn.kinematics(S[0], S[1], S[4], xi[..., 30:33], origin=S[0])
    wrench_h, res = self.heads(S, a, xi_n, xi[..., 0], kin0, kin_origin=S[0])
    S1, aux = self.integrate(S, target, xi[..., 30:33], wrench_h, res, return_aux=True,
                             kin0=kin0, kin0_centered=True)
    if return_aux:
      aux["res"] = res
      return S1, aux
    return S1

  def contact_loss(self, aux, contact_label, mask=None, huber_delta: float | None = None) -> torch.Tensor:
    lab = contact_label.reshape(contact_label.shape[:-1] + (SUBSTEPS, len(CONTACT_GROUPS), CONTACT_GROUP_DIM))
    lab = lab.index_select(-2, self.label_idx_t)
    origin = lab[..., 10:13]
    f, n, c = lab[..., 1:4], lab[..., 4:7], lab[..., 7:10]
    found = lab[..., :1]
    n_o = n + torch.cross((c - origin) * found, f, dim=-1)
    pred = aux["wrench_w"]
    ef = (pred[..., :3] - f) / self.mg
    en = (pred[..., 3:] - n_o) / (self.mg * 0.1)
    e = torch.cat((ef, en), -1)
    if huber_delta is None:
      per = e.square().sum(-1)
    else:
      d = huber_delta
      a = e.abs()
      per = (2 * torch.where(a < d, 0.5 * a.square(), d * (a - 0.5 * d))).sum(-1)
    per = per.flatten(-2).mean(-1)
    if mask is None:
      return per.mean()
    return (per * mask).sum() / mask.sum().clamp(min=1)
