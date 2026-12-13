from __future__ import annotations

import mujoco
import hashlib
import json
import numpy as np
import torch
from torch import nn
from .matrix_ops import physical_matmul
from .rotations import axis_angle_to_mat, quat_to_mat, skew
from .tree_ops import subtree_sum

NUM_J = 29
NV = 6 + NUM_J


def _cross_motion(v, u):
  w, v0 = v[..., :3], v[..., 3:]
  a, b = u[..., :3], u[..., 3:]
  return torch.cat((torch.cross(w, a, dim=-1), torch.cross(v0, a, dim=-1) + torch.cross(w, b, dim=-1)), -1)


def _cross_force(v, f):
  w, v0 = v[..., :3], v[..., 3:]
  n, fl = f[..., :3], f[..., 3:]
  return torch.cat((torch.cross(w, n, dim=-1) + torch.cross(v0, fl, dim=-1), torch.cross(w, fl, dim=-1)), -1)


class A3Dynamics(nn.Module):
  def __init__(self, model, joint_names, *, device='cpu', dtype=torch.float32, prefix='robot/'):
    super().__init__()
    m = model
    if m.nv != NV or m.nu != NUM_J or m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
      raise ValueError('PHYS requires one A3 free joint and 29 actuated coordinates')
    root_name = prefix + 'pelvis_link'
    try:
      root = m.body(root_name).id
    except KeyError:
      if prefix:
        raise ValueError(f'Missing articulated root {root_name}') from None
      raise
    selected = []
    for body in range(1, m.nbody):
      parent = body
      while parent > 0 and parent != root:
        parent = int(m.body_parentid[parent])
      if parent == root:
        selected.append(body)
    global_to_local = {body: local for local, body in enumerate(selected)}
    if not selected or selected[0] != root:
      raise ValueError('A3 root must precede its descendants')
    self.global_body_ids = tuple(selected)
    self.body_names = [m.body(body).name.removeprefix(prefix) for body in selected]
    self.joint_names = tuple(joint_names)
    actual_joints = [m.joint(m.dof_jntid[i]).name.removeprefix(prefix) for i in range(6, NV)]
    if actual_joints != list(joint_names):
      raise ValueError(f'A3 joint order differs: {actual_joints}')
    if np.abs(m.jnt_pos).max() != 0.0:
      raise ValueError('A3 analytical model requires joint anchors at body origins')
    if not (np.all(m.actuator_gear[:, 0] == 1.0) and np.all(m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)):
      raise ValueError('Unsupported actuator gear or transmission')
    self.num_bodies = len(selected)
    self.parent = [global_to_local.get(int(m.body_parentid[body]), -1) for body in selected]
    if self.parent[0] != -1 or any(p < 0 for p in self.parent[1:]):
      raise ValueError('Robot must be a single rooted articulated tree')
    self.body_dof = [int(m.body_dofadr[b]) if m.body_dofnum[b] == 1 else -1 for b in selected]
    self.torso = self.body_names.index('torso_Link')
    def buffer(name, value, tensor_dtype=dtype):
      self.register_buffer(name, torch.tensor(np.array(value, copy=True), dtype=tensor_dtype, device=device))
    for name, array in [('off_p',m.body_pos), ('ipos',m.body_ipos), ('mass',m.body_mass), ('inertia',m.body_inertia)]:
      buffer(name, array[selected])
    buffer('off_R', np.tile(np.eye(3), (len(selected),1,1)))
    self.off_R.copy_(quat_to_mat(torch.tensor(np.array(m.body_quat[selected]),dtype=dtype,device=device)))
    buffer('iR', np.tile(np.eye(3), (len(selected),1,1)))
    self.iR.copy_(quat_to_mat(torch.tensor(np.array(m.body_iquat[selected]),dtype=dtype,device=device)))
    axes = np.zeros((len(selected),3))
    for i,dof in enumerate(self.body_dof):
      if dof >= 0:
        axes[i] = m.jnt_axis[m.dof_jntid[dof]]
    buffer('axes',axes)
    buffer('gravity',m.opt.gravity)
    buffer('armature',m.dof_armature)
    buffer('damping',m.dof_damping[6:])
    buffer('frictionloss',m.dof_frictionloss[6:])
    try:
      dof_body = np.array([global_to_local[int(b)] for b in m.dof_bodyid])
    except KeyError:
      raise ValueError('Articulated coordinates outside the A3 subtree') from None
    chains = []
    for body in range(len(selected)):
      chain = set()
      parent = body
      while parent >= 0:
        chain.add(parent)
        parent = self.parent[parent]
      chains.append([int(b) in chain for b in dof_body])
    body_chains = np.array(chains).T
    anc = body_chains[:,dof_body].T
    buffer('dof_body',dof_body,torch.long)
    buffer('body_chains',body_chains)
    buffer('anc',anc,torch.bool)
    buffer('anc_T',anc.T,torch.bool)
    depth = []
    for parent in self.parent:
      depth.append(0 if parent < 0 else depth[parent]+1)
    levels = [[i for i in range(len(selected)) if depth[i]==level] for level in range(max(depth)+1)]
    positions = {body:i for level in levels for i,body in enumerate(level)}
    self.num_levels = len(levels)
    for level,bodies in enumerate(levels):
      buffer(f'level_idx_{level}',bodies,torch.long)
      buffer(f'level_q_{level}',[self.body_dof[b]-6 if self.body_dof[b]>=0 else NUM_J for b in bodies],torch.long)
      if level:
        buffer(f'level_par_{level}',[positions[self.parent[b]] for b in bodies],torch.long)
    buffer('inv_perm',np.argsort([b for level in levels for b in level]),torch.long)
    act_j = np.array([m.jnt_dofadr[m.actuator_trnid[a,0]]-6 for a in range(m.nu)])
    if sorted(act_j.tolist()) != list(range(NUM_J)):
      raise ValueError('Actuators must address each A3 hinge exactly once')
    order = np.argsort(act_j)
    buffer('kp',m.actuator_gainprm[order,0])
    for k,name in enumerate(('b0','b1','b2')):
      buffer(name,m.actuator_biasprm[order,k])
    frc = np.where(m.actuator_forcelimited[order,None].astype(bool),m.actuator_forcerange[order],[-np.inf,np.inf])
    jfrc = np.full((NUM_J,2),[-np.inf,np.inf])
    for joint in range(1,m.njnt):
      if m.jnt_actfrclimited[joint]:
        jfrc[m.jnt_dofadr[joint]-6] = m.jnt_actfrcrange[joint]
    buffer('frc_lo',np.maximum(frc[:,0],jfrc[:,0]))
    buffer('frc_hi',np.minimum(frc[:,1],jfrc[:,1]))
    digest = hashlib.sha256()
    digest.update(json.dumps({'body_names':self.body_names,'parent':self.parent,
                              'joint_names':self.joint_names},sort_keys=True).encode())
    for name,value in self.named_buffers():
      array=value.detach().cpu().contiguous().numpy()
      digest.update(name.encode())
      digest.update(str(array.dtype).encode())
      digest.update(str(array.shape).encode())
      digest.update(array.tobytes())
    self.compiled_robot_parameter_sha256=digest.hexdigest()
    asset_digest = hashlib.sha256(digest.digest())
    robot_geoms = np.isin(m.geom_bodyid,selected)
    for name in ('geom_type','geom_bodyid','geom_pos','geom_quat','geom_size',
                 'geom_dataid','geom_contype','geom_conaffinity','geom_friction',
                 'geom_solref','geom_solimp'):
      array=np.ascontiguousarray(getattr(m,name)[robot_geoms])
      asset_digest.update(name.encode())
      asset_digest.update(array.tobytes())
    for name in ('mesh_vert','mesh_face','mesh_pos','mesh_quat','mesh_scale'):
      if hasattr(m,name):
        asset_digest.update(name.encode())
        asset_digest.update(np.ascontiguousarray(getattr(m,name)).tobytes())
    self.compiled_robot_asset_parameter_sha256=asset_digest.hexdigest()
    self.binding_metadata={'root':root_name,'body_count':self.num_bodies,
      'body_names':list(self.body_names),'joint_names':list(self.joint_names),
      'excluded_nonrobot_body_names':[m.body(b).name for b in range(1,m.nbody) if b not in global_to_local],
      'compiled_robot_parameter_sha256':self.compiled_robot_parameter_sha256,
      'compiled_robot_asset_parameter_sha256':self.compiled_robot_asset_parameter_sha256}
    def cache(name, value):
      self.register_buffer(name, value, persistent=False)
    cache('_tree_body_q',torch.tensor([d-6 if d>=0 else NUM_J for d in self.body_dof],dtype=torch.long,device=device))
    cache('_tree_eye3',torch.eye(3,dtype=dtype,device=device))
    cache('_tree_S_trans',torch.cat((torch.zeros_like(self._tree_eye3),self._tree_eye3),-2))
    cache('_tree_armature_diag',torch.diag(self.armature))
    cache('_tree_hinge_axes',self.axes[self.dof_body[6:]])
    cache('_tree_lower_mass',self.mass[...,None,None]*self._tree_eye3)
    cache('_tree_gravity6',torch.cat((torch.zeros_like(self.gravity),-self.gravity)))
    for level in range(self.num_levels):
      idx=getattr(self,f'level_idx_{level}')
      cache(f'_tree_level_p_{level}',self.off_p[idx])
      cache(f'_tree_level_R_{level}',self.off_R[idx])
    self._identity_rotation_levels = tuple(
      torch.equal(rotation, self._tree_eye3.expand_as(rotation))
      for rotation in (getattr(self, f"_tree_level_R_{level}") for level in range(self.num_levels))
    )
    self.tree_reverse_order=tuple((body,self.parent[body]) for level in reversed(levels[1:]) for body in level)
    self.tree_forward_order=tuple((body,self.parent[body]) for level in levels[1:] for body in level)
    self.use_tree_kernels=True

  @property
  def dtype(self):
    return self.mass.dtype

  @property
  def device(self):
    return self.mass.device

  @property
  def lev_idx(self):
    return [getattr(self,f'level_idx_{level}') for level in range(self.num_levels)]

  @property
  def lev_q(self):
    return [getattr(self,f'level_q_{level}') for level in range(self.num_levels)]

  @property
  def lev_par(self):
    return [None]+[getattr(self,f'level_par_{level}') for level in range(1,self.num_levels)]

  @property
  def tree_spec(self):
    return (self.lev_idx,self.lev_par,self.inv_perm,self.tree_reverse_order,self.tree_forward_order)

  def kinematics(self, p, R, q, com_offset: torch.Tensor | None = None, *, origin=None):
    p = p if origin is None else p - origin
    qp = torch.cat((q, torch.zeros_like(q[..., :1])), -1)
    joint_R=axis_angle_to_mat(self.axes,qp[...,self._tree_body_q])
    Pl, Rl = [p.unsqueeze(-2)], [R.unsqueeze(-3)]
    for L in range(1, len(self.lev_idx)):
      idx, par = self.lev_idx[L], self.lev_par[L]
      Rp = Rl[-1][..., par, :, :]
      offset = getattr(self, f"_tree_level_p_{L}").unsqueeze(-1)
      Pl.append(Pl[-1][..., par, :] + physical_matmul(Rp, offset).squeeze(-1))
      fixed = Rp
      if not self._identity_rotation_levels[L]:
        fixed = physical_matmul(Rp, getattr(self, f"_tree_level_R_{L}"))
      Rl.append(physical_matmul(fixed, joint_R[..., idx, :, :]))
    P = torch.cat(Pl, -2)[..., self.inv_perm, :]
    Rs = torch.cat(Rl, -3)[..., self.inv_perm, :, :]
    ipos = self.ipos.expand(P.shape).clone()
    if com_offset is not None:
      ipos[..., self.torso, :] = ipos[..., self.torso, :] + com_offset
    com = P + physical_matmul(Rs, ipos.unsqueeze(-1)).squeeze(-1)
    Ri = physical_matmul(Rs, self.iR)
    Ic = physical_matmul(
      physical_matmul(Ri, torch.diag_embed(self.inertia.expand(P.shape))),
      Ri.transpose(-1, -2),
    )
    rot_axes = R
    S_trans = self._tree_S_trans.expand(p.shape[:-1]+(6,3))
    S_rot = torch.cat((rot_axes, torch.cross(p.unsqueeze(-1).expand_as(rot_axes), rot_axes, dim=-2)), -2)
    hinge_b = self.dof_body[6:]
    a = physical_matmul(Rs[..., hinge_b, :, :], self._tree_hinge_axes.unsqueeze(-1)).squeeze(-1)
    S_hinge = torch.cat((a, torch.cross(P[..., hinge_b, :], a, dim=-1)), -1).transpose(-1, -2)
    S = torch.cat((S_trans, S_rot, S_hinge), -1)
    return P, Rs, com, Ic, S

  def spatial_inertia(self, com, Ic) -> torch.Tensor:
    m = self.mass[..., None, None]
    cx = skew(com)
    top = torch.cat((Ic + m * physical_matmul(cx, cx.transpose(-1, -2)), m * cx), -1)
    bot = torch.cat((m * cx.transpose(-1, -2), self._tree_lower_mass.expand(cx.shape)), -1)
    return torch.cat((top, bot), -2)

  def _subtree_sum(self, X: torch.Tensor, dim: int) -> torch.Tensor:
    if self.use_tree_kernels and X.is_cuda and X.dtype in (torch.float32,torch.float64):
      return subtree_sum(X,self.tree_spec,dim,fused_forward=True)
    lv = [X.index_select(dim, idx) for idx in self.lev_idx]
    for L in range(len(lv) - 1, 0, -1):
      lv[L - 1] = lv[L - 1].index_add(dim, self.lev_par[L], lv[L])
    return torch.cat(lv, dim).index_select(dim, self.inv_perm)

  def _composite(self, I6: torch.Tensor) -> torch.Tensor:
    return self._subtree_sum(I6, I6.dim() - 3)

  def mass_matrix(self, p, R, q, com_offset: torch.Tensor | None = None) -> torch.Tensor:
    return self._mass(self.kinematics(p, R, q, com_offset, origin=p))

  def bias_force(self, p, R, v, w, q, qd, com_offset: torch.Tensor | None = None) -> torch.Tensor:
    return self._bias(self.kinematics(p, R, q, com_offset, origin=p), self.generalized_velocity(R, v, w, qd))

  def terms(self, p, R, q, qvel, com_offset: torch.Tensor | None = None):
    M, bias, S, P, Rs = self.terms_from_kin(self.kinematics(p, R, q, com_offset, origin=p), qvel)
    angular = S[..., :3, :]
    linear = S[..., 3:, :] + torch.cross(p.unsqueeze(-1).expand_as(angular), angular, dim=-2)
    return M, bias, torch.cat((angular, linear), -2), P + p.unsqueeze(-2), Rs

  def terms_from_kin(self, kin, qvel):
    return self._mass(kin), self._bias(kin, qvel), kin[4], kin[0], kin[1]

  def chain_matrix(self, bodies: list[int]) -> torch.Tensor:
    return torch.stack([self.chain_mask(b) for b in bodies], -1)

  def _mass(self, kin) -> torch.Tensor:
    _, _, com, Ic, S = kin
    Icomp = self._composite(self.spatial_inertia(com, Ic))[..., self.dof_body, :, :]
    U = physical_matmul(Icomp, S.transpose(-1, -2).unsqueeze(-1)).squeeze(-1)
    X = physical_matmul(U, S)
    M = torch.where(self.anc, X, torch.where(self.anc_T, X.transpose(-1, -2), torch.zeros_like(X)))
    return M + self._tree_armature_diag

  def _bias(self, kin, qvel) -> torch.Tensor:
    _, _, com, Ic, S = kin
    I6 = self.spatial_inertia(com, Ic)
    Sq = S * qvel.unsqueeze(-2)
    a0 = self._tree_gravity6.expand(qvel.shape[:-1] + (6,))
    V0 = Sq[..., :6].sum(-1)
    A0 = a0 + _cross_motion(V0.unsqueeze(-2), Sq[..., 3:6].transpose(-1, -2)).sum(-2)
    hinge = Sq[..., 6:].transpose(-1, -2)
    vj = torch.cat((hinge, torch.zeros_like(hinge[..., :1, :])), -2)
    Vl, Al = [V0.unsqueeze(-2)], [A0.unsqueeze(-2)]
    for L in range(1, len(self.lev_idx)):
      par, vL = self.lev_par[L], vj[..., self.lev_q[L], :]
      V = Vl[-1][..., par, :] + vL
      Vl.append(V)
      Al.append(Al[-1][..., par, :] + _cross_motion(V, vL))
    V = torch.cat(Vl, -2)[..., self.inv_perm, :]
    A = torch.cat(Al, -2)[..., self.inv_perm, :]
    Ia = physical_matmul(I6, A.unsqueeze(-1)).squeeze(-1)
    Iv = physical_matmul(I6, V.unsqueeze(-1)).squeeze(-1)
    f = Ia + _cross_force(V, Iv)
    F = self._subtree_sum(f, f.dim() - 2)[..., self.dof_body, :]
    return (S.transpose(-1, -2) * F).sum(-1)

  def chain_mask(self, body: int) -> torch.Tensor:
    return self.body_chains[:, body]

  def body_twist(self, S, qvel, body: int) -> torch.Tensor:
    return (S * (qvel * self.chain_mask(body)).unsqueeze(-2)).sum(-1)

  def generalized_velocity(self, R, v, w, qd) -> torch.Tensor:
    w_local = physical_matmul(R.transpose(-1, -2), w.unsqueeze(-1)).squeeze(-1)
    return torch.cat((v, w_local, qd), -1)

  def actuator_force(self, q, qd, target) -> torch.Tensor:
    f = self.kp * target + self.b0 + self.b1 * q + self.b2 * qd
    return torch.clamp(f, self.frc_lo, self.frc_hi)

  def passive_force(self, qd) -> torch.Tensor:
    return -self.damping * qd

  def wrench_to_generalized(self, p, R, q, body: int, point, force, torque) -> torch.Tensor:
    return self.wrench_from_subspace(self.kinematics(p, R, q, origin=p)[4], body, point - p, force, torque)

  def wrenches_from_subspace(self, S, bodies: torch.Tensor, point, force, torque) -> torch.Tensor:
    fO = torch.cat((torque + torch.cross(point, force, dim=-1), force), -1)
    f = torch.zeros(fO.shape[:-2] + (self.num_bodies, 6), dtype=fO.dtype, device=fO.device)
    f = f.index_add(f.dim() - 2, bodies, fO)
    F = self._subtree_sum(f, f.dim() - 2)[..., self.dof_body, :]
    return (S.transpose(-1, -2) * F).sum(-1)

  def wrench_from_subspace(self, S, body: int, point, force, torque) -> torch.Tensor:
    fO = torch.cat((torque + torch.cross(point, force, dim=-1), force), -1)
    return (S * fO.unsqueeze(-1)).sum(-2) * self.chain_mask(body)
