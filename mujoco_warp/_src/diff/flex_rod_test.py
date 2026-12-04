# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for the analytic backward of the discrete step with stock 1D rods.

Gradients are compared with central finite differences of MuJoCo C (float64) on the same model.
"""

import copy
import dataclasses

import mujoco
import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import math
from mujoco_warp._src import support
from mujoco_warp._src.diff import flex_rod
from mujoco_warp._src.types import FLEX_STIFFNESS_3D
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import ROD_HINGE_SIZE
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.types import mat43

# Norm of the gradient error over the norm of the finite-difference reference.
_REL_TOL = 1e-4

_INPUT_EPS = {"qpos": 1e-7, "qvel": 1e-7, "qfrc_applied": 1e-5, "xfrc_applied": 1e-5, "plastic": 1e-6}

_BOX_CHAIN_XML = """
<mujoco>
  <option integrator="discrete" timestep="0.005" iterations="200" tolerance="1e-10"><flag contact="disable"/></option>
  <worldbody>
    <flexcomp name="rod" type="direct" dim="1" radius="0.008" mass="0.1"
              point="0.1000 0.0000 1.0000  0.0765 0.0644 1.0600  0.0170 0.0985 1.1200
                     -0.0505 0.0863 1.1800  -0.0942 0.0335 1.2400  -0.0936 -0.0351 1.3000"
              element="0 1  1 2  2 3  3 4  4 5">
      <elasticity young="1e5" poisson="0.3" damping="0.02" section="box" sectionsize="0.02 0.008"/>
      <contact selfcollide="none"/><pin id="0"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""

_BOX_EQ_XML = """
<mujoco>
  <option integrator="discrete" timestep="0.005" iterations="200" tolerance="1e-10"><flag contact="disable"/></option>
  <worldbody>
    <flexcomp name="rod" type="direct" dim="1" radius="0.008" mass="0.1"
              point="0.1000 0.0000 1.0000  0.0765 0.0644 1.0600  0.0170 0.0985 1.1200
                     -0.0505 0.0863 1.1800  -0.0942 0.0335 1.2400  -0.0936 -0.0351 1.3000"
              element="0 1  1 2  2 3  3 4  4 5">
      <elasticity young="1e5" poisson="0.3" damping="0.02" section="box" sectionsize="0.02 0.008"/>
      <edge equality="true" solref="0.02 1" solimp="0.8 0.95 0.05 0.5 2"/>
      <contact selfcollide="none"/><pin id="0"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""

_CLAMPED_MOUNT_XML = """
<mujoco>
  <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
  <worldbody>
    <body name="mount" pos="0.2 -0.1 0.5" quat="0.7 0.3 0.5 0.4">
      <flexcomp name="rod" type="direct" dim="1" radius="0.008" mass="0.1"
                point="0.1000 0.0000 1.0000  0.0765 0.0644 1.0600  0.0170 0.0985 1.1200
                       -0.0505 0.0863 1.1800  -0.0942 0.0335 1.2400  -0.0936 -0.0351 1.3000"
                element="0 1  1 2  2 3  3 4  4 5">
        <elasticity young="1e5" poisson="0.3" damping="0.02" section="box" sectionsize="0.02 0.008"/>
        <contact selfcollide="none"/><pin id="0 1 4 5"/>
      </flexcomp>
    </body>
  </worldbody>
</mujoco>
"""

_RING_XML = """
<mujoco>
  <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
  <worldbody>
    <flexcomp name="ring" type="circle" count="6 1 1" spacing="0.1 0.1 0.1" pos="0 0 1" radius="0.01" dim="1"
              mass="0.1">
      <elasticity young="1e5" poisson="0.3" damping="0.02"/><contact selfcollide="none"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""

_STAR_EQ_XML = """
<mujoco>
  <option integrator="discrete" timestep="0.005" solver="Newton"><flag contact="disable"/></option>
  <worldbody>
    <flexcomp name="star" type="direct" dim="1" radius="0.01" mass="0.1"
              point="0 0 1  0.1 0 1  0.2 0.04 1.02  0.3 0.09 1.05  0.1 0.1 1.01  0.12 0.2 1.05"
              element="0 1  1 2  2 3  1 4  4 5">
      <elasticity young="1e5" poisson="0.3" damping="0.02"/>
      <edge equality="true" solref="0.02 1" solimp="0.8 0.95 0.05 0.5 2"/>
      <contact selfcollide="none"/><pin id="0"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""


def _central(fn, x0, steps, mask=None):
  """Central differences of fn in the entries of x0 selected by mask."""
  grad = np.zeros_like(x0)
  for i in np.flatnonzero(np.ones(x0.shape, dtype=bool) if mask is None else mask):
    delta = np.zeros_like(x0)
    delta.flat[i] = steps.flat[i]
    grad.flat[i] = (fn(x0 + delta) - fn(x0 - delta)) / (2.0 * steps.flat[i])
  return grad


def _skew(v):
  return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _hinge64(xa, xv, xb):
  e0, e1 = xv - xa, xb - xv
  l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
  denom = l0 * l1 + float(np.dot(e0, e1))
  kb = (2.0 / denom) * np.cross(e0, e1)
  g0, g1 = (l1 / l0) * e0 + e1, (l0 / l1) * e1 + e0
  return kb, (-2.0 * _skew(e1) - np.outer(kb, g0)) / denom, (2.0 * _skew(e0) - np.outer(kb, g1)) / denom


@wp.kernel(enable_backward=False)
def _orthogonals_vjp_kernel(
  # In:
  a: wp.array[wp.vec3],
  u_bar: wp.array[wp.vec3],
  # Out:
  u_out: wp.array[wp.vec3],
  a_bar_out: wp.array[wp.vec3],
):
  i = wp.tid()
  ai = a[i]
  ui, _ = math.orthogonals(ai)
  u_out[i] = ui
  a_bar_out[i] = flex_rod._adj_orthogonals_u(ai, ui, u_bar[i])


@wp.kernel(enable_backward=True)
def _orthogonals_diff_test_kernel(
  # In:
  a: wp.array[wp.vec3],
  wb: wp.array[wp.vec3],
  wc: wp.array[wp.vec3],
  # Out:
  b_out: wp.array[wp.vec3],
  c_out: wp.array[wp.vec3],
  phi_out: wp.array[float],
):
  i = wp.tid()
  b, c = flex_rod._orthogonals_diff(a[i])
  b_out[i] = b
  c_out[i] = c
  phi_out[i] = wp.dot(wb[i], b) + wp.dot(wc[i], c)


@wp.kernel(enable_backward=True)
def _rod_hinge_test_kernel(
  # In:
  xa: wp.array[wp.vec3],
  xv: wp.array[wp.vec3],
  xb: wp.array[wp.vec3],
  w_kb: wp.array[wp.vec3],
  w_a0: wp.array[wp.mat33],
  w_a1: wp.array[wp.mat33],
  # Out:
  ok_out: wp.array[bool],
  kb_out: wp.array[wp.vec3],
  a0_out: wp.array[wp.mat33],
  a1_out: wp.array[wp.mat33],
  phi_out: wp.array[float],
):
  i = wp.tid()
  ok, kb, A0, A1 = flex_rod._rod_hinge_diff(xa[i], xv[i], xb[i])
  ok_out[i] = ok
  kb_out[i] = kb
  a0_out[i] = A0
  a1_out[i] = A1
  acc = wp.dot(w_kb[i], kb)
  wa0 = w_a0[i]
  wa1 = w_a1[i]
  for r in range(3):
    for c in range(3):
      acc += wa0[r, c] * A0[r, c] + wa1[r, c] * A1[r, c]
  phi_out[i] = acc


@wp.kernel(enable_backward=True)
def _rod_hinge_weights_test_kernel(
  # In:
  kb: wp.array[wp.vec3],
  k: wp.array[float],
  kb0: wp.array[float],
  w_g: wp.array[wp.vec3],
  w_wk: wp.array[wp.mat33],
  w_wd: wp.array[wp.mat33],
  # Out:
  g_out: wp.array[wp.vec3],
  wk_out: wp.array[wp.mat33],
  wd_out: wp.array[wp.mat33],
  phi_out: wp.array[float],
):
  i = wp.tid()
  g, Wk, Wd = flex_rod._rod_hinge_weights_diff(kb[i], k[i], kb0[i])
  g_out[i] = g
  wk_out[i] = Wk
  wd_out[i] = Wd
  acc = wp.dot(w_g[i], g)
  wwk = w_wk[i]
  wwd = w_wd[i]
  for r in range(3):
    for c in range(3):
      acc += wwk[r, c] * Wk[r, c] + wwd[r, c] * Wd[r, c]
  phi_out[i] = acc


@wp.kernel(enable_backward=True)
def _rod_pair_test_kernel(
  # In:
  x0: wp.array[wp.vec3],
  x1: wp.array[wp.vec3],
  x2: wp.array[wp.vec3],
  x3: wp.array[wp.vec3],
  w_om: wp.array[wp.vec4],
  w_j0: wp.array[mat43],
  w_j1: wp.array[mat43],
  w_j2: wp.array[mat43],
  w_j3: wp.array[mat43],
  # Out:
  ok_out: wp.array[bool],
  om_out: wp.array[wp.vec4],
  j0_out: wp.array[mat43],
  j1_out: wp.array[mat43],
  j2_out: wp.array[mat43],
  j3_out: wp.array[mat43],
  phi_out: wp.array[float],
):
  i = wp.tid()
  ok, om, J0, J1, J2, J3 = flex_rod._rod_pair_diff(x0[i], x1[i], x2[i], x3[i])
  ok_out[i] = ok
  om_out[i] = om
  j0_out[i] = J0
  j1_out[i] = J1
  j2_out[i] = J2
  j3_out[i] = J3
  acc = wp.dot(w_om[i], om)
  wj0 = w_j0[i]
  wj1 = w_j1[i]
  wj2 = w_j2[i]
  wj3 = w_j3[i]
  for r in range(4):
    for c in range(3):
      acc += wj0[r, c] * J0[r, c] + wj1[r, c] * J1[r, c] + wj2[r, c] * J2[r, c] + wj3[r, c] * J3[r, c]
  phi_out[i] = acc


@wp.kernel(enable_backward=True)
def _rod_pair_weights_test_kernel(
  # In:
  om: wp.array[wp.vec4],
  w0: wp.array[float],
  w1: wp.array[float],
  r0a: wp.array[float],
  r0b: wp.array[float],
  tc: wp.array[float],
  ts: wp.array[float],
  w_g: wp.array[wp.vec4],
  w_wk: wp.array[wp.mat44],
  w_wd: wp.array[wp.mat44],
  # Out:
  g_out: wp.array[wp.vec4],
  wk_out: wp.array[wp.mat44],
  wd_out: wp.array[wp.mat44],
  phi_out: wp.array[float],
):
  i = wp.tid()
  g, Wk, Wd = flex_rod._rod_pair_weights_diff(om[i], w0[i], w1[i], r0a[i], r0b[i], tc[i], ts[i])
  g_out[i] = g
  wk_out[i] = Wk
  wd_out[i] = Wd
  acc = wp.dot(w_g[i], g)
  wwk = w_wk[i]
  wwd = w_wd[i]
  for r in range(4):
    for c in range(4):
      acc += wwk[r, c] * Wk[r, c] + wwd[r, c] * Wd[r, c]
  phi_out[i] = acc


@wp.kernel(enable_backward=True)
def _rod_pt_test_kernel(
  # In:
  t_from: wp.array[wp.vec3],
  t_to: wp.array[wp.vec3],
  u_in: wp.array[wp.vec3],
  w_u: wp.array[wp.vec3],
  w_v: wp.array[wp.vec3],
  # Out:
  ok_out: wp.array[bool],
  u_out: wp.array[wp.vec3],
  v_out: wp.array[wp.vec3],
  phi_out: wp.array[float],
):
  i = wp.tid()
  ok, u, v = flex_rod._rod_pt_diff(t_from[i], t_to[i], u_in[i])
  ok_out[i] = ok
  u_out[i] = u
  v_out[i] = v
  phi_out[i] = wp.dot(w_u[i], u) + wp.dot(w_v[i], v)


@wp.kernel(enable_backward=False)
def _rod_pt_adj_kernel(
  # In:
  t_from: wp.array[wp.vec3],
  t_to: wp.array[wp.vec3],
  u_in: wp.array[wp.vec3],
  u_bar: wp.array[wp.vec3],
  # Out:
  ok_out: wp.array[bool],
  u_out: wp.array[wp.vec3],
  tf_bar_out: wp.array[wp.vec3],
  tt_bar_out: wp.array[wp.vec3],
  ui_bar_out: wp.array[wp.vec3],
):
  i = wp.tid()
  ok, u, _ = support.rod_parallel_transport(t_from[i], t_to[i], u_in[i])
  ok_out[i] = ok
  u_out[i] = u
  tf_b, tt_b, ui_b = flex_rod._adj_rod_pt(t_from[i], t_to[i], u_in[i], u, u_bar[i])
  tf_bar_out[i] = tf_b
  tt_bar_out[i] = tt_b
  ui_bar_out[i] = ui_b


@wp.kernel(enable_backward=True)
def _rod_ktheta_test_kernel(
  # In:
  k1: wp.array[float],
  dk: wp.array[float],
  w1_s: wp.array[float],
  w2_s: wp.array[float],
  w1_0: wp.array[float],
  w2_0: wp.array[float],
  # Out:
  kth_out: wp.array[float],
):
  i = wp.tid()
  dw2 = w2_s[i] - w2_0[i]
  kth_out[i] = flex_rod._rod_ktheta_diff(k1[i], dk[i], w1_s[i], w2_s[i], w1_0[i], w2_0[i], dw2)


def _differentiable_bending(mjm, m, chain_ok=None):
  """Returns (param_mask, zero_mask) for continuous vs fixed/switch flex_bending slots."""
  bend = mjm.flex_bending
  param_mask = np.zeros(bend.size, dtype=bool)
  zero_mask = np.ones(bend.size, dtype=bool)
  is_chain = m.flex_rod_is_chain.numpy()
  badr = m.flex_bendingadr.numpy()
  ok_arr = None if chain_ok is None else np.asarray(chain_ok, dtype=bool)
  for f in range(mjm.nflex):
    ba = int(badr[f])
    if ba < 0:
      continue
    nh = int(bend[ba])
    any_ok = True if ok_arr is None else bool(np.any(ok_arr[..., f]))
    any_fb = False if ok_arr is None else bool(np.any(~ok_arr[..., f]))
    for h in range(nh):
      a = ba + 1 + ROD_HINGE_SIZE * h
      if is_chain[f]:
        zero_mask[a + 4] = False
        zero_mask[a + 8] = False
        param_mask[a + 4] = True
        if any_ok:
          zero_mask[a + 5] = False
          if bend[a + 5] != 0.0 or bend[a + 6] > 0.0:
            param_mask[a + 5] = True
        if any_fb and bend[a + 6] > 0.0:
          zero_mask[a + 6] = False
          param_mask[a + 6] = True
        if bend[a + 8] > 0.0:
          param_mask[a + 8] = True
      elif int(bend[a + 3]) < 0:
        zero_mask[a + 4] = False
        param_mask[a + 4] = True
        if bend[a + 6] > 0.0:
          zero_mask[a + 6] = False
          param_mask[a + 6] = True
      else:
        for slot in (4, 5, 8, 9):
          zero_mask[a + slot] = False
          param_mask[a + slot] = True
        for slot in (6, 7):
          if bend[a + slot] > 0.0:
            zero_mask[a + slot] = False
            param_mask[a + slot] = True
  return param_mask, zero_mask


def _init_rod_plastic(mjm, qpos, qvel, perturb_qpos=0.01):
  """Steps once in float64 C to obtain valid non-zero initial plastic reference frames."""
  rng = np.random.default_rng(7)
  mjc = copy.deepcopy(mjm)
  mjc.opt.tolerance = 1e-13
  mjc.opt.iterations = 500
  if mjm.neq:
    mjc.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
  mjd = mujoco.MjData(mjc)
  plastic0 = np.zeros((qpos.shape[0], mjm.nplastic), dtype=np.float64)
  q_next = qpos.copy()
  for w in range(qpos.shape[0]):
    mujoco.mj_resetData(mjc, mjd)
    mjd.qpos[:] = qpos[w]
    mjd.qvel[:] = qvel[w]
    mujoco.mj_step(mjc, mjd)
    plastic0[w] = mjd.plastic.copy()
    if perturb_qpos > 0.0:
      q_next[w] += perturb_qpos * rng.standard_normal(mjm.nq)
  return q_next, plastic0


class _RodRollout:
  """A taped mujoco_warp 1D rod rollout with a linear loss, and the same loss in MuJoCo C."""

  def __init__(self, mjm, mjd, m, d, nstep, params=(), perturb=True, plastic=None, loss_plastic=False):
    rng = np.random.default_rng(0)
    self.m, self.nstep, self.nworld, self.params = m, nstep, d.nworld, params
    self.mjc = copy.deepcopy(mjm)
    self.mjc.opt.tolerance = 1e-13
    self.mjc.opt.iterations = 500
    if mjm.neq:
      self.mjc.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    # Sync any in-place model parameter edits made on m prior to constructing the rollout.
    for name in ("flex_bending", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp"):
      arr_m = vars(m)[name]
      if arr_m.size:
        val = arr_m.numpy()
        c_arr = getattr(self.mjc, name)
        if val.shape == c_arr.shape:
          c_arr[:] = val
        elif val.shape[0] == 1 and val[0].shape == c_arr.shape:
          c_arr[:] = val[0]
    self.mjd = mujoco.MjData(self.mjc)

    self.inputs = {}
    for name in ("qpos", "qvel", "qfrc_applied", "xfrc_applied"):
      value = vars(d)[name].numpy()
      if perturb and d.nworld == 2:
        value[1] *= rng.uniform(0.5, 1.5, value[1].shape)
        vars(d)[name].assign(value)
      self.inputs[name] = value.astype(np.float64)
    if mjm.nplastic > 0:
      if plastic is not None:
        d.plastic.assign(np.asarray(plastic, dtype=np.float32))
      self.inputs["plastic"] = d.plastic.numpy().astype(np.float64)
    self.eq_active = d.eq_active.numpy().copy() if mjm.neq else None
    self.d = [d] + [mjw.put_data(mjm, mjd, nworld=d.nworld, nvmax=mjm.nv) for _ in range(nstep)]
    for data in self.d[1:]:
      data.qpos.fill_(wp.inf)
      data.qvel.fill_(wp.inf)
      data.qacc.fill_(wp.inf)
      if mjm.nplastic > 0:
        data.plastic.fill_(wp.inf)
      if self.eq_active is not None:
        data.eq_active.assign(self.eq_active)
    for name in params:
      vars(m)[name].requires_grad = True
    self.wqpos = rng.standard_normal((d.nworld, mjm.nq))
    self.wqvel = rng.standard_normal((d.nworld, mjm.nv))
    self.seed_qpos = wp.array(self.wqpos, dtype=float)
    self.seed_qvel = wp.array(self.wqvel, dtype=float)
    self.wplastic = rng.standard_normal((d.nworld, mjm.nplastic)) if (loss_plastic and mjm.nplastic > 0) else None
    self.seed_plastic = None if self.wplastic is None else wp.array(self.wplastic, dtype=float)

  def backward(self):
    """Tapes the rollout and backpropagates the linear output loss."""
    with wp.Tape() as tape:
      for d, d_out in zip(self.d, self.d[1:]):
        mjw.step(self.m, d, d_out)
    tape.zero()
    wp.copy(self.d[-1].qpos.grad, self.seed_qpos)
    wp.copy(self.d[-1].qvel.grad, self.seed_qvel)
    if self.seed_plastic is not None:
      wp.copy(self.d[-1].plastic.grad, self.seed_plastic)
    tape.backward()

  def loss(self, world, **inputs):
    """Loss of one world in MuJoCo C, optionally with some Data inputs replaced."""
    mujoco.mj_resetData(self.mjc, self.mjd)
    if self.eq_active is not None:
      self.mjd.eq_active[:] = self.eq_active[world]
    for name, value in self.inputs.items():
      getattr(self.mjd, name)[:] = inputs.get(name, value[world])
    mujoco.mj_step(self.mjc, self.mjd, self.nstep)
    val = self.wqpos[world] @ self.mjd.qpos + self.wqvel[world] @ self.mjd.qvel
    if self.wplastic is not None:
      val += self.wplastic[world] @ self.mjd.plastic
    return float(val)

  def fd_input(self, name, world, mask=None):
    """Finite differences of one world's loss in a Data input."""
    x0 = self.inputs[name][world]
    eps = _INPUT_EPS[name] / (self.mjc.opt.timestep if name == "qvel" else 1.0)
    return _central(lambda x: self.loss(world, **{name: x}), x0, np.full(x0.shape, eps), mask)

  def fd_param(self, name, eps=1e-6, mask=None, direction=None, world=None):
    """Finite differences of the loss summed over worlds in a Model parameter."""
    array = getattr(self.mjc, name)
    base = array.copy()
    worlds = range(self.nworld) if world is None else (world,)

    def fn(value):
      array[:] = value
      return sum(self.loss(w) for w in worlds)

    if direction is not None:
      grad = (fn(base + eps * direction) - fn(base - eps * direction)) / (2.0 * eps)
      array[:] = base
      return grad
    if name == "flex_stiffness":
      kind = np.arange(base.size) % FLEX_STIFFNESS_3D
      scale = np.zeros(FLEX_STIFFNESS_3D)
      np.maximum.at(scale, kind, np.abs(base.ravel()))
      steps = eps * np.where(scale > 0.0, scale, scale.max())[kind].reshape(base.shape)
    else:
      selected = np.abs(base[mask]) if mask is not None and mask.any() else np.abs(base)
      fallback = float(selected.max()) if selected.size and selected.max() > 1e-8 else 1.0
      steps = eps * np.where(np.abs(base) > 1e-4 * fallback, np.abs(base), fallback)
    grad = _central(fn, base, steps, mask)
    array[:] = base
    return grad

  def grad_param(self, name):
    """Gradient of a Model parameter, in the shape of the MuJoCo C field."""
    return vars(self.m)[name].grad.numpy().astype(np.float64).reshape(getattr(self.mjc, name).shape)


class FlexRodDiffTest(parameterized.TestCase):
  def _assert_grad(self, name, value, reference):
    error = np.linalg.norm(value - reference) / np.linalg.norm(reference)
    self.assertLess(error, _REL_TOL, f"{name}: relative error {error}")

  def _assert_dir(self, name, grad, direction, fd):
    error = abs(float(np.dot(grad.ravel(), direction.ravel())) - fd) / np.linalg.norm(grad * direction)
    self.assertLess(error, _REL_TOL, f"{name}: directional relative error {error}")

  def _check_inputs(self, rollout, names=("qpos", "qvel")):
    """Checks forward parity against C and Data input gradients against C finite differences."""
    qpos, qvel = rollout.d[-1].qpos.numpy(), rollout.d[-1].qvel.numpy()
    pl_out = rollout.d[-1].plastic.numpy() if rollout.wplastic is not None else None
    grads = {name: vars(rollout.d[0])[name].grad.numpy().astype(np.float64) for name in names}
    for world in range(rollout.nworld):
      rollout.loss(world)
      np.testing.assert_allclose(qpos[world], rollout.mjd.qpos, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qvel[world], rollout.mjd.qvel, rtol=1e-4, atol=1e-4)
      if pl_out is not None:
        np.testing.assert_allclose(pl_out[world], rollout.mjd.plastic, rtol=1e-4, atol=1e-4)
      for name in names:
        self._assert_grad(f"{name}[{world}]", grads[name][world], rollout.fd_input(name, world))
    if rollout.nworld == 2:
      for name in names:
        self.assertFalse(np.allclose(grads[name][0], grads[name][1]))
    np.testing.assert_array_equal(rollout.d[-1].qpos.grad.numpy(), 0.0)
    np.testing.assert_array_equal(rollout.d[-1].qvel.grad.numpy(), 0.0)
    if rollout.wplastic is not None:
      np.testing.assert_array_equal(rollout.d[-1].plastic.grad.numpy(), 0.0)

  def _check_params(self, rollout, eps=1e-6, chain_ok=None):
    """Checks Model parameter gradients against C finite differences."""
    for name in rollout.params:
      if name == "flex_bending":
        param_mask, zero_mask = _differentiable_bending(rollout.mjc, rollout.m, chain_ok=chain_ok)
        grad = rollout.grad_param("flex_bending")
        np.testing.assert_array_equal(grad[zero_mask], 0.0)
        fd = rollout.fd_param("flex_bending", eps, mask=param_mask)
        self._assert_grad("flex_bending", grad[param_mask], fd[param_mask])
      elif name != "flex_stiffness":
        fd = rollout.fd_param(name, 1e-7 if name == "flex_damping" else eps)
        self._assert_grad(name, rollout.grad_param(name), fd)

  def _check_stiffness(self, rollout, snh):
    """Checks 3D flex_stiffness metric, SNH selector, and volume entries."""
    stiffness = rollout.mjc.flex_stiffness.reshape(-1, FLEX_STIFFNESS_3D)
    mask = np.zeros_like(stiffness, dtype=bool)
    mask[:, :21] = True
    if snh:
      mask[:, 21:] = True
    grad = rollout.grad_param("flex_stiffness").reshape(stiffness.shape)
    if not snh:
      np.testing.assert_array_equal(grad[:, 21:], 0.0)
    fd = rollout.fd_param("flex_stiffness", mask=mask.ravel()).reshape(stiffness.shape)
    self._assert_grad("flex_stiffness", grad[mask], fd[mask])

  def _check_plastic_in(self, rollout):
    """Checks anchored d[0].plastic director grads against C FD and zero dpsi_prev grads."""
    dpl = rollout.d[0].plastic.grad.numpy().astype(np.float64)
    padr_arr = rollout.m.flex_plasticadr.numpy()
    edgenum_arr = rollout.m.flex_rod_edgenum.numpy()
    dir_mask = np.zeros(rollout.mjc.nplastic, dtype=bool)
    dpsi_mask = np.zeros(rollout.mjc.nplastic, dtype=bool)
    for f in range(rollout.mjc.nflex):
      padr = int(padr_arr[f])
      if padr >= 0:
        nedge = int(edgenum_arr[f])
        dir_mask[padr : padr + 6 * nedge] = True
        dpsi_mask[padr + 6 * nedge : padr + 6 * nedge + max(0, nedge - 1)] = True
    for w in range(rollout.nworld):
      np.testing.assert_array_equal(dpl[w, dpsi_mask], 0.0)
      fd = rollout.fd_input("plastic", w, mask=dir_mask)
      self._assert_grad(f"plastic[{w}]", dpl[w, dir_mask], fd[dir_mask])

  @parameterized.named_parameters(
    dict(testcase_name="box_cg_w1", xml=_BOX_CHAIN_XML, solver="CG", nworld=1),
    dict(testcase_name="box_cg_w2", xml=_BOX_CHAIN_XML, solver="CG", nworld=2),
    dict(testcase_name="box_newton_w2", xml=_BOX_CHAIN_XML, solver="NEWTON", nworld=2),
    dict(testcase_name="clamped_mount_w2", xml=_CLAMPED_MOUNT_XML, solver="CG", nworld=2),
  )
  def test_1d_open_chain(self, xml, solver, nworld):
    """Multi-step open 1D DER rod chains: box section, clamped root+tail mount, CG & Newton."""
    mjm, mjd, m, d = test_data.fixture(xml=xml, overrides={"opt.solver": solver}, nworld=nworld)
    rng = np.random.default_rng(33 + nworld)
    q0 = mjm.qpos0[None] + 0.015 * rng.standard_normal((nworld, mjm.nq))
    v0 = 0.2 * rng.standard_normal((nworld, mjm.nv))
    q0, pl0 = _init_rod_plastic(mjm, q0, v0)
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    rollout = _RodRollout(
      mjm, mjd, m, d, nstep=3, params=("flex_bending", "flex_damping"), perturb=False, plastic=pl0, loss_plastic=True
    )
    rollout.backward()
    self._check_inputs(rollout)
    self._check_plastic_in(rollout)
    self._check_params(rollout)

  def test_1d_perturbed_params_and_inplace_update(self):
    """Off-compiled per-hinge flex_bending & flex_damping edits and in-place optimizer step."""
    mjm, mjd, m, d = test_data.fixture(xml=_BOX_CHAIN_XML, overrides={"opt.solver": "CG"}, nworld=2)
    rng = np.random.default_rng(77)
    q0 = mjm.qpos0[None] + 0.015 * rng.standard_normal((2, mjm.nq))
    v0 = 0.2 * rng.standard_normal((2, mjm.nv))
    q0, pl0 = _init_rod_plastic(mjm, q0, v0)
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))

    # Step 1: compile-time values, then mutate flex_bending & flex_damping in place.
    rollout = _RodRollout(
      mjm, mjd, m, d, nstep=2, params=("flex_bending", "flex_damping"), perturb=False, plastic=pl0, loss_plastic=True
    )
    rollout.backward()
    grad_before = rollout.grad_param("flex_bending").copy()

    bend = m.flex_bending.numpy().copy()
    nh = int(bend[0])
    for h in range(nh):
      a = 1 + ROD_HINGE_SIZE * h
      bend[a + 4] *= rng.uniform(0.6, 1.5)
      bend[a + 5] *= rng.uniform(0.5, 1.6)
      bend[a + 8] *= rng.uniform(0.6, 1.5)
    m.flex_bending.assign(bend)
    m.flex_damping.fill_(0.035)
    rollout.mjc.flex_bending[:] = bend
    rollout.mjc.flex_damping[:] = np.float32(0.035)
    rollout.backward()

    self.assertFalse(np.allclose(rollout.grad_param("flex_bending"), grad_before))
    self._check_inputs(rollout)
    self._check_plastic_in(rollout)
    self._check_params(rollout)

  @parameterized.product(kind=("circle", "circle_perturbed", "ring_3d", "star_eq_cg", "star_eq_newton"), nworld=(1, 2))
  def test_1d_centerline(self, kind, nworld):
    """Non-chain 1D rods: planar/3D closed rings (nominal & perturbed) and branched star."""
    if kind.startswith("circle"):
      mjm, mjd, m, d = test_data.fixture(
        xml=_RING_XML, qpos_noise=0.015, qvel_noise=0.2, qfrc_noise=0.05, xfrc_noise=0.05, nworld=nworld
      )
      if kind == "circle_perturbed":
        rng = np.random.default_rng(99)
        bend = m.flex_bending.numpy().copy()
        for h in range(int(bend[0])):
          a = 1 + ROD_HINGE_SIZE * h
          for slot in (4, 5, 6, 7, 8, 9):
            if bend[a + slot] != 0.0:
              bend[a + slot] *= rng.uniform(0.6, 1.5)
        m.flex_bending.assign(bend)
      params = ("flex_bending", "flex_damping")
      in_names = ("qpos", "qvel", "qfrc_applied", "xfrc_applied")
    elif kind == "ring_3d":
      # Non-planar 3D closed loop with nonzero reference torsion (slot 9 ts != 0).
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
          <worldbody>
            <flexcomp name="ring3d" type="direct" dim="1" radius="0.01" mass="0.1"
                      point="0.12 0.00 1.00  0.06 0.10 1.04  -0.06 0.10 1.01
                             -0.12 0.00 1.06  -0.06 -0.10 1.02  0.06 -0.10 0.98"
                      element="0 1  1 2  2 3  3 4  4 5  5 0">
              <elasticity young="1e5" poisson="0.3" damping="0.02"/><contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        qpos_noise=0.015,
        qvel_noise=0.2,
        nworld=nworld,
      )
      ts_slots = mjm.flex_bending[1 + 9 :: ROD_HINGE_SIZE]
      self.assertGreater(float(np.max(np.abs(ts_slots))), 1e-4)
      params = ("flex_bending", "flex_damping")
      in_names = ("qpos", "qvel")
    else:
      solver = "CG" if kind == "star_eq_cg" else "NEWTON"
      mjm, mjd, m, d = test_data.fixture(
        xml=_STAR_EQ_XML, qpos_noise=0.015, qvel_noise=0.2, overrides={"opt.solver": solver}, nworld=nworld
      )
      if solver == "CG":
        # Override put_model's 1e-6 float32 tolerance clamp so CG converges to adjoint accuracy.
        m.opt.tolerance.fill_(1e-10)
      params = ("flex_bending", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")
      in_names = ("qpos", "qvel")
    self.assertEqual(mjm.nplastic, 0)
    self.assertFalse(bool(m.flex_rod_is_chain.numpy().any()))
    rollout = _RodRollout(mjm, mjd, m, d, nstep=2, params=params)
    rollout.backward()
    self._check_inputs(rollout, names=in_names)
    self._check_params(rollout)
    for state in rollout.d:
      self.assertFalse(state.plastic.requires_grad)
      self.assertIsNone(state.plastic.grad)

  @parameterized.product(solver=("CG", "NEWTON"), nworld=(1, 2))
  def test_1d_chain_with_eq(self, solver, nworld):
    """Open 1D DER rod chain with EqType.FLEX edge equalities under CG and Newton."""
    mjm, mjd, m, d = test_data.fixture(xml=_BOX_EQ_XML, overrides={"opt.solver": solver}, nworld=nworld)
    if solver == "CG":
      # Override put_model's 1e-6 float32 tolerance clamp so CG converges to adjoint accuracy.
      m.opt.tolerance.fill_(1e-10)
    rng = np.random.default_rng(81 + nworld)
    q0 = mjm.qpos0[None] + 0.012 * rng.standard_normal((nworld, mjm.nq))
    v0 = 0.15 * rng.standard_normal((nworld, mjm.nv))
    q0, pl0 = _init_rod_plastic(mjm, q0, v0, perturb_qpos=0.008)
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    params = ("flex_bending", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")
    rollout = _RodRollout(mjm, mjd, m, d, nstep=2, params=params, perturb=False, plastic=pl0, loss_plastic=True)
    rollout.backward()
    self._check_inputs(rollout)
    self._check_plastic_in(rollout)
    self._check_params(rollout)

  def test_1d_long_rope_sparse_cholesky(self):
    """50-node rod with EqType.FLEX under Newton exercises the >100-DOF sparse Cholesky tier."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="Newton" iterations="300" tolerance="1e-10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="rope" type="grid" count="50 1 1" spacing="0.1 0.1 0.1" pos="0 0 1" radius="0.015" dim="1"
                    mass="0.1">
            <elasticity young="1e5" poisson="0.3" damping="0.02"/>
            <edge equality="true" solref="0.02 1" solimp="0.8 0.95 0.05 0.5 2"/>
            <contact selfcollide="none"/><pin id="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.015,
      qvel_noise=0.1,
    )
    self.assertGreater(mjm.nv, 100)
    params = ("flex_bending", "flex_damping", "eq_solref", "eq_solimp")
    rollout = _RodRollout(mjm, mjd, m, d, nstep=2, params=params, loss_plastic=True)
    rollout.backward()
    rng = np.random.default_rng(101)
    dir_q, dir_v = rng.standard_normal(mjm.nq), rng.standard_normal(mjm.nv)
    fd_q = (
      rollout.loss(0, qpos=rollout.inputs["qpos"][0] + 1e-6 * dir_q)
      - rollout.loss(0, qpos=rollout.inputs["qpos"][0] - 1e-6 * dir_q)
    ) / 2e-6
    fd_v = (
      rollout.loss(0, qvel=rollout.inputs["qvel"][0] + 1e-5 * dir_v)
      - rollout.loss(0, qvel=rollout.inputs["qvel"][0] - 1e-5 * dir_v)
    ) / 2e-5
    self._assert_dir("rope50_qpos", rollout.d[0].qpos.grad.numpy()[0].astype(np.float64), dir_q, fd_q)
    self._assert_dir("rope50_qvel", rollout.d[0].qvel.grad.numpy()[0].astype(np.float64), dir_v, fd_v)
    pm, zm = _differentiable_bending(mjm, m)
    db = rollout.grad_param("flex_bending")
    np.testing.assert_array_equal(db[zm], 0.0)
    dir_b = np.where(pm, rng.standard_normal(mjm.flex_bending.size) * np.maximum(np.abs(mjm.flex_bending), 1e-3), 0.0)
    self._assert_dir("rope50_flex_bending", db, dir_b, rollout.fd_param("flex_bending", eps=1e-6, direction=dir_b))
    for p in ("flex_damping", "eq_solref", "eq_solimp"):
      self._assert_grad(f"rope50_{p}", rollout.grad_param(p), rollout.fd_param(p, 1e-7 if p == "flex_damping" else 1e-6))

  @parameterized.parameters("chain", "ring")
  def test_1d_deterministic_atomics(self, kind):
    """DeterminismType.ATOMICS yields bitwise-identical gradients across repeated runs.

    On CUDA (nworld=64), multi-warp atomic contention on flex_damping and flex_bending makes
    non-deterministic atomics diverge across runs when flex_rod determinism is disabled. On CPU
    (nworld=2, serial execution), this verifies that the deterministic=True kernel specialization
    compiles, runs, and returns non-zero repeatable gradients.
    """
    xml = _BOX_EQ_XML if kind == "chain" else _RING_XML
    params = (
      ("flex_bending", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")
      if kind == "chain"
      else (
        "flex_bending",
        "flex_damping",
      )
    )
    is_cuda = wp.get_device().is_cuda
    nworld = 64 if is_cuda else 2
    nrepeat = 3 if is_cuda else 2

    def _run():
      mjm, mjd, m, d = test_data.fixture(xml=xml, overrides={"opt.solver": "CG", "opt.deterministic": "ATOMICS"}, nworld=nworld)
      rng = np.random.default_rng(141)
      q0 = mjm.qpos0[None] + 0.012 * rng.standard_normal((nworld, mjm.nq))
      v0 = 0.15 * rng.standard_normal((nworld, mjm.nv))
      pl0 = None
      if mjm.nplastic > 0:
        q0, pl0 = _init_rod_plastic(mjm, q0, v0)
      d.qpos.assign(q0.astype(np.float32))
      d.qvel.assign(v0.astype(np.float32))
      rollout = _RodRollout(mjm, mjd, m, d, nstep=1, params=params, perturb=False, plastic=pl0, loss_plastic=mjm.nplastic > 0)
      rollout.backward()
      out = [rollout.d[0].qpos.grad.numpy().copy(), rollout.d[0].qvel.grad.numpy().copy()]
      if mjm.nplastic > 0:
        out.append(rollout.d[0].plastic.grad.numpy().copy())
      out.extend(vars(rollout.m)[p].grad.numpy().copy() for p in params)
      return out

    runs = [_run() for _ in range(nrepeat)]
    for arr in runs[0]:
      self.assertGreater(np.linalg.norm(arr), 0.0)
    for other in runs[1:]:
      for got, want in zip(other, runs[0]):
        np.testing.assert_array_equal(got, want)

  def test_1d_cotangent_scale_and_nonfinite_isolation(self):
    """Cotangent linearity (1e-18..1e+18) and per-world isolation for NaN plastic / plastic.grad."""
    mjm, mjd, m, d = test_data.fixture(xml=_BOX_CHAIN_XML, overrides={"opt.solver": "CG"}, nworld=2)
    rng = np.random.default_rng(176)
    q0 = mjm.qpos0[None] + 0.015 * rng.standard_normal((2, mjm.nq))
    v0 = 0.2 * rng.standard_normal((2, mjm.nv))
    q0, pl0 = _init_rod_plastic(mjm, q0, v0)
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    rollout = _RodRollout(
      mjm, mjd, m, d, nstep=1, params=("flex_bending", "flex_damping"), perturb=False, plastic=pl0, loss_plastic=True
    )
    rollout.backward()
    ref_q = rollout.d[0].qpos.grad.numpy().astype(np.float64)
    ref_v = rollout.d[0].qvel.grad.numpy().astype(np.float64)
    ref_p = rollout.d[0].plastic.grad.numpy().astype(np.float64)
    for scale in (1e-18, 1e18):
      with self.subTest(scale=scale):
        with wp.Tape() as tape:
          mjw.step(m, rollout.d[0], rollout.d[1])
        tape.zero()
        rollout.d[1].qpos.grad.assign((scale * rollout.wqpos).astype(np.float32))
        rollout.d[1].qvel.grad.assign((scale * rollout.wqvel).astype(np.float32))
        rollout.d[1].plastic.grad.assign((scale * rollout.wplastic).astype(np.float32))
        tape.backward()
        np.testing.assert_allclose(rollout.d[0].qpos.grad.numpy() / scale, ref_q, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(rollout.d[0].qvel.grad.numpy() / scale, ref_v, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(rollout.d[0].plastic.grad.numpy() / scale, ref_p, rtol=1e-4, atol=1e-5)

    dir_mask = np.zeros(mjm.nplastic, dtype=bool)
    dir_mask[: 6 * int(m.flex_rod_edgenum.numpy()[0])] = True
    param_mask, _ = _differentiable_bending(mjm, m)
    for bad_where in ("plastic_in", "plastic_out_grad"):
      with self.subTest(bad_where=bad_where):
        rollout.d[0].plastic.assign(pl0.astype(np.float32))
        if bad_where == "plastic_in":
          pl_bad = pl0.copy()
          pl_bad[0, 0] = np.nan
          rollout.d[0].plastic.assign(pl_bad.astype(np.float32))
        with wp.Tape() as tape:
          mjw.step(m, rollout.d[0], rollout.d[1])
        tape.zero()
        wp.copy(rollout.d[1].qpos.grad, rollout.seed_qpos)
        wp.copy(rollout.d[1].qvel.grad, rollout.seed_qvel)
        if bad_where == "plastic_out_grad":
          wpl_bad = rollout.wplastic.copy()
          wpl_bad[0, 0] = np.nan
          rollout.d[1].plastic.grad.assign(wpl_bad.astype(np.float32))
        else:
          wp.copy(rollout.d[1].plastic.grad, rollout.seed_plastic)
        tape.backward()
        dq = rollout.d[0].qpos.grad.numpy().astype(np.float64)
        dv = rollout.d[0].qvel.grad.numpy().astype(np.float64)
        dpl = rollout.d[0].plastic.grad.numpy().astype(np.float64)
        self.assertTrue(np.isnan(dq[0]).all())
        self.assertTrue(np.isnan(dv[0]).all())
        self.assertTrue(np.isnan(dpl[0]).all())
        self.assertEqual(int(rollout.d[1].overflow.numpy()[0]) & int(OverflowType.ITERATIONS), 0)
        self._assert_grad(f"{bad_where}_w1_qpos", dq[1], rollout.fd_input("qpos", 1))
        self._assert_grad(f"{bad_where}_w1_qvel", dv[1], rollout.fd_input("qvel", 1))
        self._assert_grad(f"{bad_where}_w1_plastic", dpl[1, dir_mask], rollout.fd_input("plastic", 1, mask=dir_mask)[dir_mask])
        self.assertTrue(np.isnan(m.flex_bending.grad.numpy()[param_mask]).all())
        self.assertTrue(np.isnan(m.flex_damping.grad.numpy()[0]))

  @parameterized.parameters("CG", "NEWTON")
  @absltest.skipIf(not wp.get_device().is_cuda, "CUDA graph capture requires a CUDA device.")
  def test_1d_graph_capture(self, solver):
    """A 1D rod rollout + backward replay from CUDA graph matches eager (warm and cold)."""
    params = ("flex_bending", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")

    def _make_rollout():
      mjm, mjd, m, d = test_data.fixture(
        xml=_BOX_EQ_XML, overrides={"opt.solver": solver, "opt.deterministic": "ALL"}, nworld=2
      )
      rng = np.random.default_rng(131)
      q0 = mjm.qpos0[None] + 0.012 * rng.standard_normal((2, mjm.nq))
      v0 = 0.15 * rng.standard_normal((2, mjm.nv))
      q0, pl0 = _init_rod_plastic(mjm, q0, v0)
      d.qpos.assign(q0.astype(np.float32))
      d.qvel.assign(v0.astype(np.float32))
      return _RodRollout(mjm, mjd, m, d, nstep=2, params=params, perturb=False, plastic=pl0, loss_plastic=True)

    ref = _make_rollout()
    ref.backward()
    want_inputs = [vars(ref.d[0])[f].grad.numpy() for f in ("qpos", "qvel", "plastic")]
    want_params = [vars(ref.m)[p].grad.numpy() for p in params]
    for arr in (*want_inputs, *want_params):
      self.assertGreater(np.linalg.norm(arr), 0.0)

    for warm_up in (True, False):
      with self.subTest(warm_up=warm_up):
        rollout = _make_rollout()
        if warm_up:
          rollout.backward()
        with wp.ScopedCapture() as capture:
          rollout.backward()
        for _ in range(2):
          wp.capture_launch(capture.graph)
        wp.synchronize()
        got_inputs = [vars(rollout.d[0])[f].grad.numpy() for f in ("qpos", "qvel", "plastic")]
        got_params = [vars(rollout.m)[p].grad.numpy() for p in params]
        for got, want in zip((*got_inputs, *got_params), (*want_inputs, *want_params)):
          np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
    dict(testcase_name="ipc", reason="IPC", edits={"opt.enableflags": int(EnableBit.IPC)}),
    dict(
      testcase_name="moving_clamp",
      reason="clamped 1D rod ends on moving bodies",
      parent='<joint type="hinge" axis="0 1 0"/><geom size="0.02" mass="1"/>',
      pin='<pin id="0 1"/>',
    ),
    dict(testcase_name="rod_stretch_stiffness", reason="1D flexes with stretch stiffness", edits={"flex_stiffnessadr": 0}),
    dict(
      testcase_name="non_chain_plasticity",
      reason="plasticity on non-chain flexes",
      xml=_RING_XML,
      edits={"flex_plasticadr": 0},
    ),
    dict(
      testcase_name="twist_config",
      reason="unsupported 1D rod twist configuration",
      xml=_RING_XML,
      edits={"flex_rod_has_twist": True},
    ),
    dict(
      testcase_name="duplicate_twist_jnt",
      reason="duplicate 1D rod twist joints",
      mutate=lambda m, _d, _do: m.flex_rodedge_jnt.assign(
        np.full_like(m.flex_rodedge_jnt.numpy(), m.flex_rodedge_jnt.numpy()[0])
      ),
    ),
    dict(testcase_name="malformed_plastic", reason="malformed 1D rod plastic layout", edits={"flex_plasticadr": 1}),
    dict(testcase_name="joint_plasticity", reason="joint plasticity", edits={"jnt_plasticadr": 0}),
    dict(
      testcase_name="nplastic_mismatch",
      reason="plasticity other than 1D DER rod reference frames",
      xml=_RING_XML,
      edits={"nplastic": 1},
    ),
    dict(
      testcase_name="welded_twist_child",
      reason="bodies welded to a 1D rod twist-hinge body",
      world='<body name="extra" pos="0 0.2 1"/>',
      mutate=lambda m, _d, _do: m.body_weldid.assign(
        np.concatenate([m.body_weldid.numpy()[:-1], [m.jnt_bodyid.numpy()[m.jnt_type.numpy() == 3][0]]])
      ),
    ),
    dict(testcase_name="aliased_plastic", reason="input plastic aliases output state", step_mode="aliased_plastic"),
    dict(
      testcase_name="neg_damping",
      reason="negative flex_damping",
      mutate=lambda m, _d, _do: m.flex_damping.fill_(-0.01),
    ),
    dict(
      testcase_name="nonfinite_bending",
      reason="non-finite flex_bending",
      mutate=lambda m, _d, _do: m.flex_bending.assign(
        np.concatenate([[m.flex_bending.numpy()[0]], [np.nan], m.flex_bending.numpy()[2:]])
      ),
    ),
    dict(
      testcase_name="mutated_header",
      reason="inconsistent flex_bending hinge header",
      mutate=lambda m, _d, _do: m.flex_bending.assign(np.concatenate([[99.0], m.flex_bending.numpy()[1:]])),
    ),
    dict(
      testcase_name="mutated_chain_vert",
      reason="inconsistent flex_bending hinge header, vertex indices, or mode tags",
      mutate=lambda m, _d, _do: _edit_bending(m, 1, 2.0),
    ),
    dict(
      testcase_name="mutated_chain_v3",
      reason="inconsistent flex_bending hinge header, vertex indices, or mode tags",
      mutate=lambda m, _d, _do: _edit_bending(m, 4, 0.0),
    ),
    dict(
      testcase_name="mutated_twist_jnt",
      reason="inconsistent flex_bending twist-joint or box-section metadata",
      mutate=lambda m, _d, _do: _edit_bending(m, 8, -1.0),
    ),
    dict(
      testcase_name="mutated_box_flag",
      reason="inconsistent flex_bending twist-joint or box-section metadata",
      xml=_BOX_CHAIN_XML,
      mutate=lambda m, _d, _do: _edit_bending(m, 10, 0.0),
    ),
    dict(
      testcase_name="chain_k1_zero",
      reason="non-positive bending stiffness",
      mutate=lambda m, _d, _do: _edit_bending(m, 5, 0.0),
    ),
    dict(
      testcase_name="chain_k2_neg",
      reason="non-positive bending stiffness",
      mutate=lambda m, _d, _do: _edit_bending(m, 6, -1.0),
    ),
    dict(
      testcase_name="chain_kt_neg",
      reason="negative torsional stiffness",
      mutate=lambda m, _d, _do: _edit_bending(m, 9, -0.01),
    ),
    dict(
      testcase_name="chain_kb0_neg",
      reason="negative bending stiffness or rest curvature",
      mutate=lambda m, _d, _do: _edit_bending(m, 7, -0.01),
    ),
    dict(
      testcase_name="ring_neg_stiffness",
      reason="negative bending stiffness or rest curvature",
      xml=_RING_XML,
      mutate=lambda m, _d, _do: _edit_bending(m, 5, -0.01),
    ),
    dict(
      testcase_name="star_out_of_csr_vert",
      reason="inconsistent flex_bending hinge header, vertex indices, or mode tags",
      xml=_STAR_EQ_XML,
      mutate=lambda m, _d, _do: _edit_bending(m, 1, 5.0),
    ),
    dict(
      testcase_name="chain_v3_frac_neg",
      reason="inconsistent flex_bending hinge header, vertex indices, or mode tags",
      xml=_BOX_CHAIN_XML,
      mutate=lambda m, _d, _do: _edit_bending(m, 4, -1.5),
    ),
    dict(
      testcase_name="star_v3_frac_neg_neg_stiff",
      reason="inconsistent flex_bending hinge header, vertex indices, or mode tags",
      xml=_STAR_EQ_XML,
      mutate=lambda m, _d, _do: _edit_bending_many(m, {4: -0.5, 6: -5.0, 8: -3.0}),
    ),
    dict(
      testcase_name="clamped_tail_slot7_frac_neg",
      reason="inconsistent flex_bending twist-joint or box-section metadata",
      xml=_CLAMPED_MOUNT_XML,
      mutate=lambda m, _d, _do: _edit_bending(
        m,
        1 + ROD_HINGE_SIZE * (int(np.flatnonzero(m.flex_rodedge_jnt.numpy()[1:] < 0)[0])) + 7,
        -0.5,
      ),
    ),
    dict(
      testcase_name="open_centerline_slot7_frac_neg",
      reason="inconsistent flex_bending twist-joint or box-section metadata",
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
        <worldbody>
          <body name="rod_1" pos="0.1 0 1"><inertial pos="0 0 0" mass="0.025" diaginertia="4e-7 4e-7 4e-7"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide"/></body>
          <body name="rod_2" pos="0.2 0.02 1.01"><inertial pos="0 0 0" mass="0.025" diaginertia="4e-7 4e-7 4e-7"/>
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide"/></body>
        </worldbody>
        <deformable>
          <flex name="rod" dim="1" radius="0.008" body="world rod_1 rod_2" vertex="0 0 1 0 0 0 0 0 0" element="0 1 1 2">
            <contact selfcollide="none"/><elasticity young="1e5" poisson="0.3" damping="0.02"/>
          </flex>
        </deformable>
      </mujoco>
      """,
      mutate=lambda m, _d, _do: _edit_bending(m, 8, -0.5),
    ),
    dict(
      testcase_name="star_v0_overflow",
      reason="inconsistent flex_bending hinge header, vertex indices, or mode tags",
      xml=_STAR_EQ_XML,
      mutate=lambda m, _d, _do: _edit_bending(m, 1, 1e20),
    ),
    dict(
      testcase_name="star_v3_overflow",
      reason="inconsistent flex_bending hinge header, vertex indices, or mode tags",
      xml=_STAR_EQ_XML,
      mutate=lambda m, _d, _do: _edit_bending(m, 4, 1e20),
    ),
    dict(
      testcase_name="static_parent_twist_body",
      reason="joints other than flex vertex slide joints and 1D rod twist hinges",
      mutate=lambda m, _d, _do: _reparent_first_twist(m, 1),
    ),
    dict(
      testcase_name="offset_jnt_pos",
      reason="joints other than flex vertex slide joints and 1D rod twist hinges",
      mutate=lambda m, _d, _do: _offset_first_twist_jnt_pos(m),
    ),
    dict(
      testcase_name="offset_body_ipos",
      reason="joints other than flex vertex slide joints and 1D rod twist hinges",
      mutate=lambda m, _d, _do: _offset_first_twist_body_ipos(m),
    ),
    dict(
      testcase_name="empty_bending",
      reason="invalid flex_bending shape",
      mutate=lambda m, _d, _do: setattr(m, "flex_bending", wp.zeros(0, dtype=float)),
    ),
    dict(
      testcase_name="short_bending",
      reason="invalid flex_bending shape",
      mutate=lambda m, _d, _do: setattr(m, "flex_bending", wp.zeros(5, dtype=float)),
    ),
    dict(
      testcase_name="empty_rodhinge_map",
      reason="invalid flex_rodhinge_map shape",
      mutate=lambda m, _d, _do: setattr(m, "flex_rodhinge_map", wp.zeros(0, dtype=wp.vec2i)),
    ),
    dict(
      testcase_name="empty_damping",
      reason="invalid flex_damping shape",
      mutate=lambda m, _d, _do: setattr(m, "flex_damping", wp.zeros(0, dtype=float)),
    ),
    dict(
      testcase_name="empty_length0",
      reason="invalid flexedge_length0 shape",
      mutate=lambda m, _d, _do: setattr(m, "flexedge_length0", wp.zeros(0, dtype=float)),
    ),
  )
  def test_1d_unsupported(
    self, reason, parent="", pin='<pin id="0"/>', world="", edits=None, mutate=None, step_mode="normal", xml=None
  ):
    """Unsupported 1D rod configurations and invalid flex_bending edits raise before recording."""
    xml = (
      xml
      or f"""
    <mujoco>
      <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
      <worldbody>
        <body name="parent" pos="0 0 1">
          {parent}
          <flexcomp name="rod" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" mass="0.1" radius="0.01" dim="1">
            <elasticity young="1e5" poisson="0.3" damping="0.02"/>
            <contact selfcollide="none"/>
            {pin}
          </flexcomp>
        </body>
        {world}
      </worldbody>
    </mujoco>
    """
    )
    mjm, mjd, m, d = test_data.fixture(xml=xml)
    d_out = mjw.put_data(mjm, mjd, nvmax=mjm.nv)
    for path, value in (edits or {}).items():
      owner, _, name = path.rpartition(".")
      owner = vars(m)[owner] if owner else m
      target = vars(owner)[name]
      if isinstance(target, wp.array):
        target.fill_(value)
      else:
        setattr(owner, name, value)
    if mutate is not None:
      mutate(m, d, d_out)
    qpos_before = d.qpos.numpy()
    if step_mode == "aliased_plastic":
      d_out = dataclasses.replace(d_out, plastic=d.plastic)
    else:
      d_out.qpos.fill_(wp.inf)
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, reason):
      mjw.step(m, d, d_out)
    self.assertEmpty(tape.launches)
    self.assertEmpty(tape.gradients)
    np.testing.assert_array_equal(d.qpos.numpy(), qpos_before)
    if step_mode == "normal":
      np.testing.assert_array_equal(d_out.qpos.numpy(), np.inf)

  def test_1d_bending_survey_rechecks_inplace_mutations(self):
    """Cached bending gate re-runs on eager recorded steps while bending/damping require grad."""
    mjm, mjd, m, d = test_data.fixture(xml=_BOX_CHAIN_XML)
    d_out = mjw.put_data(mjm, mjd, nvmax=mjm.nv)
    m.flex_bending.requires_grad = True
    m.flex_damping.requires_grad = True
    # First recorded step passes and populates the cache.
    with wp.Tape():
      mjw.step(m, d, d_out)
    # In-place mutation of k2 = k1 + dk <= 0 must be caught on the next step.
    _edit_bending(m, 6, -1.0)
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, "non-positive bending stiffness"):
      mjw.step(m, d, d_out)
    self.assertEmpty(tape.launches)
    # Restoring flex_bending and setting negative flex_damping must also be caught.
    m.flex_bending.assign(mjm.flex_bending.astype(np.float32))
    m.flex_damping.fill_(-0.01)
    with wp.Tape() as tape2, self.assertRaisesRegex(NotImplementedError, "negative flex_damping"):
      mjw.step(m, d, d_out)
    self.assertEmpty(tape2.launches)
    # An AdamW-style weight-decay step moves integer index/sentinel slots off integers.
    m.flex_damping.assign(mjm.flex_damping.astype(np.float32))
    m.flex_bending.assign((mjm.flex_bending * (1.0 - 1e-3)).astype(np.float32))
    with wp.Tape() as tape3, self.assertRaisesRegex(NotImplementedError, "inconsistent flex_bending hinge header"):
      mjw.step(m, d, d_out)
    self.assertEmpty(tape3.launches)

  @parameterized.product(solver=("CG", "NEWTON"), nworld=(1, 2))
  def test_1d_mixed_3d(self, solver, nworld):
    """Coupled 3D elastic solid (default & SNH) + two 1D DER rods with EqType.FLEX and offsets."""
    snh = solver == "NEWTON"
    spec = mujoco.MjSpec.from_string(
      """
      <mujoco>
        <option integrator="discrete" timestep="0.004" iterations="200" tolerance="1e-10"><flag contact="disable"/></option>
        <worldbody>
          <flexcomp name="cube" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0.5 0 1" dim="3" mass="0.5"
                    radius="0.001">
            <elasticity young="5e3" poisson="0.3" damping="0.02"/><contact selfcollide="none"/><pin id="0"/>
          </flexcomp>
          <flexcomp name="rod1" type="grid" count="4 1 1" spacing="0.1 0.1 0.1" pos="-0.4 0 1" radius="0.01" dim="1" mass="0.1">
            <elasticity young="1e5" poisson="0.3" damping="0.02"/><contact selfcollide="none"/><pin id="0"/>
          </flexcomp>
          <flexcomp name="rod2" type="direct" dim="1" radius="0.015" mass="0.1"
                    point="0.1000 0.0000 1.0000  0.0765 0.0644 1.0600  0.0170 0.0985 1.1200
                           -0.0505 0.0863 1.1800  -0.0942 0.0335 1.2400  -0.0936 -0.0351 1.3000"
                    element="0 1  1 2  2 3  3 4  4 5">
            <elasticity young="1e5" poisson="0.3" damping="0.02" section="box" sectionsize="0.025 0.015"/>
            <edge equality="true" solref="0.02 1" solimp="0.8 0.95 0.05 0.5 2"/>
            <contact selfcollide="none"/><pin id="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    if snh:
      spec.flexes[0].elastic3d = 1
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON if snh else mujoco.mjtSolver.mjSOL_CG
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    m.opt.tolerance.fill_(1e-10)
    self.assertGreater(int(m.flex_rod_edgeadr.numpy()[2]), 0)
    self.assertGreater(int(m.flex_rod_hingeadr.numpy()[2]), 0)
    self.assertGreater(int(m.flex_plasticadr.numpy()[2]), 0)
    d = mjw.put_data(mjm, mjd, nworld=nworld)
    rng = np.random.default_rng(81 + nworld)
    q0 = mjm.qpos0[None] + 0.012 * rng.standard_normal((nworld, mjm.nq))
    v0 = 0.15 * rng.standard_normal((nworld, mjm.nv))
    q0, pl0 = _init_rod_plastic(mjm, q0, v0, perturb_qpos=0.008)
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    params = ("flex_stiffness", "flex_bending", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")
    rollout = _RodRollout(mjm, mjd, m, d, nstep=2, params=params, perturb=False, plastic=pl0, loss_plastic=True)
    rollout.backward()
    self._check_inputs(rollout)
    self._check_plastic_in(rollout)
    self._check_stiffness(rollout, snh=snh)
    self._check_params(rollout)

  @parameterized.parameters(1, 2)
  def test_1d_twist_applied_xquat_and_site(self, nworld):
    """qfrc_applied, xfrc_applied torque on twist HINGE bodies, and xquat/site_xpos output loss."""
    xml_with_site = _BOX_CHAIN_XML.replace("<worldbody>", '<worldbody><site name="tw_site" pos="0.03 -0.02 0.04"/>')
    mjm = mujoco.MjModel.from_xml_string(xml_with_site)
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    twist_bodies = [int(mjm.jnt_bodyid[j]) for j in range(mjm.njnt) if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    self.assertNotEmpty(twist_bodies)
    # Attach the off-center site to a twist HINGE body to exercise the HINGE site_xpos VJP.
    mjm.site_bodyid[0] = twist_bodies[0]
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)
    rng = np.random.default_rng(51 + nworld)
    q0 = mjm.qpos0[None] + 0.015 * rng.standard_normal((nworld, mjm.nq))
    v0 = 0.2 * rng.standard_normal((nworld, mjm.nv))
    q0, pl0 = _init_rod_plastic(mjm, q0, v0)
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    d.qfrc_applied.assign((0.05 * rng.standard_normal((nworld, mjm.nv))).astype(np.float32))
    d.xfrc_applied.assign((0.05 * rng.standard_normal((nworld, mjm.nbody, 6))).astype(np.float32))
    rollout = _RodRollout(mjm, mjd, m, d, nstep=2, perturb=False, plastic=pl0, loss_plastic=True)
    rollout.backward()
    self._check_inputs(rollout, names=("qpos", "qvel", "qfrc_applied", "xfrc_applied"))
    xfrc_g = rollout.d[0].xfrc_applied.grad.numpy()
    self.assertGreater(max(np.linalg.norm(xfrc_g[:, b, 3:6]) for b in twist_bodies), 1e-4)

    # xquat and off-center site_xpos output gradients on twist HINGE bodies:
    if nworld == 1:
      wxq = rng.standard_normal((1, mjm.nbody, 4))
      ws = rng.standard_normal((1, mjm.nsite, 3))
      rollout.d[0].qpos.grad.zero_()
      rollout.d[0].qvel.grad.zero_()
      with wp.Tape() as tape_xq:
        for a, b in zip(rollout.d, rollout.d[1:]):
          mjw.step(m, a, b)
      tape_xq.zero()
      wp.copy(rollout.d[-1].qpos.grad, rollout.seed_qpos)
      wp.copy(rollout.d[-1].qvel.grad, rollout.seed_qvel)
      wp.copy(rollout.d[-1].plastic.grad, rollout.seed_plastic)
      rollout.d[-1].xquat.grad.assign(wxq.astype(np.float32))
      rollout.d[-1].site_xpos.grad.assign(ws.astype(np.float32))
      tape_xq.backward()
      np.testing.assert_array_equal(rollout.d[-1].xquat.grad.numpy(), 0.0)
      np.testing.assert_array_equal(rollout.d[-1].site_xpos.grad.numpy(), 0.0)

      def _xq_loss(qp, qv):
        return float(
          rollout.loss(0, qpos=qp, qvel=qv) + np.sum(wxq[0] * rollout.mjd.xquat) + np.sum(ws[0] * rollout.mjd.site_xpos)
        )

      dq_fd = _central(
        lambda x: _xq_loss(x, rollout.inputs["qvel"][0]), rollout.inputs["qpos"][0].copy(), np.full(mjm.nq, 1e-7)
      )
      dv_fd = _central(
        lambda x: _xq_loss(rollout.inputs["qpos"][0], x),
        rollout.inputs["qvel"][0].copy(),
        np.full(mjm.nv, 1e-7 / mjm.opt.timestep),
      )
      self._assert_grad("xquat_site_qpos", rollout.d[0].qpos.grad.numpy()[0], dq_fd)
      self._assert_grad("xquat_site_qvel", rollout.d[0].qvel.grad.numpy()[0], dv_fd)

  @parameterized.parameters(1, 2)
  def test_1d_unanchored_plastic(self, nstep):
    """Unanchored Mode 2/3 director transport (t=0 plastic==0) and transition to anchored Mode 1."""
    mjm, mjd, m, d = test_data.fixture(xml=_BOX_CHAIN_XML, overrides={"opt.solver": "CG"}, nworld=1)
    rng = np.random.default_rng(61 + nstep)
    q0 = mjm.qpos0[None] + 0.015 * rng.standard_normal((1, mjm.nq))
    v0 = 0.2 * rng.standard_normal((1, mjm.nv))
    pl0 = np.zeros((1, mjm.nplastic))
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    rollout = _RodRollout(
      mjm, mjd, m, d, nstep=nstep, params=("flex_bending", "flex_damping"), perturb=False, plastic=pl0, loss_plastic=True
    )
    rollout.backward()
    self._check_inputs(rollout)
    self._check_params(rollout)
    # Unanchored step 0 re-initializes from rest geometry, so d[0].plastic.grad must be exact zero.
    np.testing.assert_array_equal(rollout.d[0].plastic.grad.numpy(), 0.0)

  def test_1d_folded_fallback(self):
    """180-deg folded fallback (mixed batch eval_chain_ok=[False, True] + kb0 slot 6)."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
        <worldbody>
          <flexcomp name="rod" type="direct" dim="1" radius="0.01" mass="0.1"
                    point="0 0 1  0.1 0 1  0.2 0.03 1.01  0.29 0.08 1.03  0.37 0.15 1.06"
                    element="0 1  1 2  2 3  3 4">
            <elasticity young="1e5" poisson="0.3" damping="0.02"/><contact selfcollide="none"/><pin id="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
    )
    rng = np.random.default_rng(101)
    q0 = mjm.qpos0[None].repeat(2, axis=0)
    # World 0 folds vertex 2 back onto pinned vertex 0 (180-deg fold); world 1 stays smooth.
    q0[0, 0:3], q0[0, 3:6] = 0.0, np.array([-0.2, -0.03, -0.01])
    q0[0, 6:9], q0[0, 9:12] = np.array([-0.30, 0.02, -0.01]), np.array([-0.33, 0.05, -0.01])
    q0[1] += 0.015 * rng.standard_normal(mjm.nq)
    v0 = 0.2 * rng.standard_normal((2, mjm.nv))
    q0, pl0 = _init_rod_plastic(mjm, q0, v0, perturb_qpos=0.0)
    q0[1] += 0.01 * rng.standard_normal(mjm.nq)
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    rollout = _RodRollout(
      mjm, mjd, m, d, nstep=1, params=("flex_bending", "flex_damping"), perturb=False, plastic=pl0, loss_plastic=True
    )
    rollout.backward()
    chain_ok = rollout.d[1].flex_rod_chain_ok.numpy()
    np.testing.assert_array_equal(chain_ok[:, 0], [False, True])
    dq0_mask = np.ones(mjm.nq, dtype=bool)
    dq0_mask[0:6] = False
    dir_mask = np.zeros(mjm.nplastic, dtype=bool)
    dir_mask[: 6 * int(m.flex_rod_edgenum.numpy()[0])] = True
    dqpos = rollout.d[0].qpos.grad.numpy().astype(np.float64)
    dqvel = rollout.d[0].qvel.grad.numpy().astype(np.float64)
    dpl = rollout.d[0].plastic.grad.numpy().astype(np.float64)
    self._assert_grad("folded_w0_qpos", dqpos[0, dq0_mask], rollout.fd_input("qpos", 0, mask=dq0_mask)[dq0_mask])
    self._assert_grad("folded_w0_qvel", dqvel[0], rollout.fd_input("qvel", 0))
    self._assert_grad("folded_w0_plastic", dpl[0], rollout.fd_input("plastic", 0))
    self._assert_grad("folded_w1_qpos", dqpos[1], rollout.fd_input("qpos", 1))
    self._assert_grad("folded_w1_qvel", dqvel[1], rollout.fd_input("qvel", 1))
    self._assert_grad("folded_w1_plastic", dpl[1, dir_mask], rollout.fd_input("plastic", 1, mask=dir_mask)[dir_mask])
    self._check_params(rollout, chain_ok=chain_ok)
    # Check non-folded hinges' kb0 slot 6 individually so k1/kt scale cannot mask it.
    kb0_idx = [1 + ROD_HINGE_SIZE * h + 6 for h in range(1, 3)]
    kb0_mask = np.zeros(mjm.flex_bending.size, dtype=bool)
    kb0_mask[kb0_idx] = True
    kb0_grad = rollout.grad_param("flex_bending")[kb0_idx]
    kb0_fd = rollout.fd_param("flex_bending", mask=kb0_mask)[kb0_idx]
    self.assertGreater(float(np.linalg.norm(kb0_fd)), 1e-4)
    self._assert_grad("folded_kb0", kb0_grad, kb0_fd)
    self.assertEqual(float(rollout.grad_param("flex_bending")[1 + 6]), 0.0)

  @parameterized.parameters("chain", "ring")
  def test_1d_zero_damping_and_zero_kt_right_hand(self, kind):
    """At flex_damping == 0 (and DER kt == 0), analytic grad matches inward right-hand C FD D_+."""
    if kind == "chain":
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
          <worldbody>
            <flexcomp name="rod" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" pos="0 0 1" radius="0.01" dim="1" mass="0.1">
              <elasticity young="1e5" poisson="0.3" damping="0.02"/><contact selfcollide="none"/><pin id="0"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        qpos_noise=0.015,
        qvel_noise=0.2,
        nworld=2,
      )
      nstep = 3
      loss_plastic = True
    else:
      mjm, mjd, m, d = test_data.fixture(xml=_RING_XML, qpos_noise=0.015, qvel_noise=0.2, nworld=2)
      nstep = 2
      loss_plastic = False

    m.flex_damping.fill_(0.0)
    m.flex_damping.requires_grad = True
    rollout = _RodRollout(mjm, mjd, m, d, nstep=nstep, params=("flex_bending",), loss_plastic=loss_plastic)
    rollout.backward()
    self._check_inputs(rollout)
    self._check_params(rollout)

    # Right-hand 2nd-order C FD for flex_damping at 0 (compiled with damping > 0 so edge J exists):
    def _loss_d(val):
      rollout.mjc.flex_damping[:] = val
      return sum(rollout.loss(w) for w in range(2))

    eps = 1e-6
    fd_d0 = (-3.0 * _loss_d(0.0) + 4.0 * _loss_d(eps) - _loss_d(2.0 * eps)) / (2.0 * eps)
    rollout.mjc.flex_damping[:] = 0.0
    ad_d0 = float(m.flex_damping.grad.numpy()[0])
    self.assertLess(abs(ad_d0 - fd_d0) / abs(fd_d0), _REL_TOL)

    # Also verify kt == 0 right-hand D_+ on an open DER chain with positive damping:
    if kind == "chain":
      mjm_k, mjd_k, m_k, d_k = test_data.fixture(xml=_BOX_CHAIN_XML, overrides={"opt.solver": "CG"}, nworld=1)
      rng = np.random.default_rng(191)
      q0 = mjm_k.qpos0[None] + 0.015 * rng.standard_normal((1, mjm_k.nq))
      v0 = 0.2 * rng.standard_normal((1, mjm_k.nv))
      q0, pl0 = _init_rod_plastic(mjm_k, q0, v0)
      d_k.qpos.assign(q0.astype(np.float32))
      d_k.qvel.assign(v0.astype(np.float32))
      bend_k = m_k.flex_bending.numpy().copy()
      kt_idx = 1 + 8  # hinge 0 kt slot
      bend_k[kt_idx] = 0.0
      m_k.flex_bending.assign(bend_k)
      r_k = _RodRollout(
        mjm_k, mjd_k, m_k, d_k, nstep=2, params=("flex_bending",), perturb=False, plastic=pl0, loss_plastic=True
      )
      r_k.backward()
      self._check_inputs(r_k)
      base_b = r_k.mjc.flex_bending.copy()

      def _loss_kt(val):
        r_k.mjc.flex_bending[:] = base_b
        r_k.mjc.flex_bending[kt_idx] = val
        return r_k.loss(0)

      eps_k = 1e-6
      fd_kt0 = (-3.0 * _loss_kt(0.0) + 4.0 * _loss_kt(eps_k) - _loss_kt(2.0 * eps_k)) / (2.0 * eps_k)
      r_k.mjc.flex_bending[:] = base_b
      ad_kt0 = float(m_k.flex_bending.grad.numpy()[kt_idx])
      self.assertLess(abs(ad_kt0 - fd_kt0) / abs(fd_kt0), _REL_TOL)

  def test_1d_zero_dk_right_hand(self):
    """At dk == 0 on a straight circular DER chain, slot 5 matches right-hand C FD D_+."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="Newton" iterations="200" tolerance="1e-10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="rod" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" pos="0 0 1" radius="0.01" dim="1" mass="0.2">
            <elasticity young="2e5" poisson="0.3" damping="0.015"/><contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=1,
    )
    rng = np.random.default_rng(42)
    q0 = mjm.qpos0[None] + 0.03 * rng.uniform(-1.0, 1.0, (1, mjm.nq))
    q0[0, -4:] = [0.0, 0.78, 0.0, 0.78]
    v0 = rng.uniform(-0.4, 0.4, (1, mjm.nv))
    v0[0, -4:] = 1.5
    q0, pl0 = _init_rod_plastic(mjm, q0, v0, perturb_qpos=0.0)
    # Adjacent edge twist angles 90 deg apart make w1_s^2 - w2_s^2 opposite-sign across each hinge.
    q0[0, -4:] = [0.0, 1.57, 0.0, 1.57]
    v0[0, -4:] = 1.5
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    rollout = _RodRollout(
      mjm, mjd, m, d, nstep=1, params=("flex_bending", "flex_damping"), perturb=False, plastic=pl0, loss_plastic=True
    )
    rollout.backward()
    self._check_inputs(rollout)
    self._check_plastic_in(rollout)
    self._check_params(rollout)

    ad_b = rollout.grad_param("flex_bending")
    base_b = rollout.mjc.flex_bending.copy()
    eps = 1e-6

    def _loss_dk(idx, val):
      rollout.mjc.flex_bending[:] = base_b
      rollout.mjc.flex_bending[idx] = val
      return rollout.loss(0)

    nhinge = int(base_b[0])
    for h in range(nhinge):
      idx = 1 + ROD_HINGE_SIZE * h + 5
      self.assertEqual(base_b[idx], 0.0)
      fd_p = (-3.0 * _loss_dk(idx, 0.0) + 4.0 * _loss_dk(idx, eps) - _loss_dk(idx, 2.0 * eps)) / (2.0 * eps)
      self.assertGreater(abs(fd_p), 1.0)
      self.assertLess(abs(ad_b[idx] - fd_p) / abs(fd_p), _REL_TOL)
    rollout.mjc.flex_bending[:] = base_b

  def test_1d_zero_dk_curved_orthogonal_right_hand(self):
    """Planar curved circular rod bent orthogonally (om0 . omega_s == 0, dk == 0) matches D_+."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="Newton" iterations="200" tolerance="1e-10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="rod" type="direct" dim="1" radius="0.01" mass="0.2"
                    point="0 0 1  0.1 0 1  0.195 0.03 1  0.28 0.08 1  0.35 0.15 1"
                    element="0 1  1 2  2 3  3 4">
            <elasticity young="2e5" poisson="0.3" damping="0.015"/><contact selfcollide="none"/><pin id="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=1,
    )
    # Rest curve lies in X-Y (om0 = (0, w2_0)); bend purely in X-Z (y = 0, theta = 0) so w2_s = 0.
    pts_rest = np.array([[0.1, 0.0, 1.0], [0.195, 0.03, 1.0], [0.28, 0.08, 1.0], [0.35, 0.15, 1.0]])
    pts_xz = np.array([[0.1, 0.0, 1.0], [0.195, 0.0, 1.03], [0.28, 0.0, 1.08], [0.35, 0.0, 1.15]])
    q0 = mjm.qpos0[None].copy()
    q0[0, 0:12] = (pts_xz - pts_rest).ravel()
    q0[0, 12:16] = 0.0
    rng = np.random.default_rng(7)
    v0 = np.zeros((1, mjm.nv))
    v0[0, 0:12] = 0.2 * rng.standard_normal(12)
    v0[0, 12:16] = [1.5, -1.2, 1.8, -1.4]
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    rollout = _RodRollout(
      mjm, mjd, m, d, nstep=1, params=("flex_bending", "flex_damping"), perturb=False, plastic=np.zeros((1, mjm.nplastic))
    )
    rollout.backward()
    om0 = rollout.d[1].flex_rodhinge_om0.numpy()[0]
    np.testing.assert_array_equal(om0[:, 0], 0.0)
    self.assertTrue(np.all(om0[:, 1] > 0.1))

    # Smooth state DOFs (X-Z vertex positions and all velocities) match central C FD.
    xz_mask = np.zeros(mjm.nq, dtype=bool)
    xz_mask[[0, 2, 3, 5, 6, 8, 9, 11]] = True
    dq = rollout.d[0].qpos.grad.numpy()[0].astype(np.float64)
    dv = rollout.d[0].qvel.grad.numpy()[0].astype(np.float64)
    self._assert_grad("orth_qpos_xz", dq[xz_mask], rollout.fd_input("qpos", 0, mask=xz_mask)[xz_mask])
    self._assert_grad("orth_qvel", dv, rollout.fd_input("qvel", 0))
    # Tip vertex Y DOF only touches hinge 2; negative Y steps stay on the ktheta == 0 branch.
    eps_y = 1e-7
    q_base = rollout.inputs["qpos"][0].copy()
    q_m1, q_m2 = q_base.copy(), q_base.copy()
    q_m1[10] -= eps_y
    q_m2[10] -= 2.0 * eps_y
    fd_y_m = (3.0 * rollout.loss(0) - 4.0 * rollout.loss(0, qpos=q_m1) + rollout.loss(0, qpos=q_m2)) / (2.0 * eps_y)
    self.assertLess(abs(dq[10] - fd_y_m) / abs(fd_y_m), _REL_TOL)

    # Smooth parameters (flex_damping, k1 slot 4, kt slot 8) match central C FD; metadata slots 0.
    self._assert_grad("orth_damping", rollout.grad_param("flex_damping"), rollout.fd_param("flex_damping", 1e-7))
    param_mask, zero_mask = _differentiable_bending(rollout.mjc, rollout.m)
    nhinge = int(rollout.mjc.flex_bending[0])
    for h in range(nhinge):
      param_mask[1 + ROD_HINGE_SIZE * h + 5] = False  # dk == 0 sits on the om0 . omega_s == 0 kink
    ad_b = rollout.grad_param("flex_bending")
    np.testing.assert_array_equal(ad_b[zero_mask], 0.0)
    self._assert_grad("orth_k1_kt", ad_b[param_mask], rollout.fd_param("flex_bending", mask=param_mask)[param_mask])

    # Per-hinge slot 5 (dk == 0) matches right-hand 2nd-order C FD D_+.
    base_b = rollout.mjc.flex_bending.copy()
    eps = 1e-6

    def _loss_dk(idx, val):
      rollout.mjc.flex_bending[:] = base_b
      rollout.mjc.flex_bending[idx] = val
      return rollout.loss(0)

    for h in range(nhinge):
      idx = 1 + ROD_HINGE_SIZE * h + 5
      self.assertEqual(base_b[idx], 0.0)
      fd_p = (-3.0 * _loss_dk(idx, 0.0) + 4.0 * _loss_dk(idx, eps) - _loss_dk(idx, 2.0 * eps)) / (2.0 * eps)
      self.assertGreater(abs(fd_p), 0.1)
      self.assertLess(abs(ad_b[idx] - fd_p) / abs(fd_p), _REL_TOL)
    rollout.mjc.flex_bending[:] = base_b

  def test_1d_curved_box_orthogonal_smooth(self):
    """Planar curved box rod bent orthogonally (p1 == -p2, dk != 0) is smooth and matches C FD."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="Newton" iterations="200" tolerance="1e-10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="rod" type="direct" dim="1" mass="0.2"
                    point="0 0 1  0.1 0 1  0.195 0.03 1  0.28 0.08 1  0.35 0.15 1"
                    element="0 1  1 2  2 3  3 4">
            <elasticity young="2e6" poisson="0.3" damping="0.015" section="box" sectionsize="0.011 0.010"/>
            <contact selfcollide="none"/><pin id="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=1,
    )
    # Rest curve lies in X-Y (om0 = (0, w2_0)); bend purely in X-Z (y = 0, theta = 0) so w2_s = 0.
    pts_rest = np.array([[0.1, 0.0, 1.0], [0.195, 0.03, 1.0], [0.28, 0.08, 1.0], [0.35, 0.15, 1.0]])
    pts_xz = np.array([[0.1, 0.0, 1.0], [0.195, 0.0, 1.03], [0.28, 0.0, 1.08], [0.35, 0.0, 1.15]])
    q0 = mjm.qpos0[None].copy()
    q0[0, 0:12] = (pts_xz - pts_rest).ravel()
    q0[0, 12:16] = 0.0
    rng = np.random.default_rng(7)
    v0 = np.zeros((1, mjm.nv))
    v0[0, 0:12] = 0.2 * rng.standard_normal(12)
    v0[0, 12:16] = [4.0, -3.5, 4.5, -3.8]
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    rollout = _RodRollout(
      mjm, mjd, m, d, nstep=1, params=("flex_bending", "flex_damping"), perturb=False, plastic=np.zeros((1, mjm.nplastic))
    )
    rollout.backward()
    om0 = rollout.d[1].flex_rodhinge_om0.numpy()[0]
    np.testing.assert_array_equal(om0[:, 0], 0.0)
    self.assertTrue(np.all(om0[:, 1] > 0.1))
    self.assertTrue(np.all(rollout.d[1].flex_rodedge_ktheta.numpy()[0] > 0.0))
    self._check_inputs(rollout)
    self._check_params(rollout)

  def test_1d_tiny_dk_near_zero(self):
    """Tiny |dk| <= ulp(k1) of both signs preserves the dk term in ktheta on CPU and GPU."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG" iterations="200" tolerance="1e-10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="rod" type="direct" dim="1" radius="0.008" mass="0.1"
                    point="0 0 1  0.1 0 1  0.2 0 1  0.3 0 1" element="0 1  1 2  2 3">
            <elasticity young="1e5" poisson="0.3" damping="0.02"/><contact selfcollide="none"/><pin id="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=1,
    )
    rng = np.random.default_rng(51)
    q0 = mjm.qpos0[None].copy()
    v0 = 0.25 * rng.standard_normal((1, mjm.nv))
    for j in range(mjm.njnt):
      scale = 0.02 if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else 0.4
      q0[0, mjm.jnt_qposadr[j]] += scale * rng.standard_normal()
    q0, pl0 = _init_rod_plastic(mjm, q0, v0, perturb_qpos=0.0)
    for j in range(mjm.njnt):
      scale = 0.01 if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else 0.2
      q0[0, mjm.jnt_qposadr[j]] += scale * rng.standard_normal()

    dk_idx = 1 + 5  # hinge 0 dk slot
    k1 = float(m.flex_bending.numpy()[1 + 4])
    ulp = float(np.spacing(np.float32(k1)))
    self.assertLess(5e-11, ulp)

    # Precompute C one-sided D_+ and D_- slopes at dk == 0 (valid across |dk| <= 1e-10).
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    ref_r = _RodRollout(mjm, mjd, m, d, nstep=1, params=("flex_bending",), perturb=False, plastic=pl0)
    base_b = ref_r.mjc.flex_bending.copy()
    eps = 1e-7

    def _loss_dk(val):
      ref_r.mjc.flex_bending[:] = base_b
      ref_r.mjc.flex_bending[dk_idx] = val
      return ref_r.loss(0)

    l0 = _loss_dk(0.0)
    c_dp = (_loss_dk(eps) - l0) / eps
    c_dm = (l0 - _loss_dk(-eps)) / eps
    ref_r.mjc.flex_bending[:] = base_b
    self.assertGreater(abs(c_dp - c_dm) / abs(c_dp), 0.05)

    for dk_val in (-5e-11, 5e-11, 8.281e-11, 1e-10):
      with self.subTest(dk=dk_val):
        _edit_bending(m, dk_idx, float(np.float32(dk_val)))
        d.qpos.assign(q0.astype(np.float32))
        d.qvel.assign(v0.astype(np.float32))
        r = _RodRollout(mjm, mjd, m, d, nstep=1, params=("flex_bending",), perturb=False, plastic=pl0)
        r.backward()
        g_dk = float(r.grad_param("flex_bending")[dk_idx])
        c_ref = c_dp if dk_val > 0.0 else c_dm
        self.assertLess(abs(g_dk - c_ref) / abs(c_ref), _REL_TOL)
        self._check_inputs(r)

  def test_1d_plasticless_anisotropic_chain(self):
    """Plastic-less anisotropic DER chain (flex_plasticadr == -1) keeps director VJP."""
    spec = mujoco.MjSpec.from_string(
      """
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="Newton"><flag contact="disable"/></option>
        <worldbody>
          <body name="b0" pos="0 0 1"/>
          <body name="b1" pos="0.1 0.02 1.03">
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
          <body name="b2" pos="0.2 -0.01 1.08">
            <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="rod" dim="1" body="b0 b1 b2" vertex="0 0 0  0 0 0  0 0 0" element="0 1  1 2" radius="0.01">
            <elasticity young="1e5" poisson="0.3" damping="0.02"/><contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    mjm = spec.compile()
    mjm.flex_bending[1 + 5] = 0.2
    mjd = mujoco.MjData(mjm)
    rng = np.random.default_rng(211)
    mjd.qpos[:] = mjm.qpos0 + 0.015 * rng.standard_normal(mjm.nq)
    mjd.qvel[:] = 0.2 * rng.standard_normal(mjm.nv)
    m = mjw.put_model(mjm)
    self.assertEqual(m.nplastic, 0)
    self.assertTrue(bool(m.flex_rod_is_chain.numpy()[0]))
    d = mjw.put_data(mjm, mjd, nworld=1, nvmax=mjm.nv)
    rollout = _RodRollout(mjm, mjd, m, d, nstep=1, params=("flex_bending", "flex_damping"), perturb=False)
    rollout.backward()
    self._check_inputs(rollout)
    self._check_params(rollout)

  @parameterized.parameters("CG", "NEWTON")
  def test_1d_antipodal_plastic_no_nan(self, solver):
    """Near-antipodal stored plastic tangent produces finite gradients on GPU and CPU."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" iterations="200" tolerance="1e-10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="rod" type="direct" dim="1" radius="0.008" mass="0.1"
                    point="0.1000 0.0000 1.0000  0.0765 0.0644 1.0600  0.0170 0.0985 1.1200
                           -0.0505 0.0863 1.1800  -0.0942 0.0335 1.2400"
                    element="0 1  1 2  2 3  3 4">
            <elasticity young="1e5" poisson="0.3" damping="0.02" section="box" sectionsize="0.02 0.008"/>
            <contact selfcollide="none"/><pin id="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      overrides={"opt.solver": solver},
      nworld=1,
    )
    rng = np.random.default_rng(9)
    q0 = mjm.qpos0 + 0.02 * rng.standard_normal(mjm.nq)
    v0 = 0.2 * rng.standard_normal(mjm.nv)
    md_init = mujoco.MjData(mjm)
    md_init.qpos[:] = q0
    md_init.qvel[:] = v0
    mujoco.mj_step(mjm, md_init)
    pl0 = md_init.plastic.copy()[None]
    # Flip edge 1's stored tangent so 1 + dot(t_s, t_e) sits on the CUDA FMA rounding threshold.
    pl0[0, 6:9] = -pl0[0, 6:9]
    d.qpos.assign(q0[None].astype(np.float32))
    d.qvel.assign(v0[None].astype(np.float32))
    rollout = _RodRollout(
      mjm, mjd, m, d, nstep=1, params=("flex_bending", "flex_damping"), perturb=False, plastic=pl0, loss_plastic=True
    )
    rollout.backward()
    self.assertTrue(np.isfinite(rollout.d[-1].qpos.numpy()).all())
    self.assertTrue(np.isfinite(rollout.d[-1].plastic.numpy()).all())
    for arr in (
      rollout.d[0].qpos.grad.numpy(),
      rollout.d[0].qvel.grad.numpy(),
      rollout.d[0].plastic.grad.numpy(),
      m.flex_bending.grad.numpy(),
      m.flex_damping.grad.numpy(),
    ):
      self.assertTrue(np.isfinite(arr).all())

  def test_1d_pair_zero_stiffness_subdiff(self):
    """Hinge-pair with w0=w1=tc=ts=0 matches D_+ for w0/w1 and Clarke midpoint for tc/ts."""
    mjm, mjd, m, d = test_data.fixture(xml=_RING_XML, qpos_noise=0.015, qvel_noise=0.2, nworld=1)
    bend = m.flex_bending.numpy().copy()
    for slot in (4, 5, 8, 9):
      bend[1 + slot] = 0.0
    m.flex_bending.assign(bend)
    rollout = _RodRollout(mjm, mjd, m, d, nstep=1, params=("flex_bending",), perturb=False)
    rollout.backward()
    ad = rollout.grad_param("flex_bending")
    base = rollout.mjc.flex_bending.copy()
    eps = 1e-6

    def _loss_slot(idx, val):
      rollout.mjc.flex_bending[:] = base
      rollout.mjc.flex_bending[idx] = val
      return rollout.loss(0)

    for slot in (4, 5):
      idx = 1 + slot
      fd_p = (-3.0 * _loss_slot(idx, 0.0) + 4.0 * _loss_slot(idx, eps) - _loss_slot(idx, 2.0 * eps)) / (2.0 * eps)
      self.assertGreater(abs(fd_p), 1e-3)
      self.assertLess(abs(ad[idx] - fd_p) / abs(fd_p), _REL_TOL)
    for slot in (8, 9):
      idx = 1 + slot
      fd_p = (_loss_slot(idx, eps) - _loss_slot(idx, 0.0)) / eps
      fd_m = (_loss_slot(idx, 0.0) - _loss_slot(idx, -eps)) / eps
      mid = 0.5 * (fd_p + fd_m)
      self.assertGreater(abs(mid), 1e-3)
      self.assertLess(abs(ad[idx] - mid) / abs(mid), _REL_TOL)
    rollout.mjc.flex_bending[:] = base

  def test_1d_mode4_and_multiturn_unwrap(self):
    """Covers Mode 4 orthogonals forward replay (root vertex masked) and multi-turn 2*pi unwrap."""
    # Subtest 1: Mode 4 (orthogonals fallback when root edge is antipodal to qpos0 reference).
    with self.subTest(case="mode4_orthogonals"):
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
          <worldbody>
            <flexcomp name="rod" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" pos="0 0 1" radius="0.008" dim="1"
                      mass="0.1">
              <elasticity young="1e5" poisson="0.3" damping="0.02" section="box" sectionsize="0.02 0.008"/>
              <contact selfcollide="none"/><pin id="0"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        nworld=1,
      )
      rng = np.random.default_rng(241)
      # Reflect moving vertices across x=0 so edge 0 is exact (-1, 0, 0) = -t0_ref (Mode 4 in
      # both float32 and float64) while vertices 2..4 bend smoothly in 3D with no folded hinge.
      q0 = mjm.qpos0[None].copy()
      for k in range(1, 5):
        q0[0, 3 * (k - 1)] -= 0.2 * k
      q0[0, 3:] += 0.015 * rng.standard_normal(mjm.nq - 3)
      v0 = 0.2 * rng.standard_normal((1, mjm.nv))
      d.qpos.assign(q0.astype(np.float32))
      d.qvel.assign(v0.astype(np.float32))
      r = _RodRollout(
        mjm, mjd, m, d, nstep=1, params=("flex_damping",), perturb=False, plastic=np.zeros((1, mjm.nplastic)), loss_plastic=True
      )
      r.backward()
      q_mask = np.ones(mjm.nq, dtype=bool)
      q_mask[0:3] = False  # antipodal root edge vertex sits on Mode 3 -> Mode 4 boundary
      self._assert_grad("mode4_qpos", r.d[0].qpos.grad.numpy()[0, q_mask], r.fd_input("qpos", 0, mask=q_mask)[q_mask])
      self._assert_grad("mode4_qvel", r.d[0].qvel.grad.numpy()[0], r.fd_input("qvel", 0))
      self._assert_grad("mode4_damp", r.grad_param("flex_damping"), r.fd_param("flex_damping"))

    # Subtest 2: multi-turn 2*pi dpsi unwrapping (shift != 0).
    with self.subTest(case="multiturn_unwrap"):
      mjm, mjd, m, d = test_data.fixture(xml=_BOX_CHAIN_XML, overrides={"opt.solver": "CG"}, nworld=1)
      rng = np.random.default_rng(251)
      q0 = mjm.qpos0[None] + 0.015 * rng.standard_normal((1, mjm.nq))
      v0 = 0.2 * rng.standard_normal((1, mjm.nv))
      q0, pl0 = _init_rod_plastic(mjm, q0, v0)
      nedge = int(m.flex_rod_edgenum.numpy()[0])
      pl0[:, 6 * nedge :] += 4.0 * np.pi
      d.qpos.assign(q0.astype(np.float32))
      d.qvel.assign(v0.astype(np.float32))
      r = _RodRollout(
        mjm, mjd, m, d, nstep=2, params=("flex_bending", "flex_damping"), perturb=False, plastic=pl0, loss_plastic=True
      )
      r.backward()
      self.assertGreater(float(np.min(r.d[-1].plastic.numpy()[0, 6 * nedge :])), 3.0 * np.pi)
      self._check_inputs(r)
      self._check_plastic_in(r)
      self._check_params(r)

  def test_1d_adj_orthogonals_u(self):
    """Direct FD check of _adj_orthogonals_u and _orthogonals_diff on both |a[1]| branches."""
    rng = np.random.default_rng(313)
    raw = np.array(
      [
        [0.7, 0.2, -0.6],
        [-0.8, -0.3, 0.5],
        [-1.0, 0.0, 0.0],
        [0.3, 0.85, -0.4],
        [-0.4, -0.8, 0.45],
      ],
      dtype=np.float64,
    )
    vecs = (raw / np.linalg.norm(raw, axis=1, keepdims=True)).astype(np.float32)
    ubars = rng.standard_normal(vecs.shape).astype(np.float32)
    cbars = rng.standard_normal(vecs.shape).astype(np.float32)

    u_out = wp.zeros(len(vecs), dtype=wp.vec3)
    a_bar_out = wp.zeros(len(vecs), dtype=wp.vec3)
    wp.launch(
      _orthogonals_vjp_kernel,
      dim=len(vecs),
      inputs=[wp.array(vecs, dtype=wp.vec3), wp.array(ubars, dtype=wp.vec3)],
      outputs=[u_out, a_bar_out],
    )
    u_np = u_out.numpy().astype(np.float64)
    a_bar_np = a_bar_out.numpy().astype(np.float64)

    a_ad = wp.array(vecs, dtype=wp.vec3, requires_grad=True)
    b_ad_out = wp.zeros(len(vecs), dtype=wp.vec3)
    c_ad_out = wp.zeros(len(vecs), dtype=wp.vec3)
    phi_ad = wp.zeros(len(vecs), dtype=float, requires_grad=True)
    with wp.Tape() as tape:
      wp.launch(
        _orthogonals_diff_test_kernel,
        dim=len(vecs),
        inputs=[a_ad, wp.array(ubars, dtype=wp.vec3), wp.array(cbars, dtype=wp.vec3)],
        outputs=[b_ad_out, c_ad_out, phi_ad],
      )
    phi_ad.grad.fill_(1.0)
    tape.backward()
    b_ad_np = b_ad_out.numpy().astype(np.float64)
    c_ad_np = c_ad_out.numpy().astype(np.float64)
    a_ad_grad = a_ad.grad.numpy().astype(np.float64)

    def _orth_bc(a):
      ref = np.array([0.0, 1.0, 0.0]) if (-0.5 < a[1] < 0.5) else np.array([0.0, 0.0, 1.0])
      b = ref - a * np.dot(a, ref)
      b = b / np.linalg.norm(b)
      return b, np.cross(a, b)

    for i, (av, ub, cb) in enumerate(zip(vecs.astype(np.float64), ubars.astype(np.float64), cbars.astype(np.float64))):
      b_ref, c_ref = _orth_bc(av)
      np.testing.assert_allclose(u_np[i], b_ref, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(b_ad_np[i], b_ref, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(c_ad_np[i], c_ref, rtol=1e-6, atol=1e-6)
      fd_u = _central(lambda x: float(np.dot(ub, _orth_bc(x)[0])), av, np.full(3, 1e-7))
      self.assertGreater(float(np.linalg.norm(fd_u)), 1e-2)
      self._assert_grad(f"adj_orthogonals_u[{i}]", a_bar_np[i], fd_u)
      fd_bc = _central(lambda x: float(np.dot(ub, _orth_bc(x)[0]) + np.dot(cb, _orth_bc(x)[1])), av, np.full(3, 1e-7))
      self._assert_grad(f"orthogonals_diff[{i}]", a_ad_grad[i], fd_bc)

  def test_1d_rod_ktheta_diff(self):
    """Direct value and reverse-mode FD check of _rod_ktheta_diff across every branch."""
    # Rows: (label, k1, dk, w1_s, w2_s, w1_0, w2_0, is_kink).
    cases = [
      ("gen_pos_dk_pos", 0.007854, 0.0031, 0.7, 0.4, 0.3, 0.5, False),
      ("gen_pos_dk_neg", 0.007854, -0.0021, 0.5, 0.8, 0.6, 0.4, False),
      ("gen_neg_dk_pos", 0.007854, 0.0015, -0.5, -0.6, 0.4, 0.5, False),
      ("gen_neg_dk_neg", 0.007854, -0.0031, 0.8, 0.2, -0.3, 0.2, False),
      ("dk0_straight_pos", 0.007854, 0.0, 0.7, 0.3, 0.0, 0.0, True),
      ("dk0_straight_neg", 0.007854, 0.0, 0.3, 0.7, 0.0, 0.0, True),
      ("dk0_axis_pos", 0.007854, 0.0, 0.65, 0.0, 0.0, 0.3083, True),
      ("dk0_axis_neg", 0.007854, 0.0, 0.0, 0.65, 0.3083, 0.0, True),
      ("dk0_nonaxis_pos", 0.007854, 0.0, -0.7, 0.3, 0.3, 0.7, True),
      ("dk0_nonaxis_neg", 0.007854, 0.0, 0.3, -0.7, 0.7, 0.3, True),
      ("dk0_dot_pos", 0.007854, 0.0, 0.6, 0.5, 0.4, 0.3, False),
      ("dk0_dot_neg", 0.007854, 0.0, -0.6, -0.5, 0.4, 0.3, False),
      ("tiny_str_pos_act", 0.0016085, 1e-12, 0.7, 0.3, 0.0, 0.0, False),
      ("tiny_str_neg_act", 0.0016085, -1e-12, 0.3, 0.7, 0.0, 0.0, False),
      ("tiny_str_pos_inact", 0.0016085, 5e-11, 0.3, 0.7, 0.0, 0.0, False),
      ("tiny_str_neg_inact", 0.0016085, -5e-11, 0.7, 0.3, 0.0, 0.0, False),
      ("orth_box_pos", 0.007854, 0.003, 0.65, 0.0, 0.0, 0.3083, False),
      ("orth_box_neg", 0.007854, -0.003, 0.0, 0.65, 0.3083, 0.0, False),
      ("orth_nonaxis_pos_1e9", 0.007854, 1e-9, -0.7, 0.3, 0.3, 0.7, False),
      ("orth_nonaxis_neg_1e9", 0.007854, -1e-9, 0.3, -0.7, 0.7, 0.3, False),
      ("orth_axis_pos_1e12", 0.007854, 1e-12, 0.65, 0.0, 0.0, 0.3083, False),
      ("orth_axis_neg_1e12", 0.007854, -1e-12, 0.65, 0.0, 0.0, 0.3083, False),
    ]
    n = len(cases)
    k1_arr = wp.array([c[1] for c in cases], dtype=float, requires_grad=True)
    dk_arr = wp.array([c[2] for c in cases], dtype=float, requires_grad=True)
    w1s_arr = wp.array([c[3] for c in cases], dtype=float, requires_grad=True)
    w2s_arr = wp.array([c[4] for c in cases], dtype=float, requires_grad=True)
    w10_arr = wp.array([c[5] for c in cases], dtype=float, requires_grad=True)
    w20_arr = wp.array([c[6] for c in cases], dtype=float, requires_grad=True)
    kth_out = wp.zeros(n, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
      wp.launch(_rod_ktheta_test_kernel, dim=n, inputs=[k1_arr, dk_arr, w1s_arr, w2s_arr, w10_arr, w20_arr], outputs=[kth_out])
    kth_out.grad.fill_(1.0)
    tape.backward()

    val_np = kth_out.numpy().astype(np.float64)
    grads = (
      k1_arr.grad.numpy().astype(np.float64),
      dk_arr.grad.numpy().astype(np.float64),
      w1s_arr.grad.numpy().astype(np.float64),
      w2s_arr.grad.numpy().astype(np.float64),
      w10_arr.grad.numpy().astype(np.float64),
      w20_arr.grad.numpy().astype(np.float64),
    )

    def _fwd64(k1, dk, w1_s, w2_s, w1_0, w2_0):
      dw1, dw2 = w1_s - w1_0, w2_s - w2_0
      return max(0.0, k1 * (w2_s * w2_s - dw1 * w1_s) + (k1 + dk) * (w1_s * w1_s - dw2 * w2_s))

    for i, (label, *_, is_kink) in enumerate(cases):
      # Use exact float32 inputs promoted to float64 so p1 == -p2 matches device inputs.
      args = [float(a.numpy()[i]) for a in (k1_arr, dk_arr, w1s_arr, w2s_arr, w10_arr, w20_arr)]
      k1, dk, w1s, w2s, w10, w20 = args
      ref_val = _fwd64(*args)
      with self.subTest(case=label):
        self.assertAlmostEqual(val_np[i], ref_val, delta=1e-5 * abs(ref_val) + 1e-8)
        if is_kink:
          eps_p = 1e-8
          ref_dk = (_fwd64(k1, eps_p, w1s, w2s, w10, w20) - ref_val) / eps_p
          self.assertAlmostEqual(grads[1][i], ref_dk, delta=1e-4 * abs(ref_dk) + 1e-7)
          for idx_arg in (0, 2, 3, 4, 5):
            self.assertEqual(grads[idx_arg][i], 0.0)
        else:
          # Step strictly inside the smooth half-space around in_val != 0.
          in64 = k1 * (w10 * w1s + w20 * w2s) + dk * (w1s * w1s - (w2s - w20) * w2s)
          margin = 0.1 * abs(in64)
          scales = (
            abs(w10 * w1s + w20 * w2s),
            abs(w1s * w1s - (w2s - w20) * w2s),
            abs(k1 * w10 + 2.0 * dk * w1s),
            abs(k1 * w20 + dk * (w20 - 2.0 * w2s)),
            abs(k1 * w1s),
            abs((k1 + dk) * w2s),
          )
          for idx_arg, scale in enumerate(scales):
            step = min(1e-7, margin / max(scale, 1e-12))
            args_p, args_m = list(args), list(args)
            args_p[idx_arg] += step
            args_m[idx_arg] -= step
            fd = (_fwd64(*args_p) - _fwd64(*args_m)) / (2.0 * step)
            self.assertAlmostEqual(grads[idx_arg][i], fd, delta=1e-4 * abs(fd) + 1e-7)

  def test_1d_rod_hinge_weights_diff(self):
    """Direct value and reverse-mode FD check of _rod_hinge_weights_diff across all branches."""
    rng = np.random.default_rng(401)
    # Rows: (label, kb, k, kb0, kind) covering all branches, tiny kb0, and near-MJ_MINVAL scale.
    cases = [
      ("kb0_0_straight", [0.0, 0.0, 0.0], 1.7, 0.0, "zero_kb0"),
      ("kb0_0_bent", [0.4, -0.3, 0.5], 1.7, 0.0, "zero_kb0"),
      ("kb_0_curved", [0.0, 0.0, 0.0], 1.3, 0.6, "zero_kb"),
      ("kb_0_tiny_kb0", [0.0, 0.0, 0.0], 1.3, 1e-35, "zero_kb"),
      ("clamped_both", [0.0008, -0.0006, 0.0005], 1.4, 1.0, "smooth"),
      ("clamped_tang_only", [0.15, -0.10, 0.12], 1.4, 1.0, "smooth"),
      ("active_ordinary", [0.55, -0.35, 0.42], 1.6, 0.3, "smooth"),
      ("small_kb0_1e4", [0.4, -0.3, 0.35], 1.5, 1e-4, "tiny_kb0"),
      ("small_kb0_1e8", [0.4, -0.3, 0.35], 1.5, 1e-8, "tiny_kb0"),
      ("small_kb0_1e12", [0.4, -0.3, 0.35], 1.5, 1e-12, "tiny_kb0"),
      ("small_kb0_1e15", [0.4, -0.3, 0.35], 1.5, 1e-15, "tiny_kb0"),
      ("small_kb0_1e18", [0.4, -0.3, 0.35], 1.5, 1e-18, "tiny_kb0"),
      ("small_kb0_1e20", [0.4, -0.3, 0.35], 1.5, 1e-20, "tiny_kb0"),
      ("small_kb0_1e21", [0.4, -0.3, 0.35], 1.5, 1e-21, "tiny_kb0"),
      ("sub_minval_1e16", [0.0, 1e-16, 0.0], 1.5, 1e-18, "sub_minval"),
      ("sub_minval_3d_1e20", [3e-20, -4e-20, 5e-20], 1.5, 1e-22, "sub_minval"),
      ("minval_kb0_0_scale1e18", [0.0, 0.0, 2e-15], 1.5, 0.0, "minval_scale"),
      ("minval_kb0_pos_scale1e18", [0.0, 0.0, 2e-15], 1.5, 0.5, "minval_scale"),
    ]
    n = len(cases)
    kb_np = np.array([c[1] for c in cases], dtype=np.float32)
    k_np = np.array([c[2] for c in cases], dtype=np.float32)
    kb0_np = np.array([c[3] for c in cases], dtype=np.float32)
    wg_np = rng.standard_normal((n, 3)).astype(np.float32)
    wwk_np = rng.standard_normal((n, 3, 3)).astype(np.float32)
    wwd_np = rng.standard_normal((n, 3, 3)).astype(np.float32)
    for i, c in enumerate(cases):
      if c[4] == "minval_scale":
        wg_np[i] *= 1e18
        wwk_np[i] *= 1e18
        wwd_np[i] *= 1e18

    kb_arr = wp.array(kb_np, dtype=wp.vec3, requires_grad=True)
    k_arr = wp.array(k_np, dtype=float, requires_grad=True)
    kb0_arr = wp.array(kb0_np, dtype=float, requires_grad=True)
    g_out = wp.zeros(n, dtype=wp.vec3)
    wk_out = wp.zeros(n, dtype=wp.mat33)
    wd_out = wp.zeros(n, dtype=wp.mat33)
    phi_out = wp.zeros(n, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
      wp.launch(
        _rod_hinge_weights_test_kernel,
        dim=n,
        inputs=[
          kb_arr,
          k_arr,
          kb0_arr,
          wp.array(wg_np, dtype=wp.vec3),
          wp.array(wwk_np, dtype=wp.mat33),
          wp.array(wwd_np, dtype=wp.mat33),
        ],
        outputs=[g_out, wk_out, wd_out, phi_out],
      )
    phi_out.grad.fill_(1.0)
    tape.backward()

    g_ad = g_out.numpy().astype(np.float64)
    wk_ad = wk_out.numpy().astype(np.float64)
    wd_ad = wd_out.numpy().astype(np.float64)
    dkb_ad = kb_arr.grad.numpy().astype(np.float64)
    dk_ad = k_arr.grad.numpy().astype(np.float64)
    dkb0_ad = kb0_arr.grad.numpy().astype(np.float64)

    e = float(flex_rod._ROD_SMOOTH)
    gam = float((1.0 + e * e) ** 0.5)

    def _ref64(kb, k, kb0, frozen_zero_r=False):
      r = 0.0 if frozen_zero_r else float(np.linalg.norm(kb))
      I3 = np.eye(3)
      has_r = (not frozen_zero_r) and (r * r >= MJ_MINVAL * MJ_MINVAL)
      nn = np.outer(kb / r, kb / r) if has_r else np.zeros((3, 3))
      Wd = 2.0 * k * (nn if has_r else I3)
      if kb0 == 0.0:
        return 2.0 * k * kb, 2.0 * k * I3, Wd
      if r == 0.0:
        return 2.0 * k * (1.0 - gam / e) * kb, np.zeros((3, 3)), Wd
      rs = float(np.hypot(r, e * kb0))
      s = 1.0 - gam * kb0 / rs
      g = 2.0 * k * s * kb
      Wk = np.zeros((3, 3))
      if has_r:
        u = (e * kb0) / rs
        tang = max(0.0, s)
        rad = max(0.0, 1.0 - (gam / e) * (u**3))
        Wk = 2.0 * k * (tang * (I3 - nn) + rad * nn)
      return g, Wk, Wd

    for i, (label, _, _, _, kind) in enumerate(cases):
      kb64 = kb_np[i].astype(np.float64)
      k64 = float(k_np[i])
      kb064 = float(kb0_np[i])
      wg64 = wg_np[i].astype(np.float64)
      wwk64 = wwk_np[i].astype(np.float64)
      wwd64 = wwd_np[i].astype(np.float64)

      def _phi64(kbv, kv, kb0v, frozen_zero_r=False):
        gv, wkv, wdv = _ref64(kbv, kv, kb0v, frozen_zero_r=frozen_zero_r)
        return float(np.dot(wg64, gv) + np.sum(wwk64 * wkv) + np.sum(wwd64 * wdv))

      def _dphi64(args_p, args_m, frozen_zero_r=False):
        gp, wkp, wdp = _ref64(*args_p, frozen_zero_r=frozen_zero_r)
        gm, wkm, wdm = _ref64(*args_m, frozen_zero_r=frozen_zero_r)
        return float(np.dot(wg64, gp - gm) + np.sum(wwk64 * (wkp - wkm)) + np.sum(wwd64 * (wdp - wdm)))

      with self.subTest(case=label):
        if kind == "minval_scale":
          self.assertTrue(np.isfinite(dkb_ad[i]).all())
          self.assertTrue(np.isfinite(dk_ad[i]))
          self.assertTrue(np.isfinite(dkb0_ad[i]))
          continue
        g_ref, wk_ref, wd_ref = _ref64(kb64, k64, kb064)
        g_atol = 0.0 if kind == "sub_minval" else 1e-7
        np.testing.assert_allclose(g_ad[i], g_ref, rtol=1e-5, atol=g_atol)
        np.testing.assert_allclose(wk_ad[i], wk_ref, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(wd_ad[i], wd_ref, rtol=1e-5, atol=1e-7)

        frozen_r = kind == "zero_kb" or (kind == "zero_kb0" and float(np.linalg.norm(kb64)) == 0.0)
        kb_step = 1e-4 * float(np.linalg.norm(kb64)) if kind == "sub_minval" else 1e-7
        fd_kb = np.zeros(3)
        for j in range(3):
          dp = np.zeros(3)
          dp[j] = kb_step
          fd_kb[j] = _dphi64((kb64 + dp, k64, kb064), (kb64 - dp, k64, kb064), frozen_zero_r=frozen_r) / (2.0 * kb_step)
        self._assert_grad(f"{label}_kb", dkb_ad[i], fd_kb)
        fd_k = _dphi64((kb64, k64 + 1e-6, kb064), (kb64, k64 - 1e-6, kb064), frozen_zero_r=frozen_r) / 2e-6
        self.assertAlmostEqual(dk_ad[i], fd_k, delta=1e-4 * abs(fd_k) + 1e-7)

        if kind in ("zero_kb0", "zero_kb"):
          self.assertEqual(dkb0_ad[i], 0.0)
        elif kind == "tiny_kb0":
          eps = 1e-7
          fd_kb0 = (
            -3.0 * _phi64(kb64, k64, kb064) + 4.0 * _phi64(kb64, k64, kb064 + eps) - _phi64(kb64, k64, kb064 + 2.0 * eps)
          ) / (2.0 * eps)
          self.assertGreater(abs(fd_kb0), 1e-2)
          self.assertAlmostEqual(dkb0_ad[i], fd_kb0, delta=1e-4 * abs(fd_kb0) + 1e-7)
        else:
          eps = min(1e-7, 1e-4 * kb064)
          fd_kb0 = _dphi64((kb64, k64, kb064 + eps), (kb64, k64, kb064 - eps)) / (2.0 * eps)
          self.assertAlmostEqual(dkb0_ad[i], fd_kb0, delta=1e-4 * abs(fd_kb0) + 1e-7)

  def test_1d_rod_pair_weights_diff(self):
    """Direct value and reverse-mode FD check of _rod_pair_weights_diff across all branches."""
    rng = np.random.default_rng(409)
    # Rows: (label, om, w0, w1, r0a, r0b, tc, ts, kind).
    cases = [
      ("r0_00_both_bent", [0.4, -0.3, -0.5, 0.25], 1.2, 1.5, 0.0, 0.0, 0.3, -0.2, "smooth"),
      ("r0_00_zero_om", [0.0, 0.0, 0.0, 0.0], 1.2, 1.5, 0.0, 0.0, 0.3, -0.2, "zero_ab"),
      ("asym_r0a_pos_r0b_0", [0.5, -0.2, 0.3, 0.4], 1.3, 1.1, 0.3, 0.0, 0.4, 0.25, "smooth"),
      ("asym_r0a_0_r0b_pos", [0.5, -0.2, 0.3, 0.4], 1.3, 1.1, 0.0, 0.25, 0.4, 0.25, "smooth"),
      ("zero_oma_curved", [0.0, 0.0, 0.5, -0.3], 1.2, 1.4, 0.4, 0.25, 0.3, -0.2, "zero_a"),
      ("zero_omb_curved", [0.5, -0.3, 0.0, 0.0], 1.2, 1.4, 0.25, 0.4, 0.3, -0.2, "zero_b"),
      ("zero_both_curved", [0.0, 0.0, 0.0, 0.0], 1.2, 1.4, 0.4, 0.35, 0.3, -0.2, "zero_ab"),
      ("clamp_a_both_b_act", [0.0008, -0.0006, 0.6, 0.3], 1.2, 1.3, 1.0, 0.2, 0.25, -0.15, "smooth"),
      ("clamp_a_tang_b_both", [0.15, -0.12, 0.0006, 0.0008], 1.2, 1.3, 1.0, 1.0, 0.25, -0.15, "smooth"),
      ("clamp_a_act_b_tang", [0.6, 0.3, 0.14, -0.11], 1.2, 1.3, 0.2, 1.0, 0.25, -0.15, "smooth"),
      ("active_ordinary", [0.55, -0.32, -0.45, 0.48], 1.3, 1.6, 0.25, 0.3, 0.4, -0.35, "smooth"),
      ("kink_tc_ts_zero", [0.55, -0.32, -0.45, 0.48], 1.3, 1.6, 0.25, 0.3, 0.0, 0.0, "kink_t"),
      ("small_r0a_1e4", [0.5, -0.3, -0.4, 0.45], 1.2, 1.5, 1e-4, 0.3, 0.4, -0.2, "tiny_a"),
      ("small_r0a_1e8", [0.5, -0.3, -0.4, 0.45], 1.2, 1.5, 1e-8, 0.3, 0.4, -0.2, "tiny_a"),
      ("small_r0a_1e12", [0.5, -0.3, -0.4, 0.45], 1.2, 1.5, 1e-12, 0.3, 0.4, -0.2, "tiny_a"),
      ("small_r0a_1e16", [0.5, -0.3, -0.4, 0.45], 1.2, 1.5, 1e-16, 0.3, 0.4, -0.2, "tiny_a"),
      ("small_r0a_1e21", [0.5, -0.3, -0.4, 0.45], 1.2, 1.5, 1e-21, 0.3, 0.4, -0.2, "tiny_a"),
      ("small_r0b_1e8", [0.5, -0.3, -0.4, 0.45], 1.2, 1.5, 0.3, 1e-8, 0.4, -0.2, "tiny_b"),
      ("small_r0b_1e21", [0.5, -0.3, -0.4, 0.45], 1.2, 1.5, 0.3, 1e-21, 0.4, -0.2, "tiny_b"),
      ("small_both_1e20", [0.5, -0.3, -0.4, 0.45], 1.2, 1.5, 1e-20, 1e-20, 0.4, -0.2, "tiny_ab"),
      ("zero_stiff_collinear_r0_1e16", [0.0, 0.0, 0.0, 0.0], 0.0, 0.0, 1e-16, 0.25, 0.0, 0.0, "zero_ab"),
      ("zero_stiff_collinear_r0_1e20", [0.0, 0.0, 0.0, 0.0], 0.0, 0.0, 1e-20, 1e-20, 0.0, 0.0, "zero_ab"),
      ("sub_minval_tiny_r0", [1e-16, 0.0, 0.0, -1e-16], 1.2, 1.5, 1e-18, 1e-18, 0.8e-34, 0.6e-34, "sub_minval"),
      ("extreme_tc_1e20", [0.5, -0.3, -0.4, 0.45], 1.2, 1.5, 0.3, 0.25, 1e20, 0.0, "finite_only"),
      ("minval_om_scale1e12", [2e-15, 0.0, 0.4, -0.3], 1.2, 1.5, 0.3, 0.25, 0.4, -0.2, "finite_only"),
    ]
    n = len(cases)
    om_np = np.array([c[1] for c in cases], dtype=np.float32)
    w0_np = np.array([c[2] for c in cases], dtype=np.float32)
    w1_np = np.array([c[3] for c in cases], dtype=np.float32)
    r0a_np = np.array([c[4] for c in cases], dtype=np.float32)
    r0b_np = np.array([c[5] for c in cases], dtype=np.float32)
    tc_np = np.array([c[6] for c in cases], dtype=np.float32)
    ts_np = np.array([c[7] for c in cases], dtype=np.float32)
    wg_np = rng.standard_normal((n, 4)).astype(np.float32)
    wwk_np = rng.standard_normal((n, 4, 4)).astype(np.float32)
    wwd_np = rng.standard_normal((n, 4, 4)).astype(np.float32)
    for i, c in enumerate(cases):
      if c[0] == "minval_om_scale1e12":
        wg_np[i] *= 1e12
        wwk_np[i] *= 1e12
        wwd_np[i] *= 1e12
      elif c[0] == "zero_stiff_collinear_r0_1e20":
        wwk_np[i] *= 1e-20

    om_arr = wp.array(om_np, dtype=wp.vec4, requires_grad=True)
    w0_arr = wp.array(w0_np, dtype=float, requires_grad=True)
    w1_arr = wp.array(w1_np, dtype=float, requires_grad=True)
    r0a_arr = wp.array(r0a_np, dtype=float, requires_grad=True)
    r0b_arr = wp.array(r0b_np, dtype=float, requires_grad=True)
    tc_arr = wp.array(tc_np, dtype=float, requires_grad=True)
    ts_arr = wp.array(ts_np, dtype=float, requires_grad=True)
    g_out = wp.zeros(n, dtype=wp.vec4)
    wk_out = wp.zeros(n, dtype=wp.mat44)
    wd_out = wp.zeros(n, dtype=wp.mat44)
    phi_out = wp.zeros(n, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
      wp.launch(
        _rod_pair_weights_test_kernel,
        dim=n,
        inputs=[
          om_arr,
          w0_arr,
          w1_arr,
          r0a_arr,
          r0b_arr,
          tc_arr,
          ts_arr,
          wp.array(wg_np, dtype=wp.vec4),
          wp.array(wwk_np, dtype=wp.mat44),
          wp.array(wwd_np, dtype=wp.mat44),
        ],
        outputs=[g_out, wk_out, wd_out, phi_out],
      )
    phi_out.grad.fill_(1.0)
    tape.backward()

    g_ad = g_out.numpy().astype(np.float64)
    wk_ad = wk_out.numpy().astype(np.float64)
    wd_ad = wd_out.numpy().astype(np.float64)
    dom_ad = om_arr.grad.numpy().astype(np.float64)
    dw0_ad = w0_arr.grad.numpy().astype(np.float64)
    dw1_ad = w1_arr.grad.numpy().astype(np.float64)
    dr0a_ad = r0a_arr.grad.numpy().astype(np.float64)
    dr0b_ad = r0b_arr.grad.numpy().astype(np.float64)
    dtc_ad = tc_arr.grad.numpy().astype(np.float64)
    dts_ad = ts_arr.grad.numpy().astype(np.float64)

    e = float(flex_rod._ROD_SMOOTH)
    gam = float((1.0 + e * e) ** 0.5)

    def _ref64(om, w0, w1, r0a, r0b, tc, ts, fz_a=False, fz_b=False):
      kt = float(np.hypot(tc, ts))
      ra = 0.0 if fz_a else float(np.hypot(om[0], om[1]))
      has_ra = (not fz_a) and (ra * ra >= MJ_MINVAL * MJ_MINVAL)
      na = (om[:2] / ra) if has_ra else np.zeros(2)
      if r0a > 0.0:
        if ra > 0.0:
          rsa = float(np.hypot(ra, e * r0a))
          sa, alpa, ua, csa = 1.0 - gam * r0a / rsa, gam / rsa, e * r0a / rsa, ra / rsa
        else:
          sa, alpa, ua, csa = 1.0 - gam / e, (gam / e) / r0a, 1.0, 0.0
      else:
        sa, alpa, ua, csa = 1.0, 0.0, 1.0, 0.0

      rb = 0.0 if fz_b else float(np.hypot(om[2], om[3]))
      has_rb = (not fz_b) and (rb * rb >= MJ_MINVAL * MJ_MINVAL)
      nb = (om[2:] / rb) if has_rb else np.zeros(2)
      if r0b > 0.0:
        if rb > 0.0:
          rsb = float(np.hypot(rb, e * r0b))
          sb, alpb, ub, csb = 1.0 - gam * r0b / rsb, gam / rsb, e * r0b / rsb, rb / rsb
        else:
          sb, alpb, ub, csb = 1.0 - gam / e, (gam / e) / r0b, 1.0, 0.0
      else:
        sb, alpb, ub, csb = 1.0, 0.0, 1.0, 0.0

      nta, ntb = alpa * om[:2], alpb * om[2:]
      rad_ma = ua * ua if has_ra else 1.0
      rad_mb = ub * ub if has_rb else 1.0
      Pa = np.outer(na, na)
      Qa = np.eye(2) - Pa if has_ra else np.eye(2)
      Ma = alpa * (Qa + rad_ma * Pa)
      Pb = np.outer(nb, nb)
      Qb = np.eye(2) - Pb if has_rb else np.eye(2)
      Mb = alpb * (Qb + rad_mb * Pb)

      T = np.array([[tc, -ts], [ts, tc]])
      tba = T.T @ ntb
      tab = T @ nta
      da = kt * nta - tba
      db = kt * ntb - tab
      Mada = Ma @ da
      Mbdb = Mb @ db
      g = np.concatenate([2.0 * w0 * sa * om[:2] + 2.0 * Mada, 2.0 * w1 * sb * om[2:] + 2.0 * Mbdb])

      tanga = max(0.0, sa) if r0a > 0.0 else 1.0
      rada = max(0.0, 1.0 - (gam / e) * (ua**3)) if r0a > 0.0 else 1.0
      tangb = max(0.0, sb) if r0b > 0.0 else 1.0
      radb = max(0.0, 1.0 - (gam / e) * (ub**3)) if r0b > 0.0 else 1.0
      Wka = np.zeros((2, 2)) if (r0a > 0.0 and not has_ra) else 2.0 * w0 * (tanga * Qa + rada * Pa)
      Wkb = np.zeros((2, 2)) if (r0b > 0.0 and not has_rb) else 2.0 * w1 * (tangb * Qb + radb * Pb)
      Kab = -2.0 * Ma @ T.T @ Mb
      Wk = np.block([[Wka + 2.0 * kt * (Ma @ Ma), Kab], [Kab.T, Wkb + 2.0 * kt * (Mb @ Mb)]])

      Wda = 2.0 * w0 * (Pa if has_ra else np.eye(2))
      Wdb = 2.0 * w1 * (Pb if has_rb else np.eye(2))
      qd = np.zeros(4)
      if has_ra and has_rb and r0a > 0.0 and r0b > 0.0:
        scla, sclb = alpa * csb, alpb * csa
        qd = np.array([scla * na[1], -scla * na[0], -sclb * nb[1], sclb * nb[0]])
      Wd = np.block([[Wda, np.zeros((2, 2))], [np.zeros((2, 2)), Wdb]]) + 2.0 * kt * np.outer(qd, qd)
      return g, Wk, Wd

    for i, (label, *_, kind) in enumerate(cases):
      om64 = om_np[i].astype(np.float64)
      w064, w164 = float(w0_np[i]), float(w1_np[i])
      r0a64, r0b64 = float(r0a_np[i]), float(r0b_np[i])
      tc64, ts64 = float(tc_np[i]), float(ts_np[i])
      wg64 = wg_np[i].astype(np.float64)
      wwk64 = wwk_np[i].astype(np.float64)
      wwd64 = wwd_np[i].astype(np.float64)
      fz_a = kind in ("zero_a", "zero_ab")
      fz_b = kind in ("zero_b", "zero_ab")

      def _phi64(omv, w0v, w1v, r0av, r0bv, tcv, tsv):
        gv, wkv, wdv = _ref64(omv, w0v, w1v, r0av, r0bv, tcv, tsv, fz_a=fz_a, fz_b=fz_b)
        return float(np.dot(wg64, gv) + np.sum(wwk64 * wkv) + np.sum(wwd64 * wdv))

      def _dphi64(args_p, args_m):
        gp, wkp, wdp = _ref64(*args_p, fz_a=fz_a, fz_b=fz_b)
        gm, wkm, wdm = _ref64(*args_m, fz_a=fz_a, fz_b=fz_b)
        return float(np.dot(wg64, gp - gm) + np.sum(wwk64 * (wkp - wkm)) + np.sum(wwd64 * (wdp - wdm)))

      with self.subTest(case=label):
        if kind == "finite_only":
          for arr in (
            g_ad[i],
            wk_ad[i],
            wd_ad[i],
            dom_ad[i],
            dw0_ad[i],
            dw1_ad[i],
            dr0a_ad[i],
            dr0b_ad[i],
            dtc_ad[i],
            dts_ad[i],
          ):
            self.assertTrue(np.isfinite(arr).all())
          continue
        g_ref, wk_ref, wd_ref = _ref64(om64, w064, w164, r0a64, r0b64, tc64, ts64, fz_a=fz_a, fz_b=fz_b)
        g_atol = 0.0 if kind == "sub_minval" else 1e-7
        np.testing.assert_allclose(g_ad[i], g_ref, rtol=1e-5, atol=g_atol)
        np.testing.assert_allclose(wk_ad[i], wk_ref, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(wd_ad[i], wd_ref, rtol=1e-5, atol=1e-7)

        om_step = 1e-20 if kind == "sub_minval" else 1e-7
        fd_om = np.zeros(4)
        for j in range(4):
          dp = np.zeros(4)
          dp[j] = om_step
          fd_om[j] = _dphi64(
            (om64 + dp, w064, w164, r0a64, r0b64, tc64, ts64), (om64 - dp, w064, w164, r0a64, r0b64, tc64, ts64)
          ) / (2.0 * om_step)
        if np.linalg.norm(fd_om) == 0.0:
          np.testing.assert_array_equal(dom_ad[i], 0.0)
        else:
          self._assert_grad(f"{label}_om", dom_ad[i], fd_om)
        fd_w0 = (
          _dphi64((om64, w064 + 1.0, w164, r0a64, r0b64, tc64, ts64), (om64, w064 - 1.0, w164, r0a64, r0b64, tc64, ts64)) / 2.0
        )
        fd_w1 = (
          _dphi64((om64, w064, w164 + 1.0, r0a64, r0b64, tc64, ts64), (om64, w064, w164 - 1.0, r0a64, r0b64, tc64, ts64)) / 2.0
        )
        self.assertAlmostEqual(dw0_ad[i], fd_w0, delta=1e-4 * abs(fd_w0) + 1e-7)
        self.assertAlmostEqual(dw1_ad[i], fd_w1, delta=1e-4 * abs(fd_w1) + 1e-7)

        if r0a64 == 0.0:
          self.assertEqual(dr0a_ad[i], 0.0)
        elif kind in ("tiny_a", "tiny_ab"):
          eps = 1e-7
          fd_r0a = (
            -3.0 * _phi64(om64, w064, w164, r0a64, r0b64, tc64, ts64)
            + 4.0 * _phi64(om64, w064, w164, r0a64 + eps, r0b64, tc64, ts64)
            - _phi64(om64, w064, w164, r0a64 + 2.0 * eps, r0b64, tc64, ts64)
          ) / (2.0 * eps)
          self.assertGreater(abs(fd_r0a), 1e-2)
          self.assertAlmostEqual(dr0a_ad[i], fd_r0a, delta=1e-4 * abs(fd_r0a) + 1e-7)
        else:
          eps = 0.5 * r0a64 if kind == "sub_minval" else min(1e-6, 1e-2 * r0a64)
          fd_r0a = _dphi64(
            (om64, w064, w164, r0a64 + eps, r0b64, tc64, ts64), (om64, w064, w164, r0a64 - eps, r0b64, tc64, ts64)
          ) / (2.0 * eps)
          self.assertAlmostEqual(dr0a_ad[i], fd_r0a, delta=1e-4 * abs(fd_r0a) + 1e-7)

        if r0b64 == 0.0:
          self.assertEqual(dr0b_ad[i], 0.0)
        elif kind in ("tiny_b", "tiny_ab"):
          eps = 1e-7
          fd_r0b = (
            -3.0 * _phi64(om64, w064, w164, r0a64, r0b64, tc64, ts64)
            + 4.0 * _phi64(om64, w064, w164, r0a64, r0b64 + eps, tc64, ts64)
            - _phi64(om64, w064, w164, r0a64, r0b64 + 2.0 * eps, tc64, ts64)
          ) / (2.0 * eps)
          self.assertGreater(abs(fd_r0b), 1e-2)
          self.assertAlmostEqual(dr0b_ad[i], fd_r0b, delta=1e-4 * abs(fd_r0b) + 1e-7)
        else:
          eps = 0.5 * r0b64 if kind == "sub_minval" else min(1e-6, 1e-2 * r0b64)
          fd_r0b = _dphi64(
            (om64, w064, w164, r0a64, r0b64 + eps, tc64, ts64), (om64, w064, w164, r0a64, r0b64 - eps, tc64, ts64)
          ) / (2.0 * eps)
          self.assertAlmostEqual(dr0b_ad[i], fd_r0b, delta=1e-4 * abs(fd_r0b) + 1e-7)

        eps_t = 1e-36 if kind == "sub_minval" else 1e-6
        fd_tc = _dphi64(
          (om64, w064, w164, r0a64, r0b64, tc64 + eps_t, ts64), (om64, w064, w164, r0a64, r0b64, tc64 - eps_t, ts64)
        ) / (2.0 * eps_t)
        fd_ts = _dphi64(
          (om64, w064, w164, r0a64, r0b64, tc64, ts64 + eps_t), (om64, w064, w164, r0a64, r0b64, tc64, ts64 - eps_t)
        ) / (2.0 * eps_t)
        self.assertAlmostEqual(dtc_ad[i], fd_tc, delta=1e-4 * abs(fd_tc) + 1e-7)
        self.assertAlmostEqual(dts_ad[i], fd_ts, delta=1e-4 * abs(fd_ts) + 1e-7)

  def test_1d_rod_hinge_diff(self):
    """Direct value and reverse-mode FD check of _rod_hinge_diff on valid and degenerate cases."""
    rng = np.random.default_rng(419)
    cases = [
      ("general_3d", [0.0, 0.0, 0.0], [0.11, 0.02, -0.01], [0.19, 0.09, 0.05], True),
      ("straight", [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.22, 0.0, 0.0], True),
      ("sharp_bend", [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.01, 0.025, 0.01], True),
      ("degen_l0", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.05, 0.0], False),
      ("degen_l1", [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, 0.0], False),
      ("folded_180", [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0], False),
    ]
    n = len(cases)
    xa_np = np.array([c[1] for c in cases], dtype=np.float32)
    xv_np = np.array([c[2] for c in cases], dtype=np.float32)
    xb_np = np.array([c[3] for c in cases], dtype=np.float32)
    wkb_np = rng.standard_normal((n, 3)).astype(np.float32)
    wa0_np = rng.standard_normal((n, 3, 3)).astype(np.float32)
    wa1_np = rng.standard_normal((n, 3, 3)).astype(np.float32)

    xa_arr = wp.array(xa_np, dtype=wp.vec3, requires_grad=True)
    xv_arr = wp.array(xv_np, dtype=wp.vec3, requires_grad=True)
    xb_arr = wp.array(xb_np, dtype=wp.vec3, requires_grad=True)
    ok_out = wp.zeros(n, dtype=bool)
    kb_out = wp.zeros(n, dtype=wp.vec3)
    a0_out = wp.zeros(n, dtype=wp.mat33)
    a1_out = wp.zeros(n, dtype=wp.mat33)
    phi_out = wp.zeros(n, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
      wp.launch(
        _rod_hinge_test_kernel,
        dim=n,
        inputs=[
          xa_arr,
          xv_arr,
          xb_arr,
          wp.array(wkb_np, dtype=wp.vec3),
          wp.array(wa0_np, dtype=wp.mat33),
          wp.array(wa1_np, dtype=wp.mat33),
        ],
        outputs=[ok_out, kb_out, a0_out, a1_out, phi_out],
      )
    phi_out.grad.fill_(1.0)
    tape.backward()

    ok_np = ok_out.numpy()
    kb_ad = kb_out.numpy().astype(np.float64)
    a0_ad = a0_out.numpy().astype(np.float64)
    a1_ad = a1_out.numpy().astype(np.float64)
    dxa_ad = xa_arr.grad.numpy().astype(np.float64)
    dxv_ad = xv_arr.grad.numpy().astype(np.float64)
    dxb_ad = xb_arr.grad.numpy().astype(np.float64)

    for i, (label, *_, want_ok) in enumerate(cases):
      with self.subTest(case=label):
        self.assertEqual(bool(ok_np[i]), want_ok)
        if not want_ok:
          np.testing.assert_array_equal(kb_ad[i], 0.0)
          np.testing.assert_array_equal(dxa_ad[i], 0.0)
          np.testing.assert_array_equal(dxv_ad[i], 0.0)
          np.testing.assert_array_equal(dxb_ad[i], 0.0)
          continue
        xa64, xv64, xb64 = xa_np[i].astype(np.float64), xv_np[i].astype(np.float64), xb_np[i].astype(np.float64)
        kb_r, a0_r, a1_r = _hinge64(xa64, xv64, xb64)
        np.testing.assert_allclose(kb_ad[i], kb_r, rtol=1e-5, atol=1e-6 * max(1.0, float(np.linalg.norm(kb_r))))
        np.testing.assert_allclose(a0_ad[i], a0_r, rtol=1e-5, atol=1e-6 * max(1.0, float(np.linalg.norm(a0_r))))
        np.testing.assert_allclose(a1_ad[i], a1_r, rtol=1e-5, atol=1e-6 * max(1.0, float(np.linalg.norm(a1_r))))
        wkb64, wa064, wa164 = wkb_np[i].astype(np.float64), wa0_np[i].astype(np.float64), wa1_np[i].astype(np.float64)

        def _phi(pts):
          kbv, a0v, a1v = _hinge64(pts[0], pts[1], pts[2])
          return float(np.dot(wkb64, kbv) + np.sum(wa064 * a0v) + np.sum(wa164 * a1v))

        fd = _central(_phi, np.stack([xa64, xv64, xb64]), np.full((3, 3), 1e-6))
        self._assert_grad(f"{label}_grad", np.stack([dxa_ad[i], dxv_ad[i], dxb_ad[i]]), fd)

  def test_1d_rod_pair_diff(self):
    """Direct value and reverse-mode FD check of _rod_pair_diff on both orthogonals branches."""
    rng = np.random.default_rng(421)
    cases = [
      ("3d_ey_small", [0.0, 0.0, 0.0], [0.1, 0.02, 0.01], [0.21, 0.04, -0.02], [0.29, 0.11, 0.04], True),
      ("3d_ey_large", [0.0, 0.0, 0.0], [0.02, 0.1, 0.01], [0.04, 0.22, -0.02], [0.11, 0.30, 0.05], True),
      ("planar_straight", [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0], True),
      ("degen_oka", [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.1, 0.0], False),
      ("degen_okb", [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.05, 0.0], [0.1, 0.0, 0.0], False),
      ("degen_ledge", [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.05, 0.0], False),
    ]
    n = len(cases)
    pts_np = [np.array([c[k] for c in cases], dtype=np.float32) for k in (1, 2, 3, 4)]
    wom_np = rng.standard_normal((n, 4)).astype(np.float32)
    wj_np = [rng.standard_normal((n, 4, 3)).astype(np.float32) for _ in range(4)]

    x_arrs = [wp.array(p, dtype=wp.vec3, requires_grad=True) for p in pts_np]
    ok_out = wp.zeros(n, dtype=bool)
    om_out = wp.zeros(n, dtype=wp.vec4)
    j_outs = [wp.zeros(n, dtype=mat43) for _ in range(4)]
    phi_out = wp.zeros(n, dtype=float, requires_grad=True)

    with wp.Tape() as tape:
      wp.launch(
        _rod_pair_test_kernel,
        dim=n,
        inputs=[*x_arrs, wp.array(wom_np, dtype=wp.vec4), *(wp.array(w, dtype=mat43) for w in wj_np)],
        outputs=[ok_out, om_out, *j_outs, phi_out],
      )
    phi_out.grad.fill_(1.0)
    tape.backward()

    def _pair64(p0, p1, p2, p3):
      kba, A0, A1 = _hinge64(p0, p1, p2)
      kbb, B0, B1 = _hinge64(p1, p2, p3)
      t = (p2 - p1) / np.linalg.norm(p2 - p1)
      ref = np.array([0.0, 1.0, 0.0]) if (-0.5 < t[1] < 0.5) else np.array([0.0, 0.0, 1.0])
      u = ref - t * np.dot(t, ref)
      u = u / np.linalg.norm(u)
      v = np.cross(t, u)
      om = np.array([np.dot(kba, u), np.dot(kba, v), np.dot(kbb, u), np.dot(kbb, v)])
      ua0, va0 = A0.T @ u, A0.T @ v
      ua1, va1 = A1.T @ u, A1.T @ v
      ub0, vb0 = B0.T @ u, B0.T @ v
      ub1, vb1 = B1.T @ u, B1.T @ v
      z3 = np.zeros(3)
      J0 = np.stack([-ua0, -va0, z3, z3])
      J1 = np.stack([ua0 - ua1, va0 - va1, -ub0, -vb0])
      J2 = np.stack([ua1, va1, ub0 - ub1, vb0 - vb1])
      J3 = np.stack([z3, z3, ub1, vb1])
      return om, (J0, J1, J2, J3)

    ok_np = ok_out.numpy()
    om_ad = om_out.numpy().astype(np.float64)
    j_ads = [j.numpy().astype(np.float64) for j in j_outs]
    dx_ads = [x.grad.numpy().astype(np.float64) for x in x_arrs]

    for i, (label, *_, want_ok) in enumerate(cases):
      with self.subTest(case=label):
        self.assertEqual(bool(ok_np[i]), want_ok)
        if not want_ok:
          np.testing.assert_array_equal(om_ad[i], 0.0)
          for dx in dx_ads:
            np.testing.assert_array_equal(dx[i], 0.0)
          continue
        p64 = np.stack([p[i].astype(np.float64) for p in pts_np])
        om_r, js_r = _pair64(p64[0], p64[1], p64[2], p64[3])
        np.testing.assert_allclose(om_ad[i], om_r, rtol=1e-5, atol=1e-6)
        for k in range(4):
          np.testing.assert_allclose(j_ads[k][i], js_r[k], rtol=1e-5, atol=1e-5)
        wom64 = wom_np[i].astype(np.float64)
        wj64 = [w[i].astype(np.float64) for w in wj_np]

        def _phi(pts):
          omv, jsv = _pair64(pts[0], pts[1], pts[2], pts[3])
          return float(np.dot(wom64, omv) + sum(np.sum(wj64[k] * jsv[k]) for k in range(4)))

        fd = _central(_phi, p64, np.full((4, 3), 1e-6))
        self._assert_grad(f"{label}_grad", np.stack([dx[i] for dx in dx_ads]), fd)

  def test_1d_rod_pt_diff_and_adj(self):
    """Direct FD check of _rod_pt_diff (AD) and _adj_rod_pt (analytic VJP) across all branches."""
    rng = np.random.default_rng(431)

    def _unit(v):
      v = np.asarray(v, dtype=np.float64)
      return v / np.linalg.norm(v)

    t_id = _unit([0.6, -0.5, 0.62])
    u_id = _unit(np.cross(t_id, [0.0, 1.0, 0.0]))
    t_f1, t_t1 = _unit([0.8, 0.4, -0.45]), _unit([-0.2, 0.7, 0.68])
    u_1 = _unit(np.cross(t_f1, [0.3, -0.7, 0.6]))
    t_f2, t_t2 = _unit([1.0, 0.0, 0.0]), _unit([-0.985, 0.14, 0.1])
    u_2 = _unit([0.0, 0.6, 0.8])
    t_f3, t_t3 = _unit([0.6, -0.8, 0.0]), _unit([-0.6, 0.8, 0.0])  # antipodal -> denom == 0
    u_3 = _unit([0.8, 0.6, 0.0])
    # Degenerate nu2 == 0: u_in parallel to t_from + t_to makes u_raw == 0.
    t_f4, t_t4 = _unit([1.0, 0.0, 0.0]), _unit([0.0, 1.0, 0.0])
    u_4 = _unit(t_f4 + t_t4)

    cases = [
      ("identical", t_id, t_id, u_id, True),
      ("general_3d", t_f1, t_t1, u_1, True),
      ("large_170deg", t_f2, t_t2, u_2, True),
      ("antipodal", t_f3, t_t3, u_3, False),
      ("degen_nu2", t_f4, t_t4, u_4, False),
    ]
    n = len(cases)
    tf_np = np.array([c[1] for c in cases], dtype=np.float32)
    tt_np = np.array([c[2] for c in cases], dtype=np.float32)
    ui_np = np.array([c[3] for c in cases], dtype=np.float32)
    wu_np = rng.standard_normal((n, 3)).astype(np.float32)
    wv_np = rng.standard_normal((n, 3)).astype(np.float32)

    # 1) _rod_pt_diff with both u and v cotangents (plus wv=0 below to compare _adj_rod_pt).
    tf_a = wp.array(tf_np, dtype=wp.vec3, requires_grad=True)
    tt_a = wp.array(tt_np, dtype=wp.vec3, requires_grad=True)
    ui_a = wp.array(ui_np, dtype=wp.vec3, requires_grad=True)
    ok_out = wp.zeros(n, dtype=bool)
    u_out = wp.zeros(n, dtype=wp.vec3)
    v_out = wp.zeros(n, dtype=wp.vec3)
    phi_out = wp.zeros(n, dtype=float, requires_grad=True)
    with wp.Tape() as tape:
      wp.launch(
        _rod_pt_test_kernel,
        dim=n,
        inputs=[tf_a, tt_a, ui_a, wp.array(wu_np, dtype=wp.vec3), wp.array(wv_np, dtype=wp.vec3)],
        outputs=[ok_out, u_out, v_out, phi_out],
      )
    phi_out.grad.fill_(1.0)
    tape.backward()

    # 2) _adj_rod_pt analytic VJP (for u_out only) vs _rod_pt_diff with wv = 0.
    tf_u = wp.array(tf_np, dtype=wp.vec3, requires_grad=True)
    tt_u = wp.array(tt_np, dtype=wp.vec3, requires_grad=True)
    ui_u = wp.array(ui_np, dtype=wp.vec3, requires_grad=True)
    phi_u = wp.zeros(n, dtype=float, requires_grad=True)
    with wp.Tape() as tape_u:
      wp.launch(
        _rod_pt_test_kernel,
        dim=n,
        inputs=[tf_u, tt_u, ui_u, wp.array(wu_np, dtype=wp.vec3), wp.zeros(n, dtype=wp.vec3)],
        outputs=[wp.zeros(n, dtype=bool), wp.zeros(n, dtype=wp.vec3), wp.zeros(n, dtype=wp.vec3), phi_u],
      )
    phi_u.grad.fill_(1.0)
    tape_u.backward()

    ok_adj = wp.zeros(n, dtype=bool)
    u_adj = wp.zeros(n, dtype=wp.vec3)
    tf_bar = wp.zeros(n, dtype=wp.vec3)
    tt_bar = wp.zeros(n, dtype=wp.vec3)
    ui_bar = wp.zeros(n, dtype=wp.vec3)
    wp.launch(
      _rod_pt_adj_kernel,
      dim=n,
      inputs=[
        wp.array(tf_np, dtype=wp.vec3),
        wp.array(tt_np, dtype=wp.vec3),
        wp.array(ui_np, dtype=wp.vec3),
        wp.array(wu_np, dtype=wp.vec3),
      ],
      outputs=[ok_adj, u_adj, tf_bar, tt_bar, ui_bar],
    )

    def _pt64(tf, tt, ui):
      denom = 1.0 + float(np.dot(tf, tt))
      ur = ui - (float(np.dot(tt, ui)) / denom) * (tf + tt)
      u = ur / np.linalg.norm(ur)
      return u, np.cross(tt, u)

    ok_np = ok_out.numpy()
    u_np_out = u_out.numpy().astype(np.float64)
    v_np_out = v_out.numpy().astype(np.float64)
    g_uv = (tf_a.grad.numpy().astype(np.float64), tt_a.grad.numpy().astype(np.float64), ui_a.grad.numpy().astype(np.float64))
    g_u_ad = (tf_u.grad.numpy().astype(np.float64), tt_u.grad.numpy().astype(np.float64), ui_u.grad.numpy().astype(np.float64))
    g_u_adj = (tf_bar.numpy().astype(np.float64), tt_bar.numpy().astype(np.float64), ui_bar.numpy().astype(np.float64))

    for i, (label, *_, want_ok) in enumerate(cases):
      with self.subTest(case=label):
        self.assertEqual(bool(ok_np[i]), want_ok)
        self.assertEqual(bool(ok_adj.numpy()[i]), want_ok)
        if not want_ok:
          np.testing.assert_array_equal(u_np_out[i], 0.0)
          for k in range(3):
            np.testing.assert_array_equal(g_uv[k][i], 0.0)
            np.testing.assert_array_equal(g_u_adj[k][i], 0.0)
          continue
        x64 = np.stack([tf_np[i], tt_np[i], ui_np[i]]).astype(np.float64)
        u_r, v_r = _pt64(x64[0], x64[1], x64[2])
        np.testing.assert_allclose(u_np_out[i], u_r, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(v_np_out[i], v_r, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(u_adj.numpy()[i], u_r, rtol=1e-5, atol=1e-6)
        wu64, wv64 = wu_np[i].astype(np.float64), wv_np[i].astype(np.float64)

        fd_uv = _central(
          lambda x: float(np.dot(wu64, _pt64(x[0], x[1], x[2])[0]) + np.dot(wv64, _pt64(x[0], x[1], x[2])[1])),
          x64,
          np.full((3, 3), 1e-6),
        )
        self._assert_grad(f"{label}_pt_diff", np.stack([g_uv[k][i] for k in range(3)]), fd_uv)
        fd_u = _central(lambda x: float(np.dot(wu64, _pt64(x[0], x[1], x[2])[0])), x64, np.full((3, 3), 1e-6))
        self._assert_grad(f"{label}_adj_pt", np.stack([g_u_adj[k][i] for k in range(3)]), fd_u)
        np.testing.assert_allclose(
          np.stack([g_u_adj[k][i] for k in range(3)]),
          np.stack([g_u_ad[k][i] for k in range(3)]),
          rtol=1e-5,
          atol=1e-6,
        )

  def test_1d_small_rest_curvature(self):
    """Small r0/kb0 centerline loops, rings, and stars match C FD and agree across CPU and GPU."""
    on_cuda = wp.get_device().is_cuda

    def _run_device(mjm, q0, v0, cot_q, cot_v, device):
      mjd = mujoco.MjData(mjm)
      with wp.ScopedDevice(device):
        m = mjw.put_model(mjm)
        d0 = mjw.put_data(mjm, mjd, nworld=1, nvmax=mjm.nv)
        d1 = mjw.put_data(mjm, mjd, nworld=1, nvmax=mjm.nv)
        d0.qpos.assign(q0[None].astype(np.float32))
        d0.qvel.assign(v0[None].astype(np.float32))
        d0.qpos.requires_grad = True
        d0.qvel.requires_grad = True
        d1.qpos.requires_grad = True
        d1.qvel.requires_grad = True
        m.flex_bending.requires_grad = True
        with wp.Tape() as tape:
          mjw.step(m, d0, d1)
        d1.qpos.grad.assign(cot_q[None].astype(np.float32))
        d1.qvel.grad.assign(cot_v[None].astype(np.float32))
        tape.backward()
        return d0.qpos.grad.numpy()[0].astype(np.float64), m.flex_bending.grad.numpy().astype(np.float64)

    def _c_loss(mjm, q0, v0, cot_q, cot_v):
      mjc = copy.deepcopy(mjm)
      mjc.opt.tolerance = 1e-13
      mjc.opt.iterations = 500
      mjd = mujoco.MjData(mjc)
      mujoco.mj_resetData(mjc, mjd)
      mjd.qpos[:] = q0
      mjd.qvel[:] = v0
      mujoco.mj_step(mjc, mjd)
      return float(np.dot(mjd.qpos, cot_q) + np.dot(mjd.qvel, cot_v))

    rng = np.random.default_rng(7)

    # 1) Stock XML gentle-curve closed hinge-pair loop (r0 ~ 2e-4).
    with self.subTest(case="gentle_loop"):
      xml_gentle = """
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG" iterations="200" tolerance="1e-10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="loop" type="direct" dim="1" radius="0.01" mass="0.1"
                    point="0 0 1  0.1 0 1  0.2 1e-5 1  0.3 0 1  0.2 0.2 1  0 0.2 1"
                    element="0 1  1 2  2 3  3 4  4 5  5 0">
            <elasticity young="1e5" poisson="0.3" damping="0.02"/><contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
      mjm = mujoco.MjModel.from_xml_string(xml_gentle)
      q0 = mjm.qpos0 + 0.01 * rng.standard_normal(mjm.nq)
      v0 = 0.1 * rng.standard_normal(mjm.nv)
      cq, cv = rng.standard_normal(mjm.nq), rng.standard_normal(mjm.nv)
      dq, db = _run_device(mjm, q0, v0, cq, cv, wp.get_device())
      nh = int(mjm.flex_bending[0])
      _, idx = min(
        (float(mjm.flex_bending[1 + ROD_HINGE_SIZE * h + s]), 1 + ROD_HINGE_SIZE * h + s)
        for h in range(nh)
        for s in (6, 7)
        if mjm.flex_bending[1 + ROD_HINGE_SIZE * h + s] > 0
      )
      eps = 1e-6
      mp, mm = copy.deepcopy(mjm), copy.deepcopy(mjm)
      mp.flex_bending[idx] += eps
      mm.flex_bending[idx] -= eps
      cfd = (_c_loss(mp, q0, v0, cq, cv) - _c_loss(mm, q0, v0, cq, cv)) / (2.0 * eps)
      self.assertLess(abs(db[idx] - cfd) / abs(cfd), _REL_TOL)
      if on_cuda:
        dq_cpu, db_cpu = _run_device(mjm, q0, v0, cq, cv, "cpu")
        self.assertLess(np.linalg.norm(dq - dq_cpu) / np.linalg.norm(dq_cpu), 1e-5)
        self.assertLess(np.linalg.norm(db - db_cpu) / np.linalg.norm(db_cpu), 1e-5)

    # 2) Stock ring hinge-pair sweep over small r0a down to 1e-20.
    mjm_r = mujoco.MjModel.from_xml_string(_RING_XML)
    qr = mjm_r.qpos0 + 0.02 * rng.standard_normal(mjm_r.nq)
    vr = 0.5 * rng.standard_normal(mjm_r.nv)
    cqr, cvr = rng.standard_normal(mjm_r.nq), rng.standard_normal(mjm_r.nv)
    # Reference right-hand C-FD slope at r0a -> 0+ (valid across r0a <= 1e-6).
    eps_r = 1e-6
    mr0 = copy.deepcopy(mjm_r)
    mr0.flex_bending[1 + 6] = 1e-12
    mr1 = copy.deepcopy(mjm_r)
    mr1.flex_bending[1 + 6] = 1e-12 + eps_r
    mr2 = copy.deepcopy(mjm_r)
    mr2.flex_bending[1 + 6] = 1e-12 + 2.0 * eps_r
    cfd_r_lim = (
      -3.0 * _c_loss(mr0, qr, vr, cqr, cvr) + 4.0 * _c_loss(mr1, qr, vr, cqr, cvr) - _c_loss(mr2, qr, vr, cqr, cvr)
    ) / (2.0 * eps_r)
    for r0_val in (1e-4, 1e-6, 1e-8, 1e-10, 1e-16, 1e-20):
      with self.subTest(case=f"ring_r0a_{r0_val:.0e}"):
        mc = copy.deepcopy(mjm_r)
        mc.flex_bending[1 + 6] = r0_val
        dq, db = _run_device(mc, qr, vr, cqr, cvr, wp.get_device())
        self.assertTrue(np.isfinite(dq).all())
        self.assertTrue(np.isfinite(db).all())
        if r0_val >= 1e-16:
          self.assertLess(abs(db[1 + 6] - cfd_r_lim) / abs(cfd_r_lim), _REL_TOL)
        else:
          # At r0a=1e-20, forward passive._rod_pair_weights overflows (ra/r0a)^2 (~0.3% shift).
          self.assertLess(abs(db[1 + 6] - cfd_r_lim) / abs(cfd_r_lim), 1e-2)
        if on_cuda:
          dq_cpu, db_cpu = _run_device(mc, qr, vr, cqr, cvr, "cpu")
          self.assertLess(np.linalg.norm(dq - dq_cpu) / np.linalg.norm(dq_cpu), 1e-5)
          self.assertLess(np.linalg.norm(db - db_cpu) / np.linalg.norm(db_cpu), 1e-5)

    # 3) Stock star single-hinge sweep over small kb0 down to 1e-21.
    xml_star = """
    <mujoco>
      <option integrator="discrete" timestep="0.005" solver="Newton" iterations="200" tolerance="1e-10">
        <flag contact="disable"/>
      </option>
      <worldbody>
        <flexcomp name="star" type="direct" dim="1" radius="0.01" mass="0.1"
                  point="0 0 1  0.1 0 1  0.2 0.04 1.02  0.3 0.09 1.05  0.1 0.1 1.01  0.12 0.2 1.05"
                  element="0 1  1 2  2 3  1 4  4 5">
          <elasticity young="1e5" poisson="0.3" damping="0.02"/><contact selfcollide="none"/><pin id="0"/>
        </flexcomp>
      </worldbody>
    </mujoco>
    """
    mjm_s = mujoco.MjModel.from_xml_string(xml_star)
    qs = mjm_s.qpos0 + 0.01 * rng.standard_normal(mjm_s.nq)
    vs = 0.1 * rng.standard_normal(mjm_s.nv)
    cqs, cvs = rng.standard_normal(mjm_s.nq), rng.standard_normal(mjm_s.nv)
    eps_s = 1e-6
    ms0 = copy.deepcopy(mjm_s)
    ms0.flex_bending[1 + 6] = 1e-12
    ms1 = copy.deepcopy(mjm_s)
    ms1.flex_bending[1 + 6] = 1e-12 + eps_s
    ms2 = copy.deepcopy(mjm_s)
    ms2.flex_bending[1 + 6] = 1e-12 + 2.0 * eps_s
    cfd_s_lim = (
      -3.0 * _c_loss(ms0, qs, vs, cqs, cvs) + 4.0 * _c_loss(ms1, qs, vs, cqs, cvs) - _c_loss(ms2, qs, vs, cqs, cvs)
    ) / (2.0 * eps_s)
    for kb0_val in (1e-4, 1e-15, 1e-18, 1e-20, 1e-21):
      with self.subTest(case=f"star_kb0_{kb0_val:.0e}"):
        mc = copy.deepcopy(mjm_s)
        mc.flex_bending[1 + 6] = kb0_val
        dq, db = _run_device(mc, qs, vs, cqs, cvs, wp.get_device())
        self.assertTrue(np.isfinite(dq).all())
        self.assertTrue(np.isfinite(db).all())
        self.assertGreater(abs(db[1 + 6]), 1e-4)
        self.assertLess(abs(db[1 + 6] - cfd_s_lim) / abs(cfd_s_lim), _REL_TOL)
        if on_cuda:
          dq_cpu, db_cpu = _run_device(mc, qs, vs, cqs, cvs, "cpu")
          self.assertLess(np.linalg.norm(dq - dq_cpu) / np.linalg.norm(dq_cpu), 1e-5)
          self.assertLess(np.linalg.norm(db - db_cpu) / np.linalg.norm(db_cpu), 1e-5)

  def test_1d_near_minval_kb_large_scale(self):
    """Near-MJ_MINVAL planar curvature with 1e18 cotangent scale stays finite in backward."""
    mjm, mjd, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="Newton" iterations="200" tolerance="1e-10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="rod" type="direct" dim="1" radius="0.008" mass="0.1"
                    point="0 0 1  0.1 0 1  0.2 0 1  0.3 0 1" element="0 1  1 2  2 3">
            <elasticity young="1e5" poisson="0.3" damping="0.02" section="box" sectionsize="0.02 0.008"/>
            <contact selfcollide="none"/><pin id="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=1,
    )
    for dy in (0.0, 1e-16, 1e-15, 1e-13, 1e-6):
      with self.subTest(dy=dy):
        d0 = mjw.put_data(mjm, mjd, nworld=1, nvmax=mjm.nv)
        d1 = mjw.put_data(mjm, mjd, nworld=1, nvmax=mjm.nv)
        q = mjm.qpos0.copy()
        q[4] += dy
        v = np.zeros(mjm.nv)
        v[4] = 0.2
        d0.qpos.assign(q[None].astype(np.float32))
        d0.qvel.assign(v[None].astype(np.float32))
        d0.qpos.requires_grad = True
        d0.qvel.requires_grad = True
        d1.qpos.requires_grad = True
        d1.qvel.requires_grad = True
        with wp.Tape() as tape:
          mjw.step(m, d0, d1)
        d1.qpos.grad.fill_(1e18)
        d1.qvel.grad.fill_(1e18)
        tape.backward()
        self.assertTrue(np.isfinite(d1.qpos.numpy()).all())
        self.assertTrue(np.isfinite(d0.qpos.grad.numpy()).all())
        self.assertTrue(np.isfinite(d0.qvel.grad.numpy()).all())


def _edit_bending(m, index, value):
  arr = m.flex_bending.numpy().copy()
  arr[index] = value
  m.flex_bending.assign(arr)


def _edit_bending_many(m, updates):
  arr = m.flex_bending.numpy().copy()
  for index, value in updates.items():
    arr[index] = value
  m.flex_bending.assign(arr)


def _reparent_first_twist(m, parent_id):
  jtypes = m.jnt_type.numpy()
  j = int(np.flatnonzero(jtypes == int(mujoco.mjtJoint.mjJNT_HINGE))[0])
  b = int(m.jnt_bodyid.numpy()[j])
  pid = m.body_parentid.numpy().copy()
  rid = m.body_rootid.numpy().copy()
  pid[b] = parent_id
  rid[b] = parent_id
  m.body_parentid.assign(pid)
  m.body_rootid.assign(rid)


def _offset_first_twist_jnt_pos(m):
  jtypes = m.jnt_type.numpy()
  j = int(np.flatnonzero(jtypes == int(mujoco.mjtJoint.mjJNT_HINGE))[0])
  pos = m.jnt_pos.numpy().copy()
  pos[:, j, 0] = 0.05
  m.jnt_pos.assign(pos)


def _offset_first_twist_body_ipos(m):
  jtypes = m.jnt_type.numpy()
  j = int(np.flatnonzero(jtypes == int(mujoco.mjtJoint.mjJNT_HINGE))[0])
  b = int(m.jnt_bodyid.numpy()[j])
  ipos = m.body_ipos.numpy().copy()
  ipos[:, b, 0] = 0.05
  m.body_ipos.assign(ipos)


if __name__ == "__main__":
  wp.init()
  absltest.main()
