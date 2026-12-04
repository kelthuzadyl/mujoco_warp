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
from mujoco_warp._src.diff import flex_rod
from mujoco_warp._src.types import FLEX_STIFFNESS_3D
from mujoco_warp._src.types import ROD_HINGE_SIZE
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import OverflowType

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
      mutate=lambda m, _d, _do: _edit_bending(m, 4, -0.5),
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
    """Direct finite-difference check of _adj_orthogonals_u on both |a[1]| < 0.5 and >= 0.5."""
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

    def _orth_u(a):
      ref = np.array([0.0, 1.0, 0.0]) if (-0.5 < a[1] < 0.5) else np.array([0.0, 0.0, 1.0])
      b = ref - a * np.dot(a, ref)
      return b / np.linalg.norm(b)

    for i, (av, ub) in enumerate(zip(vecs.astype(np.float64), ubars.astype(np.float64))):
      np.testing.assert_allclose(u_np[i], _orth_u(av), rtol=1e-6, atol=1e-6)
      fd = _central(lambda x: float(np.dot(ub, _orth_u(x))), av, np.full(3, 1e-7))
      self.assertGreater(float(np.linalg.norm(fd)), 1e-2)
      self._assert_grad(f"adj_orthogonals_u[{i}]", a_bar_np[i], fd)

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


if __name__ == "__main__":
  wp.init()
  absltest.main()
