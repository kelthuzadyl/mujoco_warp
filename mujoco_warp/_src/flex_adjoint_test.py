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
"""Tests for the analytic backward of the discrete step with stock 1D and 3D flexes.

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
from mujoco_warp._src.types import FLEX_STIFFNESS_3D
from mujoco_warp._src.types import ROD_HINGE_SIZE
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import EqType
from mujoco_warp._src.types import OverflowType

# Norm of the gradient error over the norm of the finite-difference reference. Achieved errors
# are 1e-7 to 3e-5: the forward is float32 and its linear solve stops at a residual of 1e-5.
_REL_TOL = 1e-4

# Finite-difference steps of the Data inputs. The default law drops negative edge tension from
# its metric and stable Neo-Hookean clamps eigenvalues, both kinks of the step map, so the qpos
# step is small; the qvel step moves positions by the same amount over one timestep.
_INPUT_EPS = {"qpos": 1e-7, "qvel": 1e-7, "qfrc_applied": 1e-5, "xfrc_applied": 1e-5}


def setUpModule():
  mjw.enable_grad()


def _central(fn, x0, steps, mask=None):
  """Central differences of fn in the entries of x0 selected by mask."""
  grad = np.zeros_like(x0)
  for i in np.flatnonzero(np.ones(x0.shape, dtype=bool) if mask is None else mask):
    delta = np.zeros_like(x0)
    delta.flat[i] = steps.flat[i]
    grad.flat[i] = (fn(x0 + delta) - fn(x0 - delta)) / (2.0 * steps.flat[i])
  return grad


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
    has_ktheta = any(
      bend[ba + 1 + ROD_HINGE_SIZE * h + 5] != 0.0
      or bend[ba + 1 + ROD_HINGE_SIZE * h + 6] > 0.0
      or bend[ba + 1 + ROD_HINGE_SIZE * h + 9] != 0.0
      for h in range(nh)
    )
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
          if has_ktheta:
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
  """Steps once in float64 C to get valid non-zero initial plastic reference frames."""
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


class _Rollout:
  """A taped mujoco_warp rollout with a linear loss, and the same loss in MuJoCo C."""

  def __init__(self, mjm, mjd, m, d, nstep, params=(), perturb=True, plastic=None, loss_plastic=False):
    rng = np.random.default_rng(0)
    self.m, self.nstep, self.nworld, self.params = m, nstep, d.nworld, params
    # The C solve converges far below the finite-difference step; with equality rows the exact
    # Newton solver also removes CG warmstart jitter between the two sides of a difference:
    self.mjc = copy.deepcopy(mjm)
    self.mjc.opt.tolerance = 1e-13
    self.mjc.opt.iterations = 500
    if mjm.neq:
      self.mjc.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    self.mjd = mujoco.MjData(self.mjc)

    # World 1 gets its own state and applied forces. float32 values are exact in float64, so C
    # starts from the same numbers:
    self.inputs = {}
    for name in _INPUT_EPS:
      value = getattr(d, name).numpy()
      if perturb and d.nworld == 2:
        value[1] *= rng.uniform(0.5, 1.5, value[1].shape)
        getattr(d, name).assign(value)
      self.inputs[name] = value.astype(np.float64)
    if mjm.nplastic > 0:
      if plastic is not None:
        d.plastic.assign(np.asarray(plastic, dtype=np.float32))
      self.inputs["plastic"] = d.plastic.numpy().astype(np.float64)
    self.d = [d] + [mjw.put_data(mjm, mjd, nworld=d.nworld, nvmax=mjm.nv) for _ in range(nstep)]
    for data in self.d[1:]:
      data.qpos.fill_(wp.inf)
      data.qvel.fill_(wp.inf)
      data.qacc.fill_(wp.inf)
      if mjm.nplastic > 0:
        data.plastic.fill_(wp.inf)
    for name in params:
      getattr(m, name).requires_grad = True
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
    """Loss of one world in MuJoCo C, optionally with some of its Data inputs replaced."""
    mujoco.mj_resetData(self.mjc, self.mjd)
    for name, value in self.inputs.items():
      getattr(self.mjd, name)[:] = inputs.get(name, value[world])
    mujoco.mj_step(self.mjc, self.mjd, self.nstep)
    val = self.wqpos[world] @ self.mjd.qpos + self.wqvel[world] @ self.mjd.qvel
    if self.wplastic is not None:
      val += self.wplastic[world] @ self.mjd.plastic
    return val

  def fd_input(self, name, world, mask=None):
    """Finite differences of one world's loss in a Data input."""
    x0 = self.inputs[name][world]
    eps = 1e-6 if name == "plastic" else _INPUT_EPS[name] / (self.mjc.opt.timestep if name == "qvel" else 1.0)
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
      # One step per entry position in an element block so zeros use the scale of nonzero peers:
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
    return getattr(self.m, name).grad.numpy().astype(np.float64).reshape(getattr(self.mjc, name).shape)


class FlexAdjointTest(parameterized.TestCase):
  def _assert_grad(self, name, value, reference):
    error = np.linalg.norm(value - reference) / np.linalg.norm(reference)
    self.assertLess(error, _REL_TOL, f"{name}: relative error {error}")

  def _assert_dir(self, name, grad, direction, fd):
    error = abs(float(np.dot(grad.ravel(), direction.ravel())) - fd) / np.linalg.norm(grad * direction)
    self.assertLess(error, _REL_TOL, f"{name}: directional relative error {error}")

  def _check_inputs(self, rollout, names=("qpos", "qvel")):
    """Checks the forward against C and the gradients of Data inputs against finite differences."""
    qpos, qvel = rollout.d[-1].qpos.numpy(), rollout.d[-1].qvel.numpy()
    pl_out = rollout.d[-1].plastic.numpy() if rollout.wplastic is not None else None
    grads = {name: getattr(rollout.d[0], name).grad.numpy().astype(np.float64) for name in names}
    for world in range(rollout.nworld):
      rollout.loss(world)
      # The float32 forward stops its solve at a residual of 1e-5 and C is converged to 1e-13:
      np.testing.assert_allclose(qpos[world], rollout.mjd.qpos, rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(qvel[world], rollout.mjd.qvel, rtol=1e-4, atol=1e-4)
      if pl_out is not None:
        np.testing.assert_allclose(pl_out[world], rollout.mjd.plastic, rtol=1e-4, atol=1e-4)
      for name in names:
        self._assert_grad(f"{name}[{world}]", grads[name][world], rollout.fd_input(name, world))
    if rollout.nworld == 2:
      for name in names:
        self.assertFalse(np.allclose(grads[name][0], grads[name][1]))
    # Gradients of the overwritten outputs are consumed:
    np.testing.assert_array_equal(rollout.d[-1].qpos.grad.numpy(), 0.0)
    np.testing.assert_array_equal(rollout.d[-1].qvel.grad.numpy(), 0.0)
    if rollout.wplastic is not None:
      np.testing.assert_array_equal(rollout.d[-1].plastic.grad.numpy(), 0.0)

  def _check_params(self, rollout, eps=1e-6, chain_ok=None):
    """Checks the gradients of Model parameters other than flex_stiffness."""
    for name in rollout.params:
      if name == "flex_bending":
        param_mask, zero_mask = _differentiable_bending(rollout.mjc, rollout.m, chain_ok=chain_ok)
        grad = rollout.grad_param("flex_bending")
        np.testing.assert_array_equal(grad[zero_mask], 0.0)
        fd = rollout.fd_param("flex_bending", eps, mask=param_mask)
        self._assert_grad("flex_bending", grad[param_mask], fd[param_mask])
      elif name != "flex_stiffness":
        # flex_damping enters the metric as h * damping; its step stays far below the timestep:
        fd = rollout.fd_param(name, 1e-7 if name == "flex_damping" else eps)
        self._assert_grad(name, rollout.grad_param(name), fd)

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
      # dpsi_prev enters only piecewise-constant 2*pi rounding, so its analytic grad is zero:
      np.testing.assert_array_equal(dpl[w, dpsi_mask], 0.0)
      fd = rollout.fd_input("plastic", w, mask=dir_mask)
      self._assert_grad(f"plastic[{w}]", dpl[w, dir_mask], fd[dir_mask])

  def _check_stiffness(self, rollout, snh):
    """Checks flex_stiffness metric, SNH selector, and volume entries."""
    stiffness = rollout.mjc.flex_stiffness.reshape(-1, FLEX_STIFFNESS_3D)
    # Entry 21 selects the law. Where it is zero (default law) it is a switch, not a parameter:
    mask = ~((np.arange(FLEX_STIFFNESS_3D) == 21) & (stiffness == 0.0))
    grad = rollout.grad_param("flex_stiffness").reshape(stiffness.shape)
    fd = rollout.fd_param("flex_stiffness", mask=mask.ravel()).reshape(stiffness.shape)
    self._assert_grad("flex_stiffness[:21]", grad[:, :21], fd[:, :21])
    for entry in (21, 22, 23):
      if snh:
        self._assert_grad(f"flex_stiffness[{entry}]", grad[:, entry], fd[:, entry])
      else:
        np.testing.assert_array_equal(grad[:, entry], 0.0)
        np.testing.assert_array_equal(fd[:, entry], 0.0)

  @parameterized.product(solver=("CG", "NEWTON"), nworld=(1, 2))
  def test_default_law(self, solver, nworld):
    """State, flex_stiffness and flex_damping gradients of a default-law solid."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="soft" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1" radius="0.001">
            <elasticity young="5e3" poisson="0.3" damping="0.02"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.03,
      qvel_noise=0.2,
      overrides={"opt.solver": solver},
      nworld=nworld,
    )
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=("flex_stiffness", "flex_damping", "flexedge_length0"))
    rollout.backward()
    self._check_inputs(rollout)
    self._check_stiffness(rollout, snh=False)
    self._check_params(rollout)

  @parameterized.parameters(1, 2)
  def test_stable_neo_hookean(self, nworld):
    """State, flex_stiffness, flex_damping, and length0 gradients of an SNH solid."""
    spec = mujoco.MjSpec.from_string(
      """
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="soft" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1" radius="0.001">
            <elasticity young="5e3" poisson="0.3" damping="0.02"/>
            <contact selfcollide="none"/>
            <pin id="0"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    rng = np.random.default_rng(1)
    mjd.qpos[:] = 0.01 * rng.standard_normal(mjm.nq)
    mjd.qvel[:] = 0.2 * rng.standard_normal(mjm.nv)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=("flex_stiffness", "flex_damping", "flexedge_length0"))
    rollout.backward()
    self._check_inputs(rollout)
    self._check_stiffness(rollout, snh=True)
    self._check_params(rollout)

  @parameterized.parameters(1, 2)
  def test_stable_neo_hookean_clamped(self, nworld):
    """An inverted and a flattened tetrahedron whose projected SNH Hessian clamps eigenvalues."""
    spec = mujoco.MjSpec.from_string(
      """
      <mujoco>
        <option integrator="discrete" timestep="0.01" gravity="0 0 0" solver="CG"><flag contact="disable"/></option>
        <worldbody>
          <body name="v0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v1" pos="1 0 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v2" pos="0 1 0">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
          <body name="v3" pos="0 0 1">
            <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
          </body>
        </worldbody>
        <deformable>
          <flex name="tet" dim="3" body="v0 v1 v2 v3" vertex="0 0 0  0 0 0  0 0 0  0 0 0" element="0 1 2 3">
            <elasticity young="1200" poisson="0.3" damping="0.1"/>
            <contact selfcollide="none"/>
          </flex>
        </deformable>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    mjd = mujoco.MjData(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, mjd, nworld=nworld)

    # The last vertex is reflected through the base in world 0 and pressed into it in world 1, as
    # in flex_test.test_flex_3d_snh_passive:
    qpos = np.zeros((nworld, mjm.nq), dtype=np.float32)
    qvel = np.zeros((nworld, mjm.nv), dtype=np.float32)
    qpos[0, 11] = -1.7
    qvel[0] = [0.3, -0.4, 0.2, -0.5, 0.2, -0.1, 0.4, -0.3, 0.5, -0.2, 0.6, -0.8]
    if nworld == 2:
      qpos[1] = [0.05, -0.02, 0.03, 0.12, 0.04, -0.05, -0.03, 0.08, 0.02, 0.04, -0.06, -1.0]
      qvel[1] = [-0.2, 0.5, -0.3, 0.4, -0.1, 0.3, -0.5, 0.2, -0.4, 0.3, -0.7, 0.9]
    d.qpos.assign(qpos)
    d.qvel.assign(qvel)
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=("flex_stiffness", "flex_damping", "flexedge_length0"), perturb=False)

    # The clamp is active: the cached Hessian differs from the Jacobian of the spring force:
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.flex(m, d)
    mjw.passive(m, d)
    hessian = d.flexedge_hessian.numpy()[0, 0]

    def spring(x):
      rollout.mjd.qpos[:] = x
      mujoco.mj_forward(rollout.mjc, rollout.mjd)
      return rollout.mjd.qfrc_spring.copy()

    i, j = 3 * mjm.flex_edge[0]
    jacobian = np.zeros((3, 3))
    for c in range(3):
      delta = np.zeros(mjm.nq)
      delta[j + c] = 1e-6
      jacobian[:, c] = -(spring(qpos[0] + delta) - spring(qpos[0] - delta))[i : i + 3] / 2e-6
    self.assertGreater(np.abs(jacobian - hessian).max(), 1.0)

    rollout.backward()
    self._check_inputs(rollout)
    self._check_stiffness(rollout, snh=True)
    self._check_params(rollout)

  @parameterized.product(solver=("CG", "NEWTON"), nworld=(1, 2))
  def test_edge_equality(self, solver, nworld):
    """EqType.FLEX rows (coupled sparse and standalone dense direct-solref) grads."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005"><flag contact="disable"/></option>
        <worldbody>
          <flexcomp name="solid" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1" radius="0.001">
            <elasticity young="5e3" poisson="0.3" damping="0.02"/><contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="edges" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0.4 0 1" dim="3" mass="1" radius="0.001">
            <edge equality="true" solref="0.02 1" solimp="0.8 0.95 0.05 0.5 2"/><contact selfcollide="none"/><pin id="0 1"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.01,
      qvel_noise=0.2,
      overrides={"opt.solver": solver},
      nworld=nworld,
    )
    params = ("flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=params)
    rollout.backward()
    self._check_inputs(rollout)
    self._check_params(rollout)

    if solver == "CG" and nworld == 1:
      # Standalone EqType.FLEX dense CG path (nefmK=0, is_sparse=False) with direct solref < 0:
      mjm_d, mjd_d, m_d, d_d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
          <worldbody>
            <flexcomp name="edges" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1" radius="0.001">
              <edge equality="true" solref="-1000 -50" solimp="0.8 0.95 0.05 0.5 2"/><contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        qpos_noise=0.01,
        qvel_noise=0.2,
      )
      r_dense = _Rollout(mjm_d, mjd_d, m_d, d_d, nstep=1, params=("flexedge_length0", "eq_solref", "eq_solimp"))
      r_dense.backward()
      self._check_inputs(r_dense)
      self._check_params(r_dense)

  @parameterized.parameters(1, 2)
  def test_applied_forces(self, nworld):
    """qfrc_applied and xfrc_applied gradients, with pinned vertices under a rotated parent."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
        <worldbody>
          <body name="parent" pos="0.2 -0.1 0.8" euler="25 -40 15">
            <flexcomp name="solid" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" dim="3" mass="1" radius="0.001">
              <elasticity young="5e3" poisson="0.3" damping="0.02"/>
              <contact selfcollide="none"/>
              <pin id="0"/>
            </flexcomp>
            <flexcomp name="edges" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0.35 0 0" dim="3" mass="1"
                      radius="0.001">
              <edge equality="true" solref="0.02 1" solimp="0.8 0.95 0.05 0.5 2"/>
              <contact selfcollide="none"/>
              <pin id="0"/>
            </flexcomp>
          </body>
        </worldbody>
      </mujoco>
      """,
      qvel_noise=0.2,
      qfrc_noise=2.0,
      xfrc_noise=2.0,
      nworld=nworld,
    )
    rollout = _Rollout(mjm, mjd, m, d, nstep=2)
    rollout.backward()
    self._check_inputs(rollout, names=("qpos", "qvel", "qfrc_applied", "xfrc_applied"))

  def test_output_grads(self):
    """Output qacc/xpos grads, untaped fwd_kinematics refresh, and shared vs distinct grads."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="soft" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1"
                    radius="0.001">
            <elasticity young="5e3" poisson="0.3" damping="0.02"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.02,
      qvel_noise=0.2,
    )
    ref = _Rollout(mjm, mjd, m, d, nstep=2, params=("flex_stiffness",))
    ref.backward()
    want_q = ref.d[0].qpos.grad.numpy().copy()
    want_k = ref.m.flex_stiffness.grad.numpy().copy()

    m.flex_stiffness.grad.zero_()
    rollout = _Rollout(mjm, mjd, m, mjw.put_data(mjm, mjd, nvmax=mjm.nv), nstep=2, params=("flex_stiffness",))
    with wp.Tape() as tape:
      for a, b in zip(rollout.d, rollout.d[1:]):
        mjw.step(m, a, b)
    for b in rollout.d[1:]:
      mjw.fwd_kinematics(m, b)
    tape.zero()
    wp.copy(rollout.d[-1].qpos.grad, rollout.seed_qpos)
    wp.copy(rollout.d[-1].qvel.grad, rollout.seed_qvel)
    tape.backward()
    np.testing.assert_allclose(rollout.d[0].qpos.grad.numpy(), want_q, rtol=1e-4, atol=1e-5 * np.abs(want_q).max())
    np.testing.assert_allclose(m.flex_stiffness.grad.numpy(), want_k, rtol=1e-4, atol=1e-5 * np.abs(want_k).max())

    # qacc and xpos output gradients are mapped to d.qpos and d.qvel and consumed:
    rng = np.random.default_rng(7)
    wqacc = rng.standard_normal((1, mjm.nv))
    wxpos = rng.standard_normal((1, mjm.nbody, 3))
    rollout.d[0].qpos.grad.zero_()
    rollout.d[0].qvel.grad.zero_()
    with wp.Tape() as tape_out:
      for a, b in zip(rollout.d, rollout.d[1:]):
        mjw.step(m, a, b)
    tape_out.zero()
    wp.copy(rollout.d[-1].qpos.grad, rollout.seed_qpos)
    wp.copy(rollout.d[-1].qvel.grad, rollout.seed_qvel)
    rollout.d[-1].qacc.grad.assign(wqacc.astype(np.float32))
    rollout.d[-1].xpos.grad.assign(wxpos.astype(np.float32))
    tape_out.backward()
    np.testing.assert_array_equal(rollout.d[-1].qacc.grad.numpy(), 0.0)
    np.testing.assert_array_equal(rollout.d[-1].xpos.grad.numpy(), 0.0)

    def _loss(qp, qv):
      mujoco.mj_resetData(rollout.mjc, rollout.mjd)
      rollout.mjd.qpos[:] = qp
      rollout.mjd.qvel[:] = qv
      mujoco.mj_step(rollout.mjc, rollout.mjd, rollout.nstep)
      return float(
        rollout.wqpos[0] @ rollout.mjd.qpos
        + rollout.wqvel[0] @ rollout.mjd.qvel
        + wqacc[0] @ rollout.mjd.qacc
        + np.sum(wxpos[0] * rollout.mjd.xpos)
      )

    dq_fd = _central(lambda x: _loss(x, rollout.inputs["qvel"][0]), rollout.inputs["qpos"][0], np.full(mjm.nq, 1e-7))
    dv_fd = _central(
      lambda x: _loss(rollout.inputs["qpos"][0], x),
      rollout.inputs["qvel"][0],
      np.full(mjm.nv, 1e-7 / mjm.opt.timestep),
    )
    self._assert_grad("qpos_with_qacc_xpos", rollout.d[0].qpos.grad.numpy()[0], dq_fd)
    self._assert_grad("qvel_with_qacc_xpos", rollout.d[0].qvel.grad.numpy()[0], dv_fd)

    # Shared qfrc_applied buffer between input and output accumulates and is not zeroed:
    d_in = mjw.make_data(mjm)
    d_out = dataclasses.replace(mjw.make_data(mjm), qfrc_applied=d_in.qfrc_applied)
    d_in.qpos.assign(rollout.inputs["qpos"].astype(np.float32))
    d_in.qvel.assign(rollout.inputs["qvel"].astype(np.float32))
    with wp.Tape() as tape_sh:
      mjw.step(m, d_in, d_out)
    d_out.qpos.grad.fill_(1.0)
    d_out.qfrc_applied.grad.fill_(0.3)
    tape_sh.backward()
    self.assertGreater(np.linalg.norm(d_in.qfrc_applied.grad.numpy()), 0.3)
    np.testing.assert_array_equal(d_out.qpos.grad.numpy(), 0.0)

  @parameterized.product(model=("3d", "1d"), solver=("CG", "NEWTON"))
  @absltest.skipIf(not wp.get_device().is_cuda, "CUDA graph capture requires a CUDA device.")
  def test_graph_capture(self, model, solver):
    """A rollout and its backward replay from a CUDA graph match eager with or without warm-up."""
    params_3d = ("flex_stiffness", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")
    params_1d = ("flex_bending", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")
    params = params_3d if model == "3d" else params_1d

    def _make_rollout():
      if model == "3d":
        mjm, mjd, m, d = test_data.fixture(
          xml="""
          <mujoco>
            <option integrator="discrete" timestep="0.005"><flag contact="disable"/></option>
            <worldbody>
              <flexcomp name="solid" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1"
                        radius="0.001">
                <elasticity young="5e3" poisson="0.3" damping="0.02"/>
                <contact selfcollide="none"/>
              </flexcomp>
              <flexcomp name="edges" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0.4 0 1" dim="3" mass="1"
                        radius="0.001">
                <edge equality="true" solref="0.02 1" solimp="0.8 0.95 0.05 0.5 2"/>
                <contact selfcollide="none"/>
              </flexcomp>
            </worldbody>
          </mujoco>
          """,
          qpos_noise=0.01,
          qvel_noise=0.2,
          overrides={"opt.solver": solver, "opt.deterministic": True},
          nworld=2,
        )
        return _Rollout(mjm, mjd, m, d, nstep=2, params=params)
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" timestep="0.005" iterations="200" tolerance="1e-10"><flag contact="disable"/></option>
          <worldbody>
            <flexcomp name="rod" type="direct" dim="1" radius="0.008" mass="0.1"
                      point="0.1000 0.0000 1.0000  0.0765 0.0644 1.0600  0.0170 0.0985 1.1200
                             -0.0505 0.0863 1.1800  -0.0942 0.0335 1.2400  -0.0936 -0.0351 1.3000"
                      element="0 1  1 2  2 3  3 4  4 5">
              <elasticity young="1e5" poisson="0.3" damping="0.02" section="box" sectionsize="0.02 0.008"/>
              <edge equality="true" solref="0.02 1" solimp="0.8 0.95 0.05 0.5 2"/>
              <contact selfcollide="none"/>
              <pin id="0"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        overrides={"opt.solver": solver, "opt.deterministic": True},
        nworld=2,
      )
      rng = np.random.default_rng(131)
      q0 = mjm.qpos0[None] + 0.012 * rng.standard_normal((2, mjm.nq))
      v0 = 0.15 * rng.standard_normal((2, mjm.nv))
      q0, pl0 = _init_rod_plastic(mjm, q0, v0)
      d.qpos.assign(q0.astype(np.float32))
      d.qvel.assign(v0.astype(np.float32))
      return _Rollout(mjm, mjd, m, d, nstep=2, params=params, perturb=False, plastic=pl0, loss_plastic=True)

    ref = _make_rollout()
    if model == "3d" and solver == "CG":
      # Cold capture without create_backward_context must fail before recording:
      with self.assertRaisesRegex(NotImplementedError, "create_backward_context"):
        with wp.ScopedCapture(), wp.Tape():
          mjw.step(ref.m, ref.d[0], ref.d[1])
    ref.backward()
    in_fields = ("qpos", "qvel", "plastic") if model == "1d" else ("qpos", "qvel")
    want_inputs = [getattr(ref.d[0], f).grad.numpy() for f in in_fields]
    want_params = [getattr(ref.m, p).grad.numpy() for p in params]
    for arr in (*want_inputs, *want_params):
      self.assertGreater(np.linalg.norm(arr), 0.0)

    for warm_up in (True, False):
      with self.subTest(warm_up=warm_up):
        rollout = _make_rollout()
        bc = mjw.create_backward_context(rollout.m, rollout.d[0])
        with mjw.backward_context(bc):
          if warm_up:
            rollout.backward()
          with wp.ScopedCapture() as capture:
            rollout.backward()
        # The captured tape.zero() keeps replays from accumulating:
        for _ in range(2):
          wp.capture_launch(capture.graph)
        wp.synchronize()
        got_inputs = [getattr(rollout.d[0], f).grad.numpy() for f in in_fields]
        got_params = [getattr(rollout.m, p).grad.numpy() for p in params]
        for got, want in zip((*got_inputs, *got_params), (*want_inputs, *want_params)):
          np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)

  @parameterized.named_parameters(
    dict(testcase_name="shell", reason="dimension other than 1 or 3", flex='dim="2" count="3 3 1"'),
    dict(testcase_name="interpolated", reason="interpolated flexes", flex='dim="3" count="3 3 3" dof="trilinear"'),
    dict(
      testcase_name="jointed_parent",
      reason="3-slider bodies",
      option='integrator="discrete" solver="CG"',
      parent='<joint/><geom size="0.02" mass="0.1"/>',
      pin='<pin id="0"/>',
    ),
    dict(
      testcase_name="moving_clamp",
      reason="clamped 1D rod ends on moving bodies",
      option='integrator="discrete" solver="CG"',
      parent='<joint type="hinge" axis="0 1 0"/><geom size="0.02" mass="1"/>',
      flex='dim="1" count="5 1 1"',
      inner='<elasticity young="1e5" damping="0.02"/>',
      pin='<pin id="0 1"/>',
    ),
    dict(
      testcase_name="nv_zero",
      reason="nv == 0",
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="Newton"><flag contact="disable"/></option>
        <worldbody><body name="b0" pos="0 0 0.2"/><body name="b1" pos="0.1 0 0.2"/></worldbody>
        <deformable>
          <flex name="f" dim="3" body="b0 b0 b1 b1" vertex="0 0 0  0 0.1 0  0 0 0  0 0 0.1" element="0 1 2 3"/>
        </deformable>
        <equality><flex flex="f"/></equality>
      </mujoco>
      """,
    ),
    dict(testcase_name="rigid_body", reason="rigid bodies", world='<body><freejoint/><geom size="0.05"/></body>'),
    dict(testcase_name="mocap", reason="mocap bodies", world='<body mocap="true"><geom size="0.05"/></body>'),
    dict(
      testcase_name="actuator",
      reason="actuators",
      option='integrator="discrete" solver="CG"',
      parent='<joint name="j"/><geom size="0.02" mass="0.1"/>',
      pin='<pin id="0"/>',
      root='<actuator><motor joint="j"/></actuator>',
    ),
    dict(
      testcase_name="tendon",
      reason="tendons",
      option='integrator="discrete" solver="CG"',
      parent='<joint name="j"/><geom size="0.02" mass="0.1"/>',
      pin='<pin id="0"/>',
      root='<tendon><fixed><joint joint="j" coef="1"/></fixed></tendon>',
    ),
    dict(testcase_name="contact", reason="contacts", flag="", world='<geom size="0.05" pos="0 0 1"/>'),
    dict(
      testcase_name="weld",
      reason="other than flex edge equality",
      root='<equality><weld body1="soft_0" body2="soft_1"/></equality>',
    ),
    dict(testcase_name="euler", reason="does not support flex", option='integrator="Euler"'),
    dict(
      testcase_name="non_discrete_plastic_joint",
      reason="plastic joint state",
      xml='<mujoco><option integrator="Euler" solver="Newton"/><worldbody><body><joint/><geom size="0.1"/>'
      "</body></worldbody></mujoco>",
      mutate=lambda m, d, d_out: (
        setattr(m, "nplastic", 1),
        setattr(d, "plastic", wp.zeros((1, 1), dtype=float)),
        setattr(d_out, "plastic", wp.zeros((1, 1), dtype=float)),
      ),
    ),
    dict(testcase_name="pgs", reason="solvers other than CG and NEWTON", edits={"opt.solver": int(mujoco.mjtSolver.mjSOL_PGS)}),
    dict(testcase_name="noslip", reason="noslip solver", edits={"opt.noslip_iterations": 2}),
    dict(testcase_name="no_iterations", reason="opt.iterations <= 0", option='integrator="discrete" iterations="0"'),
    dict(testcase_name="damper_disabled", reason="disabled springs or dampers", flag='contact="disable" damper="disable"'),
    dict(testcase_name="sleep", reason="sleep", edits={"opt.enableflags": int(EnableBit.SLEEP)}),
    dict(testcase_name="joint_damping", reason="joint damping", edits={"dof_damping": 0.5}),
    dict(testcase_name="joint_stiffness", reason="joint stiffness", edits={"jnt_stiffness": 0.5}),
    dict(testcase_name="joint_limits", reason="joint limits", edits={"jnt_limited": 1}),
    dict(testcase_name="joint_friction", reason="joint friction loss", edits={"dof_frictionloss": 0.2}),
    dict(testcase_name="gravity_comp", reason="gravity compensation", edits={"body_gravcomp": 0.5}),
    dict(testcase_name="edge_damping", reason="flex edge stiffness or damping", edits={"flex_edgedamping": 1.0}),
    dict(testcase_name="passive_contact", reason="passive flex contact", edits={"flex_passive": 1}),
    dict(testcase_name="plasticity", reason="elastoplastic flexes", edits={"flex_plasticmode": 2}),
    dict(
      testcase_name="rod_stretch_stiffness",
      reason="1D flexes with stretch stiffness",
      flex='dim="1" count="5 1 1"',
      inner='<elasticity young="1e5" damping="0.02"/>',
      edits={"flex_stiffnessadr": 0},
    ),
    dict(
      testcase_name="non_chain_plasticity",
      reason="plasticity on non-chain flexes",
      flex_type="circle",
      flex='dim="1" count="6 1 1"',
      inner='<elasticity young="1e5" damping="0.02"/>',
      edits={"flex_plasticadr": 0},
    ),
    dict(
      testcase_name="twist_config",
      reason="unsupported 1D rod twist configuration",
      flex_type="circle",
      flex='dim="1" count="6 1 1"',
      inner='<elasticity young="1e5" damping="0.02"/>',
      edits={"flex_rod_has_twist": True},
    ),
    dict(
      testcase_name="duplicate_twist_jnt",
      reason="duplicate 1D rod twist joints",
      flex='dim="1" count="5 1 1"',
      inner='<elasticity young="1e5" damping="0.02"/>',
      mutate=lambda m, _d, _do: m.flex_rodedge_jnt.assign(
        np.full_like(m.flex_rodedge_jnt.numpy(), m.flex_rodedge_jnt.numpy()[0])
      ),
    ),
    dict(
      testcase_name="malformed_plastic",
      reason="malformed 1D rod plastic layout",
      flex='dim="1" count="5 1 1"',
      inner='<elasticity young="1e5" damping="0.02"/>',
      edits={"flex_plasticadr": 1},
    ),
    dict(testcase_name="joint_plasticity", reason="joint plasticity", edits={"jnt_plasticadr": 0}),
    dict(
      testcase_name="nplastic_mismatch",
      reason="plasticity other than 1D DER rod reference frames",
      edits={"nplastic": 1},
    ),
    dict(
      testcase_name="welded_twist_child",
      reason="bodies welded to a 1D rod twist-hinge body",
      flex='dim="1" count="5 1 1"',
      inner='<elasticity young="1e5" damping="0.02"/>',
      pin='<pin id="0"/>',
      world='<body name="extra" pos="0 0.2 1"/>',
      mutate=lambda m, _d, _do: m.body_weldid.assign(
        np.concatenate([m.body_weldid.numpy()[:-1], [m.jnt_bodyid.numpy()[m.jnt_type.numpy() == 3][0]]])
      ),
    ),
    dict(testcase_name="adhesion", reason="adhesion", edits={"flg_adhesion": True}),
    dict(testcase_name="surfacevel", reason="surface velocity", edits={"flg_surfacevel": True}),
    dict(testcase_name="callback", reason="passive callback", edits={"callback.passive": lambda m, d: None}),
    dict(
      testcase_name="strain_equality",
      reason="flex strain equality",
      inner='<edge equality="true"/>',
      edits={"flex_edgeequality": 2, "eq_type": int(EqType.FLEXSTRAIN)},
    ),
    dict(testcase_name="body_mass_gradient", reason="gradients for body_mass", edits={"body_mass.requires_grad": True}),
    dict(
      testcase_name="njmax",
      reason=r"d\.njmax \(1\) smaller",
      inner='<edge equality="true"/>',
      data_kwargs={"njmax": 1, "naconmax": 0},
    ),
    dict(
      testcase_name="njmax_nnz",
      reason=r"d\.njmax_nnz \(4\) smaller",
      option='integrator="discrete" jacobian="sparse"',
      inner='<edge equality="true"/>',
      data_kwargs={"njmax": 64, "njmax_nnz": 4, "naconmax": 0},
    ),
    dict(testcase_name="in_place", reason="distinct input and output", step_mode="in_place"),
    dict(testcase_name="aliased_state", reason="input qpos aliases output state", step_mode="aliased"),
    dict(
      testcase_name="aliased_plastic",
      reason="input plastic aliases output state",
      flex='dim="1" count="5 1 1"',
      inner='<elasticity young="1e5" damping="0.02"/>',
      step_mode="aliased_plastic",
    ),
  )
  def test_unsupported(
    self,
    reason,
    option='integrator="discrete"',
    flag='contact="disable"',
    parent="",
    flex_type="grid",
    flex='dim="3" count="2 2 2"',
    inner='<elasticity young="5e3" poisson="0.3" damping="0.02"/>',
    pin="",
    world="",
    root="",
    edits=None,
    mutate=None,
    data_kwargs=None,
    step_mode="out_of_place",
    xml=None,
  ):
    """A taped step of an unsupported model names the reason, and neither runs nor records."""
    mjm, mjd, m, d = test_data.fixture(
      xml=xml
      or f"""
      <mujoco>
        <option {option}><flag {flag}/></option>
        <worldbody>
          <body name="parent" pos="0 0 1">
            {parent}
            <flexcomp name="soft" type="{flex_type}" spacing="0.1 0.1 0.1" mass="1" radius="0.001" {flex}>
              {inner}
              <contact selfcollide="none"/>
              {pin}
            </flexcomp>
          </body>
          {world}
        </worldbody>
        {root}
      </mujoco>
      """,
    )
    if data_kwargs is not None:
      d = mjw.make_data(mjm, **data_kwargs)
      d_out = mjw.make_data(mjm, **data_kwargs)
    else:
      d_out = mjw.put_data(mjm, mjd, nvmax=mjm.nv)
    for path, value in (edits or {}).items():
      owner, _, name = path.rpartition(".")
      owner = getattr(m, owner) if owner else m
      if isinstance(getattr(owner, name), wp.array):
        getattr(owner, name).fill_(value)
      else:
        setattr(owner, name, value)
    if mutate is not None:
      mutate(m, d, d_out)
    qpos_before = d.qpos.numpy()
    if step_mode == "aliased":
      d_out = dataclasses.replace(d_out, qpos=d.qpos)
    elif step_mode == "aliased_plastic":
      d_out = dataclasses.replace(d_out, plastic=d.plastic)
    else:
      d_out.qpos.fill_(wp.inf)
    with wp.Tape() as tape, self.assertRaisesRegex(NotImplementedError, reason):
      if step_mode == "in_place":
        mjw.step(m, d)
      else:
        mjw.step(m, d, d_out)
    self.assertEmpty(tape.launches)
    self.assertEmpty(tape.gradients)
    self.assertFalse(d.plastic.requires_grad)
    self.assertFalse(d_out.plastic.requires_grad)
    np.testing.assert_array_equal(d.qpos.numpy(), qpos_before)
    if step_mode == "out_of_place":
      np.testing.assert_array_equal(d_out.qpos.numpy(), np.inf)

  def test_stable_neo_hookean_isotropy(self):
    """SNH flex_stiffness is checked as it is optimised; isotropic passes, others fail."""
    spec = mujoco.MjSpec.from_string(
      """
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="soft" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1" radius="0.001">
            <elasticity young="5e3" poisson="0.3" damping="0.02"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """
    )
    spec.flexes[0].elastic3d = 1
    mjm = spec.compile()
    m = mjw.put_model(mjm)
    m.flex_stiffness.requires_grad = True
    d, d_out = mjw.make_data(mjm), mjw.make_data(mjm)
    stiffness = m.flex_stiffness.numpy().reshape(-1, FLEX_STIFFNESS_3D)

    with wp.Tape() as tape:
      # Scaling the metric and the Lame terms of every element (Young's modulus) stays isotropic:
      scaled = stiffness.copy()
      scaled[:, :23] *= 1.3
      m.flex_stiffness.assign(scaled.reshape(m.flex_stiffness.shape))
      mjw.step(m, d, d_out)
      self.assertLen(tape.launches, 1)

      for label, patch, reason in (
        ("anisotropic", lambda s: s.__setitem__((0, 1), s[0, 1] * 1.001), "anisotropic"),
        ("nonfinite", lambda s: s.__setitem__((1, 1), np.nan), "non-finite"),
        ("mixed_law", lambda s: s.__setitem__((0, 21), 0.0), "mixing default and stable Neo-Hookean"),
      ):
        with self.subTest(case=label):
          bad = stiffness.copy()
          patch(bad)
          m.flex_stiffness.assign(bad.reshape(m.flex_stiffness.shape))
          with self.assertRaisesRegex(NotImplementedError, reason):
            mjw.step(m, d, d_out)
          self.assertLen(tape.launches, 1)

  @parameterized.product(kind=("rigid", "ring_1d"), nworld=(1, 2))
  def test_rigid_unaffected(self, kind, nworld):
    """Rigid and nplastic == 0 models keep base parity and leave d.plastic unpromoted."""
    if kind == "rigid":
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option timestep="0.005"/>
          <worldbody>
            <body>
              <joint axis="0 1 0"/>
              <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.05"/>
              <body pos="0.3 0 0">
                <joint axis="0 1 0"/>
                <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.05"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """,
        qpos_noise=0.5,
        qvel_noise=0.5,
        nworld=nworld,
      )
      params = ()
    else:
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
          <worldbody>
            <flexcomp name="ring" type="circle" count="6 1 1" spacing="0.1 0.1 0.1" pos="0 0 1" radius="0.01" dim="1"
                      mass="0.1">
              <elasticity young="1e5" poisson="0.3" damping="0.02"/>
              <contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        qpos_noise=0.015,
        qvel_noise=0.2,
        nworld=nworld,
      )
      params = ("flex_bending", "flex_damping")
    self.assertEqual(mjm.nplastic, 0)
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=params)
    rollout.backward()
    self._check_inputs(rollout)
    self._check_params(rollout)
    for state in rollout.d:
      self.assertFalse(state.plastic.requires_grad)
      self.assertIsNone(state.plastic.grad)

  def test_backward_context_mismatch(self):
    """step_backward rejects a BackwardContext smaller than the stepped Data."""
    mjm, _, m, _ = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG" jacobian="sparse">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="edges" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1"
                    radius="0.001">
            <edge equality="true" solref="0.02 1" solimp="0.8 0.95 0.05 0.5 2"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      nworld=2,
    )
    d = mjw.make_data(mjm, nworld=2, njmax=64, njmax_nnz=512)
    d_out = mjw.make_data(mjm, nworld=2, njmax=64, njmax_nnz=512)
    for label, pattern, kw in (
      ("nworld", "BackwardContext nworld", dict(nworld=1, njmax=64, njmax_nnz=512)),
      ("njmax", "BackwardContext njmax", dict(nworld=2, njmax=32, njmax_nnz=512)),
      ("njmax_nnz", "BackwardContext njmax_nnz", dict(nworld=2, njmax=64, njmax_nnz=256)),
    ):
      with self.subTest(mismatch=label):
        bc = mjw.create_backward_context(m, mjw.make_data(mjm, **kw))
        with mjw.backward_context(bc), self.assertRaisesRegex(ValueError, pattern):
          with wp.Tape() as tape:
            mjw.step(m, d, d_out)
          d_out.qpos.grad.fill_(1.0)
          tape.backward()

  def test_nonfinite_and_iteration_cap(self):
    """Non-finite isolation with param grads, CG overflow flag, and Newton no-eq solve."""
    for solver, mode in (("CG", "nan_qpos"), ("CG", "nan_rhs"), ("NEWTON", "nan_rhs")):
      with self.subTest(solver=solver, mode=mode):
        mjm, mjd, m, d = test_data.fixture(
          xml="""
          <mujoco>
            <option integrator="discrete" timestep="0.005" iterations="200" tolerance="1e-10">
              <flag contact="disable"/>
            </option>
            <worldbody>
              <flexcomp name="solid" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1"
                        radius="0.001">
                <elasticity young="5e3" poisson="0.3" damping="0.02"/>
                <contact selfcollide="none"/>
              </flexcomp>
              <flexcomp name="edges" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0.4 0 1" dim="3" mass="1"
                        radius="0.001">
                <edge equality="true" solref="0.02 1" solimp="0.8 0.95 0.05 0.5 2"/>
                <contact selfcollide="none"/>
              </flexcomp>
            </worldbody>
          </mujoco>
          """,
          qpos_noise=0.01,
          qvel_noise=0.2,
          overrides={"opt.solver": solver},
          nworld=2,
          batch_sizes={"eq_solref": 2},
        )
        params = ("flex_stiffness", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")
        rollout = _Rollout(mjm, mjd, m, d, nstep=1, params=params)
        if mode == "nan_qpos":
          qpos = rollout.d[0].qpos.numpy()
          qpos[0, 0] = np.nan
          rollout.d[0].qpos.assign(qpos)
        else:
          wq = rollout.seed_qpos.numpy()
          wq[0, 0] = np.nan
          rollout.seed_qpos.assign(wq)
        rollout.backward()

        dqpos = rollout.d[0].qpos.grad.numpy().astype(np.float64)
        dqvel = rollout.d[0].qvel.grad.numpy().astype(np.float64)
        self.assertTrue(np.isnan(dqpos[0]).all())
        self.assertTrue(np.isnan(dqvel[0]).all())
        self.assertEqual(int(rollout.d[-1].overflow.numpy()[0]) & int(OverflowType.ITERATIONS), 0)
        self._assert_grad("qpos[1]", dqpos[1], rollout.fd_input("qpos", 1))
        self._assert_grad("qvel[1]", dqvel[1], rollout.fd_input("qvel", 1))

        # Shared Model parameters use sum-over-worlds semantics and become NaN; batched eq_solref
        # isolates world 1:
        stiff_g = rollout.grad_param("flex_stiffness").reshape(-1, FLEX_STIFFNESS_3D)
        self.assertTrue(np.isnan(stiff_g[: mjm.flex_elemnum[0], :21]).all())
        self.assertTrue(np.isnan(m.flex_damping.grad.numpy()[0]))
        self.assertTrue(np.isnan(m.flexedge_length0.grad.numpy()).all())
        self.assertTrue(np.isnan(m.eq_solimp.grad.numpy()).all())
        solref_g = m.eq_solref.grad.numpy().astype(np.float64)
        self.assertTrue(np.isnan(solref_g[0]).all())
        base_sr = rollout.mjc.eq_solref.copy()

        def _loss_w1(sr):
          rollout.mjc.eq_solref[:] = sr
          val = rollout.loss(1)
          rollout.mjc.eq_solref[:] = base_sr
          return val

        fd_sr1 = _central(_loss_w1, base_sr, 1e-6 * np.abs(base_sr))
        self._assert_grad("eq_solref[1]", solref_g[1], fd_sr1)

    # CG adjoint under an iteration cap flags only unconverged nonzero-RHS worlds and keeps finite
    # parameter gradients:
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG" iterations="1" tolerance="1e-10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="solid" type="grid" count="3 3 3" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1"
                    radius="0.001">
            <elasticity young="5e5" poisson="0.3" damping="0.02"/>
            <contact selfcollide="none"/>
          </flexcomp>
          <flexcomp name="edges" type="grid" count="2 2 2" spacing="0.1 0.1 0.1" pos="0.5 0 1" dim="3" mass="1"
                    radius="0.001">
            <edge equality="true" solref="0.005 1" solimp="0.9 0.99 0.01 0.5 2"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.01,
      qvel_noise=0.2,
      nworld=2,
    )
    m.opt.warn_overflow = 0
    params = ("flex_stiffness", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")
    rollout_cap = _Rollout(mjm, mjd, m, d, nstep=1, params=params)
    wq = rollout_cap.seed_qpos.numpy()
    wv = rollout_cap.seed_qvel.numpy()
    wq[0] = 0.0
    wv[0] = 0.0
    rollout_cap.seed_qpos.assign(wq)
    rollout_cap.seed_qvel.assign(wv)
    with wp.Tape() as tape_cap:
      mjw.step(m, rollout_cap.d[0], rollout_cap.d[1])
    tape_cap.zero()
    rollout_cap.d[-1].overflow.zero_()
    wp.copy(rollout_cap.d[-1].qpos.grad, rollout_cap.seed_qpos)
    wp.copy(rollout_cap.d[-1].qvel.grad, rollout_cap.seed_qvel)
    tape_cap.backward()
    ovf = rollout_cap.d[-1].overflow.numpy()
    self.assertEqual(int(ovf[0]) & int(OverflowType.ITERATIONS), 0)
    self.assertNotEqual(int(ovf[1]) & int(OverflowType.ITERATIONS), 0)
    for name in params:
      grad = getattr(m, name).grad.numpy()
      self.assertTrue(np.isfinite(grad).all(), msg=name)
      self.assertGreater(np.linalg.norm(grad), 0.0, msg=name)

    # Newton without equality rows uses direct Cholesky rather than PCG even at iterations=1:
    mjm_n, mjd_n, m_n, d_n = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="Newton" iterations="1" tolerance="1e-10">
          <flag contact="disable"/>
        </option>
        <worldbody>
          <flexcomp name="solid" type="grid" count="3 3 3" spacing="0.1 0.1 0.1" pos="0 0 1" dim="3" mass="1"
                    radius="0.001">
            <elasticity young="1e5" poisson="0.3" damping="0.02"/>
            <contact selfcollide="none"/>
          </flexcomp>
        </worldbody>
      </mujoco>
      """,
      qpos_noise=0.01,
      qvel_noise=0.2,
    )
    m_n.opt.warn_overflow = 0
    rollout_n = _Rollout(mjm_n, mjd_n, m_n, d_n, nstep=1, params=("flex_stiffness", "flex_damping"))
    rollout_n.backward()
    self.assertEqual(int(rollout_n.d[-1].overflow.numpy()[0]) & int(OverflowType.ITERATIONS), 0)
    self._check_inputs(rollout_n)
    self._assert_grad("newton_no_eq_damping", rollout_n.grad_param("flex_damping"), rollout_n.fd_param("flex_damping", 1e-7))
    stiff = rollout_n.mjc.flex_stiffness
    dir_k = np.where(np.arange(stiff.size) % FLEX_STIFFNESS_3D < 21, stiff, 0.0)
    fd_k = rollout_n.fd_param("flex_stiffness", eps=1e-6, direction=dir_k, world=0)
    self._assert_dir("newton_no_eq_stiffness", rollout_n.grad_param("flex_stiffness"), dir_k, fd_k)

    # 1D DER rod: NaN in d[0].plastic on world 0 isolates world 1 state/plastic grads while
    # shared flex_bending and flex_damping become NaN:
    mjm_1d, mjd_1d, m_1d, d_1d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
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
      """,
      nworld=2,
    )
    rng = np.random.default_rng(176)
    q0 = mjm_1d.qpos0[None] + 0.015 * rng.standard_normal((2, mjm_1d.nq))
    v0 = 0.2 * rng.standard_normal((2, mjm_1d.nv))
    q0, pl0 = _init_rod_plastic(mjm_1d, q0, v0)
    d_1d.qpos.assign(q0.astype(np.float32))
    d_1d.qvel.assign(v0.astype(np.float32))
    r1d = _Rollout(
      mjm_1d,
      mjd_1d,
      m_1d,
      d_1d,
      nstep=1,
      params=("flex_bending", "flex_damping"),
      perturb=False,
      plastic=pl0,
      loss_plastic=True,
    )
    pl_bad = pl0.copy()
    pl_bad[0, 0] = np.nan
    r1d.d[0].plastic.assign(pl_bad.astype(np.float32))
    r1d.backward()
    dq_1d = r1d.d[0].qpos.grad.numpy().astype(np.float64)
    dv_1d = r1d.d[0].qvel.grad.numpy().astype(np.float64)
    dpl_1d = r1d.d[0].plastic.grad.numpy().astype(np.float64)
    self.assertTrue(np.isnan(dq_1d[0]).all())
    self.assertTrue(np.isnan(dv_1d[0]).all())
    self.assertTrue(np.isnan(dpl_1d[0]).all())
    self.assertEqual(int(r1d.d[-1].overflow.numpy()[0]) & int(OverflowType.ITERATIONS), 0)
    self._assert_grad("1d_nan_w1_qpos", dq_1d[1], r1d.fd_input("qpos", 1))
    self._assert_grad("1d_nan_w1_qvel", dv_1d[1], r1d.fd_input("qvel", 1))
    dir_mask = np.zeros(mjm_1d.nplastic, dtype=bool)
    dir_mask[: 6 * int(m_1d.flex_rod_edgenum.numpy()[0])] = True
    self._assert_grad("1d_nan_w1_plastic", dpl_1d[1, dir_mask], r1d.fd_input("plastic", 1, mask=dir_mask)[dir_mask])
    param_mask, _ = _differentiable_bending(mjm_1d, m_1d)
    self.assertTrue(np.isnan(m_1d.flex_bending.grad.numpy()[param_mask]).all())
    self.assertTrue(np.isnan(m_1d.flex_damping.grad.numpy()[0]))

  @parameterized.parameters(
    ("box_chain", 1), ("box_chain", 2), ("box_chain_unanchored", 1), ("clamped_mount", 2), ("straight_zero_damp", 2)
  )
  def test_1d_open_chain(self, kind, nworld):
    """1D DER rod chains: curved box section, unanchored Mode 2/3, clamped mount, zero damp."""
    if kind == "straight_zero_damp":
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
          <worldbody>
            <flexcomp name="rod" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" pos="0 0 1" radius="0.01" dim="1" mass="0.1">
              <elasticity young="1e5" poisson="0.3" damping="0.0"/><contact selfcollide="none"/><pin id="0"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        qpos_noise=0.015,
        qvel_noise=0.2,
        nworld=nworld,
      )
      m.flex_damping.requires_grad = True
      rollout = _Rollout(mjm, mjd, m, d, nstep=3, params=("flex_bending",), loss_plastic=True)
      rollout.backward()
      self._check_inputs(rollout)
      self._check_params(rollout)
      # Right-hand 2nd-order C FD for flex_damping at 0 (use a damping > 0 copy so edge J exists):
      mjc_d = copy.deepcopy(
        mujoco.MjModel.from_xml_string(
          """
          <mujoco>
            <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
            <worldbody>
              <flexcomp name="rod" type="grid" count="5 1 1" spacing="0.1 0.1 0.1" pos="0 0 1" radius="0.01" dim="1" mass="0.1">
                <elasticity young="1e5" poisson="0.3" damping="0.02"/><contact selfcollide="none"/><pin id="0"/>
              </flexcomp>
            </worldbody>
          </mujoco>
          """
        )
      )
      mjc_d.opt.tolerance = 1e-13
      mjc_d.opt.iterations = 500
      mjd_d = mujoco.MjData(mjc_d)

      def _loss_d(val):
        mjc_d.flex_damping[:] = val
        tot = 0.0
        for w in range(nworld):
          mujoco.mj_resetData(mjc_d, mjd_d)
          mjd_d.qpos[:] = rollout.inputs["qpos"][w]
          mjd_d.qvel[:] = rollout.inputs["qvel"][w]
          mjd_d.plastic[:] = rollout.inputs["plastic"][w]
          mujoco.mj_step(mjc_d, mjd_d, 3)
          tot += rollout.wqpos[w] @ mjd_d.qpos + rollout.wqvel[w] @ mjd_d.qvel + rollout.wplastic[w] @ mjd_d.plastic
        return tot

      eps = 1e-6
      fd_d0 = (-3.0 * _loss_d(0.0) + 4.0 * _loss_d(eps) - _loss_d(2.0 * eps)) / (2.0 * eps)
      ad_d0 = float(m.flex_damping.grad.numpy()[0])
      self.assertLess(abs(ad_d0 - fd_d0) / abs(fd_d0), _REL_TOL)
      return

    if kind in ("box_chain", "box_chain_unanchored"):
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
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
        """,
        nworld=nworld,
      )
    else:
      mjm, mjd, m, d = test_data.fixture(
        xml="""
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
        """,
        nworld=nworld,
      )
    rng = np.random.default_rng(33 + nworld)
    q0 = mjm.qpos0[None] + 0.015 * rng.standard_normal((nworld, mjm.nq))
    v0 = 0.2 * rng.standard_normal((nworld, mjm.nv))
    unanchored = kind == "box_chain_unanchored"
    q0, pl0 = (q0, np.zeros((nworld, mjm.nplastic))) if unanchored else _init_rod_plastic(mjm, q0, v0)
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    nstep = 1 if unanchored else 3
    rollout = _Rollout(mjm, mjd, m, d, nstep, ("flex_bending", "flex_damping"), perturb=False, plastic=pl0, loss_plastic=True)
    rollout.backward()
    self._check_inputs(rollout)
    if not unanchored:
      self._check_plastic_in(rollout)
    self._check_params(rollout)

  @parameterized.product(kind=("circle", "star_eq"), nworld=(1, 2))
  def test_1d_non_chain_centerline(self, kind, nworld):
    """Non-chain 1D rods: closed circle hinge pairs and branched star with EqType.FLEX."""
    if kind == "circle":
      mjm, mjd, m, d = test_data.fixture(
        xml="""
        <mujoco>
          <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
          <worldbody>
            <flexcomp name="ring" type="circle" count="6 1 1" spacing="0.1 0.1 0.1" pos="0 0 1" radius="0.01" dim="1"
                      mass="0.1">
              <elasticity young="1e5" poisson="0.3" damping="0.02"/><contact selfcollide="none"/>
            </flexcomp>
          </worldbody>
        </mujoco>
        """,
        qpos_noise=0.015,
        qvel_noise=0.2,
        qfrc_noise=0.05,
        xfrc_noise=0.05,
        nworld=nworld,
      )
      params = ("flex_bending", "flex_damping")
      in_names = ("qpos", "qvel", "qfrc_applied", "xfrc_applied")
    else:
      mjm, mjd, m, d = test_data.fixture(
        xml="""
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
        """,
        qpos_noise=0.015,
        qvel_noise=0.2,
        nworld=nworld,
      )
      params = ("flex_bending", "flex_damping", "flexedge_length0", "eq_solref", "eq_solimp")
      in_names = ("qpos", "qvel")
    self.assertEqual(mjm.nplastic, 0)
    self.assertFalse(bool(m.flex_rod_is_chain.numpy().any()))
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=params)
    rollout.backward()
    self._check_inputs(rollout, names=in_names)
    self._check_params(rollout)

  @parameterized.product(solver=("CG", "NEWTON"), nworld=(1, 2))
  def test_1d_eq_and_mixed_3d(self, solver, nworld):
    """Coupled 3D elastic solid + two 1D DER rods (with EqType.FLEX and nonzero array offsets)."""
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
    # Override put_model's 1e-6 float32 tolerance clamp so CG converges to adjoint accuracy:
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
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, params=params, perturb=False, plastic=pl0, loss_plastic=True)
    rollout.backward()
    self._check_inputs(rollout)
    self._check_plastic_in(rollout)
    self._check_stiffness(rollout, snh=snh)
    self._check_params(rollout)

  @parameterized.parameters(1, 2)
  def test_1d_twist_applied_and_xquat(self, nworld):
    """qfrc_applied, xfrc_applied torque on twist HINGE bodies, and xquat output loss."""
    mjm, mjd, m, d = test_data.fixture(
      xml="""
      <mujoco>
        <option integrator="discrete" timestep="0.005" solver="CG"><flag contact="disable"/></option>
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
      """,
      nworld=nworld,
    )
    rng = np.random.default_rng(51 + nworld)
    q0 = mjm.qpos0[None] + 0.015 * rng.standard_normal((nworld, mjm.nq))
    v0 = 0.2 * rng.standard_normal((nworld, mjm.nv))
    q0, pl0 = _init_rod_plastic(mjm, q0, v0)
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    d.qfrc_applied.assign((0.05 * rng.standard_normal((nworld, mjm.nv))).astype(np.float32))
    d.xfrc_applied.assign((0.05 * rng.standard_normal((nworld, mjm.nbody, 6))).astype(np.float32))
    rollout = _Rollout(mjm, mjd, m, d, nstep=2, perturb=False, plastic=pl0, loss_plastic=True)
    rollout.backward()
    self._check_inputs(rollout, names=("qpos", "qvel", "qfrc_applied", "xfrc_applied"))
    twist_bodies = [int(mjm.jnt_bodyid[j]) for j in range(mjm.njnt) if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    self.assertNotEmpty(twist_bodies)
    xfrc_g = rollout.d[0].xfrc_applied.grad.numpy()
    self.assertGreater(max(np.linalg.norm(xfrc_g[:, b, 3:6]) for b in twist_bodies), 1e-4)

    # xquat output gradient on twist hinge body orientations:
    if nworld == 1:
      wxq = rng.standard_normal((1, mjm.nbody, 4))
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
      tape_xq.backward()
      np.testing.assert_array_equal(rollout.d[-1].xquat.grad.numpy(), 0.0)

      def _xq_loss(qp, qv):
        return float(rollout.loss(0, qpos=qp, qvel=qv) + np.sum(wxq[0] * rollout.mjd.xquat))

      dq_fd = _central(lambda x: _xq_loss(x, v0[0]), q0[0].copy(), np.full(mjm.nq, 1e-7))
      dv_fd = _central(lambda x: _xq_loss(q0[0], x), v0[0].copy(), np.full(mjm.nv, 1e-7 / mjm.opt.timestep))
      self._assert_grad("xquat_qpos", rollout.d[0].qpos.grad.numpy()[0], dq_fd)
      self._assert_grad("xquat_qvel", rollout.d[0].qvel.grad.numpy()[0], dv_fd)

  def test_1d_folded_and_long_rope(self):
    """180-deg folded fallback (mixed batch + kb0 slot 6) and 50-node sparse Cholesky tier."""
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
      nworld=2,
    )
    rng = np.random.default_rng(101)
    q0 = mjm.qpos0[None].repeat(2, axis=0)
    # World 0 folds vertex 2 back onto pinned vertex 0 (180-deg fold); world 1 stays smooth:
    q0[0, 0:3], q0[0, 3:6] = 0.0, np.array([-0.2, 0.0, 0.0])
    q0[0, 6:9], q0[0, 9:12] = np.array([-0.2, 0.1, 0.02]), np.array([-0.15, 0.2, 0.05])
    q0[1] += 0.015 * rng.standard_normal(mjm.nq)
    v0 = 0.2 * rng.standard_normal((2, mjm.nv))
    q0, pl0 = _init_rod_plastic(mjm, q0, v0, perturb_qpos=0.0)
    q0[1] += 0.01 * rng.standard_normal(mjm.nq)
    d.qpos.assign(q0.astype(np.float32))
    d.qvel.assign(v0.astype(np.float32))
    rollout = _Rollout(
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

    # 50-node rod with EqType.FLEX under Newton exercises the > 100-DOF sparse Cholesky tier:
    mjm_l, mjd_l, m_l, d_l = test_data.fixture(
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
      qpos_noise=0.005,
      qvel_noise=0.1,
    )
    self.assertGreater(mjm_l.nv, 100)
    params_l = ("flex_bending", "flex_damping", "eq_solref", "eq_solimp")
    rollout_l = _Rollout(mjm_l, mjd_l, m_l, d_l, nstep=2, params=params_l, loss_plastic=True)
    rollout_l.backward()
    dir_q, dir_v = rng.standard_normal(mjm_l.nq), rng.standard_normal(mjm_l.nv)
    fd_q = (
      rollout_l.loss(0, qpos=rollout_l.inputs["qpos"][0] + 1e-6 * dir_q)
      - rollout_l.loss(0, qpos=rollout_l.inputs["qpos"][0] - 1e-6 * dir_q)
    ) / 2e-6
    fd_v = (
      rollout_l.loss(0, qvel=rollout_l.inputs["qvel"][0] + 1e-5 * dir_v)
      - rollout_l.loss(0, qvel=rollout_l.inputs["qvel"][0] - 1e-5 * dir_v)
    ) / 2e-5
    self._assert_dir("rope50_qpos", rollout_l.d[0].qpos.grad.numpy()[0].astype(np.float64), dir_q, fd_q)
    self._assert_dir("rope50_qvel", rollout_l.d[0].qvel.grad.numpy()[0].astype(np.float64), dir_v, fd_v)
    pm_l, zm_l = _differentiable_bending(mjm_l, m_l)
    db_l = rollout_l.grad_param("flex_bending")
    np.testing.assert_array_equal(db_l[zm_l], 0.0)
    dir_b = np.where(pm_l, rng.standard_normal(mjm_l.flex_bending.size) * np.maximum(np.abs(mjm_l.flex_bending), 1e-3), 0.0)
    self._assert_dir("rope50_flex_bending", db_l, dir_b, rollout_l.fd_param("flex_bending", eps=1e-6, direction=dir_b))
    for p in ("flex_damping", "eq_solref", "eq_solimp"):
      self._assert_grad(f"rope50_{p}", rollout_l.grad_param(p), rollout_l.fd_param(p, 1e-7 if p == "flex_damping" else 1e-6))


if __name__ == "__main__":
  wp.init()
  absltest.main()
