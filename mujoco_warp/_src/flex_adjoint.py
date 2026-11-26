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
"""Analytic backward for the discrete step of stock 1D and 3D flex elasticity.

The discrete step with optional flex edge equalities (EqType.FLEX) solves, per world,

  A(q, p) a - b(q, v, p) - J(q)^T f(q, v, a) = 0,  v' = v + h a,  q' = q + h v'
  p' = T(q, p)

with the effective metric A = M + h^2 K(q, p) + h d D_f(q, p) and b = f_spring(q, p)
+ f_damper(q, v, p) + qfrc_applied + J_body^T xfrc_applied + const - h K(q, p) v, where d is
flex_damping, (K, D_f) are the cached stretch/bending/torsion Hessians (passive.flex_hessian,
passive.rod_stencil, passive._eval_rod_chains, derivative._eff_rod_*), (J, f) are the regularized
edge equality forces of constraint.make_constraint / regularize_constraint, and p = d.plastic
holds the time-parallel per-edge reference directors (t_e, u_e) and unwrapped reference twist
angles dpsi_h updated by forward._next_rod_twist for open 1D DER chains.

The reverse solves the symmetric adjoint system H lam = adj_a in _solve_adjoint_system (using the
forward's solver: matrix-free PCG/CG or Newton Cholesky) and accumulates
adj_theta = lam^T (db/dtheta - dA/dtheta a + d(J^T f)/dtheta) + adj_p'^T (dT/dtheta) in
_accumulate_flex_vjp by differentiating one scalar per 3D element, per 1D rod hinge, and per
active edge equality:

  - 3D tetrahedral solids (_flex3d_phi_default, _flex3d_phi_snh): H is not the force Jacobian —
    the default law clamps negative edge tension in H only, and 3D stable Neo-Hookean (SNH)
    elements project H to the PSD cone (differentiated via Daleckii-Krein on the analytic
    isotropic eigensystem).
  - 1D non-chain rods (_flex1d_centerline_phi, flex_rod_is_chain == False): 10-float rod_stencil
    records cover single hinges (v3 < 0, e.g. branched meshes; E = 0.5 k |kb|^2 straight or
    0.5 k (|kb| - kb0)^2 curved with smoothed s = sqrt(|kb|^2 + eps^2) and PSD-clamped Wk) and
    hinge pairs (v3 >= 0, e.g. closed rings; radial bending 0.5 w0 (ra - r0a)^2
    + 0.5 w1 (rb - r0b)^2 plus dihedral torsion 0.5 kt |R(dphi0) na - nb|^2 with
    (tc, ts) = (cos dphi0, sin dphi0)).
  - 1D open DER rod chains (flex_rod_is_chain == True): per-hinge energies are anisotropic bending
    0.5 sum_{s in {0,1}} [k1 (w1_s - w1_0)^2 + k2 (w2_s - w2_0)^2] on material directors
    (m1_s, m2_s) = R(theta_s) (u_s, t_s x u_s) and twist kt (theta_1 - theta_0 + dpsi_h)^2, plus
    bending and frame-indifferent torsional Rayleigh damping. The VJP splits into three blocks:
    1. _flex1d_chain_replay caches per-edge (t_e, u_e, tp_e, l_e, mode, anchored), chain flags
       (eval_chain_ok, ref_chain_ok, chain_has_ktheta), and the 2*pi unwrap shift hinge_dpsi_shift.
    2. _flex1d_chain_phi differentiates one scalar per hinge via Warp AD across bending (g_kb,
       Wk, Wd), material-frame twist spring (-grad), edge holonomy/transport forces (ge),
       twist-angle bending stiffness (ktheta), torsional coupling shift/metric (2 kt), torsional
       Rayleigh damping, vertex j_psi metric, and the unwrapped dpsi_h cotangent from d_out.plastic
       (or falls back to single-hinge rod_stencil when eval_chain_ok is False).
    3. _flex1d_chain_director_vjp adds d_out.plastic (t_e, u_e) cotangents onto (adj_edge_t,
       adj_edge_u) (or copies d_out.plastic.grad unchanged into d.plastic.grad when ref_chain_ok
       is False) and sweeps backwards e = nedge - 1 .. 0 through the 5 edge transport modes:
         mode 0 (static root/tail clamp): cotangents flow to t_e (vertex positions) only;
         mode 1 (d.plastic time-parallel anchor): cotangents flow to t_e and d.plastic.grad
           (with adj_edge_tp added to the anchored t_s slot);
         mode 2 (spatial transport from edge e - 1): cotangents flow to t_e and edge e - 1;
         mode 3 (qpos0 reference root transport): cotangents flow to t_e only;
         mode 4 (antipodal math.orthogonals fallback): cotangents flow to t_e via
           _adj_orthogonals_u.

Per open DER chain flex f (starting at padr = flex_plasticadr[f]), d.plastic stores
6 * nedge + nhinge floats: [padr + 6*e : +3] = t_e, [padr + 6*e + 3 : +6] = u_e, and
[padr + 6*nedge + h] = unwrapped reference twist dpsi_h.

Only models whose every moving DOF belongs to either a rooted 3-slider flex vertex body or a
rooted 1-DOF HINGE twist body of an open 1D DER rod chain (with static clamped ends) are
admitted, so the mass matrix, gravity and body/vertex translational/twist-axis Jacobians do not
depend on qpos.

Limits:
  - Piecewise-smooth clamps and forward gates make the step map piecewise smooth: the 3D tension
    clamp, 3D SNH PSD projection, 3D default-law explicit damper gate (passive._flex_elasticity
    applies the explicit damper force only when kD = flex_damping / timestep > 0, unlike MuJoCo C
    which has no kD > 0 gate), 1D curved-rod PSD clamp, 1D DER ktheta max(0, .), 1D dpsi 2*pi
    unwrapping, and the 1D DER torsional metric / vertex j_psi gates (derivative._eff_*_rod_twist,
    solver._add_rod_twist_metric_dense, passive._flex_rod_mul, and derivative._eff_flex_rod_stiff
    drop those metric terms when flex_damping <= -timestep so h^2 + h*d <= 0, while the velocity
    shift has no such gate). The reverse differentiates the exact branch the forward takes at the
    evaluation point: on a boundary (including rest states, flex_damping == 0 for a 3D default
    flex compiled with edge Jacobians, and flex_damping == -timestep for a 1D DER chain), it
    returns the one-sided derivative of the taken branch.
  - The position derivative of the SNH projection uses the analytic eigensystem of
    passive.snh_project, which is exact for an isotropic element metric only. Anisotropic SNH
    models and non-finite SNH metrics are rejected, as are flexes mixing the two laws: when
    first recorded, and on every eager recorded step while flex_stiffness requires a gradient
    on an SNH model (not during CUDA graph capture or replay). In-place edits of a
    flex_stiffness that is not differentiated, or on a model compiled without SNH elements, are
    not re-checked.
  - The model gate is cached per array identity: joint stiffness, damping, friction loss, limits,
    gravity compensation, or twist-hinge jnt_pos / body_ipos written in place after the first
    recorded step are not re-checked and give wrong gradients. Replace the array (or the Model)
    instead.
  - Accuracy follows the forward: float32 and iterative solves (eff_solve / CG) stopped at their
    respective tolerances, so gradients degrade with the stiffness to mass ratio like the step
    does. In particular, CG with EqType.FLEX on 1D rods achieves ~1e-3 parameter gradient accuracy
    (vs ~1e-5 to 1e-4 under Newton Cholesky).
  - Per-step flex adjoint scratch buffers are allocated inline rather than preallocated on
    BackwardContext.
"""

import dataclasses
import weakref
from typing import Any

import numpy as np
import warp as wp

from mujoco_warp._src import adjoint_util
from mujoco_warp._src import constraint
from mujoco_warp._src import derivative
from mujoco_warp._src import forward_adjoint
from mujoco_warp._src import math
from mujoco_warp._src import passive
from mujoco_warp._src import smooth
from mujoco_warp._src import solver
from mujoco_warp._src import support
from mujoco_warp._src.types import FLEX_STIFFNESS_3D
from mujoco_warp._src.types import H_ONE_TILE_MAX
from mujoco_warp._src.types import MJ_MAXIMP
from mujoco_warp._src.types import MJ_MINIMP
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import ROD_HINGE_SIZE
from mujoco_warp._src.types import BackwardContext
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import DisableBit
from mujoco_warp._src.types import EnableBit
from mujoco_warp._src.types import EqType
from mujoco_warp._src.types import JointType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import OverflowType
from mujoco_warp._src.types import SolverType
from mujoco_warp._src.types import mat43
from mujoco_warp._src.types import mat63
from mujoco_warp._src.types import mat66
from mujoco_warp._src.types import vec5
from mujoco_warp._src.types import vec6
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

# The element kernels differentiate through @wp.funcs defined here and in passive.
wp.set_module_options({"enable_backward": True})

# eff_solve stops at a relative residual of 1e-5. One refinement pass reaches the float32 floor.
_SOLVE_REFINEMENTS = 1
# Minimum relative residual tolerance for adjoint PCG convergence checks (above float32 noise).
_PCG_CONV_TOL_FLOOR = 1.0e-4
# Eigen-directions of an element Hessian: three stretch modes and three symmetric and skew pairs.
_SNH_MODES = 9
# Relative residual of the isotropic fit above which an SNH element metric is rejected. The qpos
# gradient error measured against MuJoCo C is about 0.3 times the largest residual, on uniform
# grids and on a sliver-heavy tetrahedral mesh alike. A compiled isotropic material is at 1e-8 on
# a regular grid, but float32 storage of flex_stiffness and flex_vert0 alone reaches 4e-5 on
# millimetre elements in a decimetre bounding box, so the tolerance sits above that.
_SNH_ISOTROPY_TOL = 1.0e-4

_PARAMETER_FIELDS = (
  "flex_stiffness",
  "flex_bending",
  "flex_damping",
  "flexedge_length0",
  "eq_solref",
  "eq_solimp",
)
# Mirrors of adjoint._STEP_OUT_FIELDS / _STEP_USER_FIELDS / _KINEMATICS_OUT_FIELDS (avoiding an
# import cycle with adjoint.py; pinned equal in flex_adjoint_test.py).
_STEP_OUT_FIELDS = ("qpos", "qvel", "qacc", "act", "act_dot", "plastic")
_USER_FIELDS = ("ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat")
_KINEMATICS_OUT_FIELDS = ("site_xpos", "xpos", "xquat")
_UNSUPPORTED_USER_FIELDS = ("ctrl", "mocap_pos", "mocap_quat")


class vec9f(wp.types.vector(length=9, dtype=float)):
  pass


class mat66d(wp.types.matrix(shape=(6, 6), dtype=wp.float64)):
  pass


vec9 = vec9f


@wp.func
def _rows4(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3) -> mat43:
  return mat43(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], d[0], d[1], d[2])


@wp.func
def _rows6(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3, e: wp.vec3, f: wp.vec3) -> mat63:
  return mat63(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], d[0], d[1], d[2], e[0], e[1], e[2], f[0], f[1], f[2])


@wp.func
def _edges(v: mat43) -> mat63:
  """Edge differences of per-vertex vectors, in passive.stretch_edge_endpoints(3) order."""
  return _rows6(v[0] - v[1], v[1] - v[2], v[2] - v[0], v[2] - v[3], v[0] - v[3], v[1] - v[3])


@wp.func
def _edge_dot(a: mat63, b: mat63) -> vec6:
  return vec6(
    wp.dot(a[0], b[0]), wp.dot(a[1], b[1]), wp.dot(a[2], b[2]), wp.dot(a[3], b[3]), wp.dot(a[4], b[4]), wp.dot(a[5], b[5])
  )


@wp.func
def _col_prod(r: mat63, i: int, j: int) -> vec6:
  return vec6(r[0, i] * r[0, j], r[1, i] * r[1, j], r[2, i] * r[2, j], r[3, i] * r[3, j], r[4, i] * r[4, j], r[5, i] * r[5, j])


@wp.func
def _max0(v: vec6) -> vec6:
  return vec6(wp.max(v[0], 0.0), wp.max(v[1], 0.0), wp.max(v[2], 0.0), wp.max(v[3], 0.0), wp.max(v[4], 0.0), wp.max(v[5], 0.0))


@wp.func
def _max_minval(v: vec6) -> vec6:
  return vec6(
    wp.max(v[0], MJ_MINVAL),
    wp.max(v[1], MJ_MINVAL),
    wp.max(v[2], MJ_MINVAL),
    wp.max(v[3], MJ_MINVAL),
    wp.max(v[4], MJ_MINVAL),
    wp.max(v[5], MJ_MINVAL),
  )


@wp.func
def _max0(v: wp.vec3) -> wp.vec3:
  return wp.vec3(wp.max(v[0], 0.0), wp.max(v[1], 0.0), wp.max(v[2], 0.0))


@wp.func
def _metric6(
  # Model:
  flex_stiffness: wp.array[float],
  # In:
  stiffness_adr: int,
) -> mat66:
  """Edge metric of passive.stretch_metric, unpacked without loops so the reverse is exact."""
  k00 = flex_stiffness[stiffness_adr]
  k01 = flex_stiffness[stiffness_adr + 1]
  k02 = flex_stiffness[stiffness_adr + 2]
  k03 = flex_stiffness[stiffness_adr + 3]
  k04 = flex_stiffness[stiffness_adr + 4]
  k05 = flex_stiffness[stiffness_adr + 5]
  k11 = flex_stiffness[stiffness_adr + 6]
  k12 = flex_stiffness[stiffness_adr + 7]
  k13 = flex_stiffness[stiffness_adr + 8]
  k14 = flex_stiffness[stiffness_adr + 9]
  k15 = flex_stiffness[stiffness_adr + 10]
  k22 = flex_stiffness[stiffness_adr + 11]
  k23 = flex_stiffness[stiffness_adr + 12]
  k24 = flex_stiffness[stiffness_adr + 13]
  k25 = flex_stiffness[stiffness_adr + 14]
  k33 = flex_stiffness[stiffness_adr + 15]
  k34 = flex_stiffness[stiffness_adr + 16]
  k35 = flex_stiffness[stiffness_adr + 17]
  k44 = flex_stiffness[stiffness_adr + 18]
  k45 = flex_stiffness[stiffness_adr + 19]
  k55 = flex_stiffness[stiffness_adr + 20]
  return mat66(
    k00, k01, k02, k03, k04, k05,
    k01, k11, k12, k13, k14, k15,
    k02, k12, k22, k23, k24, k25,
    k03, k13, k23, k33, k34, k35,
    k04, k14, k24, k34, k44, k45,
    k05, k15, k25, k35, k45, k55,
  )  # fmt: skip


@wp.func
def _det3(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> float:
  return wp.dot(a, wp.cross(b, c))


@wp.func
def _snh_cubic_jvp(s: vec6, w: vec6, gamma: float) -> vec6:
  """Derivative of passive._snh_cubic along w, the column action of passive._snh_cubic_metric."""
  a = s[0]
  b = s[2]
  c = s[4]
  d = 0.5 * (s[0] + s[2] - s[1])
  e = 0.5 * (s[0] + s[4] - s[5])
  f = 0.5 * (s[2] + s[4] - s[3])
  h0 = w[0]
  h1 = w[2]
  h2 = w[4]
  h3 = 0.5 * (w[0] + w[2] - w[1])
  h4 = 0.5 * (w[0] + w[4] - w[5])
  h5 = 0.5 * (w[2] + w[4] - w[3])
  dc0 = h1 * c + b * h2 - 2.0 * f * h5
  dc1 = h0 * c + a * h2 - 2.0 * e * h4
  dc2 = h0 * b + a * h1 - 2.0 * d * h3
  dc3 = h4 * f + e * h5 - h2 * d - c * h3
  dc4 = h3 * f + d * h5 - h1 * e - b * h4
  dc5 = h3 * e + d * h4 - h0 * f - a * h5
  scale = 2.0 * gamma
  return vec6(
    scale * (dc0 + dc3 + dc4),
    -scale * dc3,
    scale * (dc1 + dc3 + dc5),
    -scale * dc5,
    scale * (dc2 + dc4 + dc5),
    -scale * dc4,
  )


@wp.func
def _snh_tension(metric: mat66, s: vec6, gamma: float) -> vec6:
  return passive._snh_cubic(metric * s, s, gamma)


@wp.func
def _snh_metric_mul(metric: mat66, s: vec6, gamma: float, w: vec6) -> vec6:
  """Applies d(tension)/d(elongation), the edge metric plus the cubic term."""
  return metric * w + _snh_cubic_jvp(s, w, gamma)


@wp.func
def _vol_d1(g: mat63, da: mat63) -> float:
  """First directional derivative of det(x1 - x0, x2 - x0, x3 - x0)."""
  a = -g[0]
  b = g[2]
  c = -g[4]
  return _det3(-da[0], b, c) + _det3(a, da[2], c) + _det3(a, b, -da[4])


@wp.func
def _vol_d2(g: mat63, da: mat63, db: mat63) -> float:
  """Second directional derivative of det(x1 - x0, x2 - x0, x3 - x0)."""
  a = -g[0]
  b = g[2]
  c = -g[4]
  aa = -da[0]
  ba = da[2]
  ca = -da[4]
  ab = -db[0]
  bb = db[2]
  cb = -db[4]
  return _det3(aa, bb, c) + _det3(aa, b, cb) + _det3(ab, ba, c) + _det3(a, ba, cb) + _det3(ab, b, ca) + _det3(a, bb, ca)


@wp.func
def _snh_force_dot(metric: mat66, gamma: float, k22: float, k23: float, g: mat63, s: vec6, da: mat63) -> float:
  """Contracts the SNH spring force of passive._flex_elasticity with vertex vectors."""
  tension = _snh_tension(metric, s, gamma)
  volume = k23 * _det3(-g[0], g[2], -g[4])
  return -wp.dot(tension, _edge_dot(g, da)) - 2.0 * k22 * (volume - 1.0) * k23 * _vol_d1(g, da)


@wp.func
def _snh_energy_d2(metric: mat66, gamma: float, k22: float, k23: float, g: mat63, s: vec6, da: mat63, db: mat63) -> float:
  """Second directional derivative of the SNH energy, i.e. minus the spring force Jacobian."""
  tension = _snh_tension(metric, s, gamma)
  ga = _edge_dot(g, da)
  gb = _edge_dot(g, db)
  val = 2.0 * wp.dot(ga, _snh_metric_mul(metric, s, gamma, gb)) + wp.dot(tension, _edge_dot(da, db))
  volume = k23 * _det3(-g[0], g[2], -g[4])
  dva = k23 * _vol_d1(g, da)
  dvb = k23 * _vol_d1(g, db)
  return val + 2.0 * k22 * (dva * dvb + (volume - 1.0) * k23 * _vol_d2(g, da, db))


@wp.func
def _snh_spectrum(
  metric: mat66, gamma: float, k22: float, s: vec6, sigma: wp.vec3, r: mat63
) -> tuple[wp.mat33, wp.vec3, wp.vec3]:
  """Unclamped stretch block and twist/flip eigenvalues of passive.snh_project.

  r holds the rest edges in the frame of the right singular vectors.
  """
  tension = _snh_tension(metric, s, gamma)
  sq0 = _col_prod(r, 0, 0)
  sq1 = _col_prod(r, 1, 1)
  sq2 = _col_prod(r, 2, 2)
  prod0 = _snh_metric_mul(metric, s, gamma, sq0)
  prod1 = _snh_metric_mul(metric, s, gamma, sq1)
  prod2 = _snh_metric_mul(metric, s, gamma, sq2)
  geo = wp.vec3(wp.dot(tension, sq0), wp.dot(tension, sq1), wp.dot(tension, sq2))

  volume_stiffness = 2.0 * k22
  pressure = volume_stiffness * (sigma[0] * sigma[1] * sigma[2] - 1.0)
  cof = wp.vec3(sigma[1] * sigma[2], sigma[0] * sigma[2], sigma[0] * sigma[1])

  a00 = 2.0 * sigma[0] * sigma[0] * wp.dot(sq0, prod0) + volume_stiffness * cof[0] * cof[0] + geo[0]
  a11 = 2.0 * sigma[1] * sigma[1] * wp.dot(sq1, prod1) + volume_stiffness * cof[1] * cof[1] + geo[1]
  a22 = 2.0 * sigma[2] * sigma[2] * wp.dot(sq2, prod2) + volume_stiffness * cof[2] * cof[2] + geo[2]
  a01 = 2.0 * sigma[0] * sigma[1] * wp.dot(sq0, prod1) + volume_stiffness * cof[0] * cof[1] + pressure * sigma[2]
  a02 = 2.0 * sigma[0] * sigma[2] * wp.dot(sq0, prod2) + volume_stiffness * cof[0] * cof[2] + pressure * sigma[1]
  a12 = 2.0 * sigma[1] * sigma[2] * wp.dot(sq1, prod2) + volume_stiffness * cof[1] * cof[2] + pressure * sigma[0]
  stretch = wp.mat33(a00, a01, a02, a01, a11, a12, a02, a12, a22)

  dir01 = _col_prod(r, 0, 1)
  dir02 = _col_prod(r, 0, 2)
  dir12 = _col_prod(r, 1, 2)
  mat01 = wp.dot(dir01, _snh_metric_mul(metric, s, gamma, dir01))
  mat02 = wp.dot(dir02, _snh_metric_mul(metric, s, gamma, dir02))
  mat12 = wp.dot(dir12, _snh_metric_mul(metric, s, gamma, dir12))
  geo01 = 0.5 * (geo[0] + geo[1])
  geo02 = 0.5 * (geo[0] + geo[2])
  geo12 = 0.5 * (geo[1] + geo[2])
  sum01 = sigma[0] + sigma[1]
  sum02 = sigma[0] + sigma[2]
  sum12 = sigma[1] + sigma[2]
  dif01 = sigma[0] - sigma[1]
  dif02 = sigma[0] - sigma[2]
  dif12 = sigma[1] - sigma[2]
  symmetric = wp.vec3(
    sum01 * sum01 * mat01 + geo01 - pressure * sigma[2],
    sum02 * sum02 * mat02 + geo02 - pressure * sigma[1],
    sum12 * sum12 * mat12 + geo12 - pressure * sigma[0],
  )
  skew = wp.vec3(
    dif01 * dif01 * mat01 + geo01 + pressure * sigma[2],
    dif02 * dif02 * mat02 + geo02 + pressure * sigma[1],
    dif12 * dif12 * mat12 + geo12 + pressure * sigma[0],
  )
  return stretch, symmetric, skew


@wp.func
def _snh_projected_form(stretch: wp.mat33, symmetric: wp.vec3, skew: wp.vec3, a: wp.mat33, b: wp.mat33) -> float:
  """Bilinear form of passive.snh_projected_block summed over an element.

  a and b are the two vertex fields mapped to deformation gradient increments and rotated to the
  singular frame, U^T (sum_i a_i grad_i^T) V.
  """
  val = wp.dot(wp.vec3(a[0, 0], a[1, 1], a[2, 2]), stretch * wp.vec3(b[0, 0], b[1, 1], b[2, 2]))
  val += 0.5 * symmetric[0] * (a[0, 1] + a[1, 0]) * (b[0, 1] + b[1, 0])
  val += 0.5 * symmetric[1] * (a[0, 2] + a[2, 0]) * (b[0, 2] + b[2, 0])
  val += 0.5 * symmetric[2] * (a[1, 2] + a[2, 1]) * (b[1, 2] + b[2, 1])
  val += 0.5 * skew[0] * (a[0, 1] - a[1, 0]) * (b[0, 1] - b[1, 0])
  val += 0.5 * skew[1] * (a[0, 2] - a[2, 0]) * (b[0, 2] - b[2, 0])
  val += 0.5 * skew[2] * (a[1, 2] - a[2, 1]) * (b[1, 2] - b[2, 1])
  return val


@wp.func
def _grad_increment(e: mat63, grad0: wp.vec3, grad1: wp.vec3, grad2: wp.vec3) -> wp.mat33:
  """Deformation gradient increment of a vertex field given its edge differences."""
  return -wp.outer(e[0], grad0) + wp.outer(e[2], grad1) - wp.outer(e[4], grad2)


@wp.func
def _clamp_gap(a: float, b: float) -> float:
  """One minus the divided difference of max(0, x) between eigenvalues a and b."""
  if a >= 0.0 and b >= 0.0:
    return 0.0
  if a < 0.0 and b < 0.0:
    return 1.0
  hi = wp.max(a, b)
  lo = wp.min(a, b)
  return -lo / (hi - lo)


@wp.func
def _psd_clamp(A: wp.mat33) -> wp.mat33:
  """PSD projection of the stretch block, as in passive.snh_project."""
  if passive._snh_positive3(A):
    return A
  eig, Q = passive._snh_eigen3(A)
  D = wp.mat33(wp.max(eig[0], 0.0), 0.0, 0.0, 0.0, wp.max(eig[1], 0.0), 0.0, 0.0, 0.0, wp.max(eig[2], 0.0))
  return Q * D * wp.transpose(Q)


@wp.func_grad(_psd_clamp)
def _adj_psd_clamp(A: wp.mat33, ret_bar: wp.mat33):
  # Daleckii-Krein: the reverse of a spectral function scales the eigenbasis cotangent by divided
  # differences, which stay bounded at repeated eigenvalues.
  if passive._snh_positive3(A):
    wp.adjoint[A] += ret_bar
    return
  eig, Q = passive._snh_eigen3(A)
  M = wp.transpose(Q) * ret_bar * Q
  for i in range(3):
    for j in range(3):
      M[i, j] = M[i, j] * (1.0 - _clamp_gap(eig[i], eig[j]))
  wp.adjoint[A] += Q * M * wp.transpose(Q)


@wp.func
def _svd_frozen(F: wp.mat33) -> tuple[wp.mat33, wp.vec3, wp.mat33]:
  U, sigma, V = passive._snh_svd(F)
  return U, sigma, V


@wp.func_grad(_svd_frozen)
def _adj_svd_frozen(F: wp.mat33, u_bar: wp.mat33, sigma_bar: wp.vec3, v_bar: wp.mat33):
  # Held fixed: the element kernel treats the singular frame as data.
  wp.adjoint[F] += wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.func
def _eigen_frozen(A: wp.mat33) -> tuple[wp.vec3, wp.mat33]:
  eig, Q = passive._snh_eigen3(A)
  return eig, Q


@wp.func_grad(_eigen_frozen)
def _adj_eigen_frozen(A: wp.mat33, eig_bar: wp.vec3, q_bar: wp.mat33):
  # Held fixed: only used to weight frozen directions.
  wp.adjoint[A] += wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.func
def _mode(Q: wp.mat33, m: int) -> wp.mat33:
  """Unit eigen-direction m of the element Hessian in the singular frame.

  Modes 0-2 are the stretch block eigenvectors, 3-5 the symmetric and 6-8 the skew pair modes.
  """
  h = 0.7071067811865476
  if m < 3:
    return wp.mat33(Q[0, m], 0.0, 0.0, 0.0, Q[1, m], 0.0, 0.0, 0.0, Q[2, m])
  if m == 3:
    return wp.mat33(0.0, h, 0.0, h, 0.0, 0.0, 0.0, 0.0, 0.0)
  if m == 4:
    return wp.mat33(0.0, 0.0, h, 0.0, 0.0, 0.0, h, 0.0, 0.0)
  if m == 5:
    return wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, h, 0.0, h, 0.0)
  if m == 6:
    return wp.mat33(0.0, h, 0.0, -h, 0.0, 0.0, 0.0, 0.0, 0.0)
  if m == 7:
    return wp.mat33(0.0, 0.0, h, 0.0, 0.0, 0.0, -h, 0.0, 0.0)
  return wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, h, 0.0, -h, 0.0)


@wp.func
def _mode_coefficients(Q: wp.mat33, a: wp.mat33) -> vec9:
  return vec9(
    wp.ddot(_mode(Q, 0), a),
    wp.ddot(_mode(Q, 1), a),
    wp.ddot(_mode(Q, 2), a),
    wp.ddot(_mode(Q, 3), a),
    wp.ddot(_mode(Q, 4), a),
    wp.ddot(_mode(Q, 5), a),
    wp.ddot(_mode(Q, 6), a),
    wp.ddot(_mode(Q, 7), a),
    wp.ddot(_mode(Q, 8), a),
  )


@wp.func
def _spectrum_frozen(
  metric: mat66, gamma: float, k22: float, s: vec6, sigma: wp.vec3, r: mat63
) -> tuple[wp.mat33, wp.vec3, wp.vec3]:
  stretch, symmetric, skew = _snh_spectrum(metric, gamma, k22, s, sigma, r)
  return stretch, symmetric, skew


@wp.func_grad(_spectrum_frozen)
def _adj_spectrum_frozen(
  metric: mat66,
  gamma: float,
  k22: float,
  s: vec6,
  sigma: wp.vec3,
  r: mat63,
  stretch_bar: wp.mat33,
  symmetric_bar: wp.vec3,
  skew_bar: wp.vec3,
):
  # Held fixed: only used to weight frozen directions.
  wp.adjoint[sigma] += wp.vec3(0.0, 0.0, 0.0)


@wp.func
def _clamp_directions(Q: wp.mat33, eig: vec9, alpha: vec9, beta: vec9, m: int, nmode: int) -> tuple[wp.mat33, wp.mat33]:
  """Frozen directions paired with clamped mode m in the Daleckii-Krein sum."""
  left = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  right = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  for n in range(nmode):
    gap = _clamp_gap(eig[m], eig[n])
    direction = _mode(Q, n)
    left += (gap * alpha[n]) * direction
    if eig[n] >= 0.0:
      right += (gap * beta[n]) * direction
  return left, right


@wp.func_grad(_clamp_directions)
def _adj_clamp_directions(
  Q: wp.mat33, eig: vec9, alpha: vec9, beta: vec9, m: int, nmode: int, left_bar: wp.mat33, right_bar: wp.mat33
):
  # Held fixed.
  wp.adjoint[Q] += wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.func
def _mode_edges(U: wp.mat33, direction: wp.mat33, r: mat63) -> mat63:
  """Edge differences of the vertex displacement that realises a singular-frame direction."""
  P = U * direction
  return _rows6(P * r[0], P * r[1], P * r[2], P * r[3], P * r[4], P * r[5])


@wp.func
def _snh_clamp_correction(
  # In:
  metric: mat66,
  gamma: float,
  k22: float,
  k23: float,
  g: mat63,
  s: vec6,
  U: wp.mat33,
  r: mat63,
  Q: wp.mat33,
  eig: vec9,
  alpha: vec9,
  beta: vec9,
  nmode: int,
) -> float:
  """Part of the energy Hessian removed by the PSD projection, with frozen eigen-directions.

  Its derivative in the live edge vectors g is the Daleckii-Krein derivative of the negative part
  of the Hessian contracted with the frozen coefficients alpha and beta.
  """
  # nmode is a runtime value so the loop is not unrolled; each pass only accumulates.
  val = float(0.0)
  for m in range(nmode):
    if eig[m] < 0.0:
      left, right = _clamp_directions(Q, eig, alpha, beta, m, nmode)
      own = _mode(Q, m)
      val += _snh_energy_d2(metric, gamma, k22, k23, g, s, _mode_edges(U, left, r), _mode_edges(U, beta[m] * own, r))
      val += _snh_energy_d2(metric, gamma, k22, k23, g, s, _mode_edges(U, alpha[m] * own, r), _mode_edges(U, right, r))
  return val


@wp.func
def _phi_default(
  # In:
  metric: mat66,
  g: mat63,
  s: vec6,
  rate_mask: vec6,
  dv: mat63,
  dlam: mat63,
  dacc: mat63,
  damping: float,
  timestep: float,
) -> float:
  """lam^T (b - A a) of one element for the default (metric) law.

  g, dv, dlam and dacc are the edge differences of vertex positions, velocities, the adjoint
  solution and the acceleration; s is the squared-length elongation.
  """
  tension = metric * s
  glam = _edge_dot(g, dlam)

  # damper of passive._flex_elasticity: elongation rate d * ldot * (2 l - h * ldot) per edge.
  # passive._flex_elasticity gates the explicit damper force strictly on kD = d / h > 0.
  stretch_rate = vec6(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  if damping > 0.0 and timestep > 0.0:
    rate = wp.cw_mul(_edge_dot(g, dv), rate_mask)
    lsq = _edge_dot(g, g)
    stretch_rate = damping * (2.0 * rate - timestep * wp.cw_div(wp.cw_mul(rate, rate), _max_minval(lsq)))
  phi = -wp.dot(tension + metric * stretch_rate, glam)

  # effective metric and velocity shift share the Hessian of passive.stretch_stiffness_block
  du = (timestep * timestep + timestep * damping) * dacc + timestep * dv
  phi -= 2.0 * wp.dot(glam, metric * _edge_dot(g, du)) + wp.dot(_max0(tension), _edge_dot(dlam, du))
  return phi


@wp.func
def _phi_snh(
  # In:
  metric: mat66,
  gamma: float,
  k22: float,
  k23: float,
  x: mat43,
  xdot: mat43,
  damping: float,
  metric_c: mat66,
  gamma_c: float,
  k22_c: float,
  k23_c: float,
  x_c: mat43,
  xdot_c: mat43,
  damping_c: float,
  lam: mat43,
  acc: mat43,
  len0sq: vec6,
  len0sq_c: vec6,
  rest0: wp.vec3,
  rest1: wp.vec3,
  rest2: wp.vec3,
  timestep: float,
  nmode: int,
) -> float:
  """lam^T (b - A a) of one stable Neo-Hookean element.

  Arguments suffixed _c are copies held fixed by the reverse.

  The projected Hessian is differentiated in two parts that sum to its total derivative: stiffness,
  rest length, velocity and damping through the forward's projection formula at a frozen position,
  and position through the energy's third derivative weighted by the frozen projection.
  """
  dlam = _edges(lam)

  # spring force, live in position, rest length and stiffness
  g = _edges(x)
  s = _edge_dot(g, g) - len0sq
  phi = _snh_force_dot(metric, gamma, k22, k23, g, s, dlam)

  # frozen singular frame of the deformation gradient
  g_c = _edges(x_c)
  s_c = _edge_dot(g_c, g_c) - len0sq
  grad0_c = wp.cross(rest1, rest2) * k23_c
  grad1_c = wp.cross(rest2, rest0) * k23_c
  grad2_c = wp.cross(rest0, rest1) * k23_c
  U, sigma_c, V = _svd_frozen(_grad_increment(g_c, grad0_c, grad1_c, grad2_c))
  UT = wp.transpose(U)
  VT = wp.transpose(V)
  r = _edges(_rows4(wp.vec3(0.0, 0.0, 0.0), VT * rest0, VT * rest1, VT * rest2))

  # projected Hessian form at the frozen position: effective metric, shift, and Rayleigh damper.
  # The deformation gradient is linear in k23, so the singular values scale and the frame is fixed.
  # passive._flex_stretch_mul_scale drops the Rayleigh damper (s1_in == 0) when timestep <= 0.
  damping_rayleigh = damping if timestep > 0.0 else 0.0
  du = _edges((timestep * timestep + timestep * damping) * acc + (timestep + damping_rayleigh) * xdot)
  grad0 = wp.cross(rest1, rest2) * k23
  grad1 = wp.cross(rest2, rest0) * k23
  grad2 = wp.cross(rest0, rest1) * k23
  sigma_scale = k23 / k23_c if k23_c != 0.0 else 0.0
  stretch, symmetric, skew = _snh_spectrum(metric, gamma, k22, s_c, sigma_c * sigma_scale, r)
  lam_hat = UT * _grad_increment(dlam, grad0, grad1, grad2) * V
  u_hat = UT * _grad_increment(du, grad0, grad1, grad2) * V
  phi -= _snh_projected_form(_psd_clamp(stretch), _max0(symmetric), _max0(skew), lam_hat, u_hat)

  # position derivative of the same form: unprojected energy Hessian minus the clamped part
  damping_rayleigh_c = damping_c if timestep > 0.0 else 0.0
  du_c = _edges((timestep * timestep + timestep * damping_c) * acc + (timestep + damping_rayleigh_c) * xdot_c)
  s_pos = _edge_dot(g, g) - len0sq_c
  s_c_frozen = _edge_dot(g_c, g_c) - len0sq_c
  phi -= _snh_energy_d2(metric_c, gamma_c, k22_c, k23_c, g, s_pos, dlam, du_c)
  stretch_c, symmetric_c, skew_c = _spectrum_frozen(metric_c, gamma_c, k22_c, s_c_frozen, sigma_c, r)
  clamped = (
    not passive._snh_positive3(stretch_c)
    or symmetric_c[0] < 0.0
    or symmetric_c[1] < 0.0
    or symmetric_c[2] < 0.0
    or skew_c[0] < 0.0
    or skew_c[1] < 0.0
    or skew_c[2] < 0.0
  )
  if clamped:
    eig3, Q = _eigen_frozen(stretch_c)
    eig = vec9(eig3[0], eig3[1], eig3[2], symmetric_c[0], symmetric_c[1], symmetric_c[2], skew_c[0], skew_c[1], skew_c[2])
    alpha = _mode_coefficients(Q, UT * _grad_increment(dlam, grad0_c, grad1_c, grad2_c) * V)
    beta = _mode_coefficients(Q, UT * _grad_increment(du_c, grad0_c, grad1_c, grad2_c) * V)
    phi += _snh_clamp_correction(metric_c, gamma_c, k22_c, k23_c, g, s_pos, U, r, Q, eig, alpha, beta, nmode)
  return phi


@wp.func
def _elem_len0sq(
  # Model:
  flex_elemedge: wp.array[int],
  flexedge_length0: wp.array[float],
  # In:
  edge_adr: int,
  elemedge_adr: int,
) -> vec6:
  l0 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr]]
  l1 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr + 1]]
  l2 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr + 2]]
  l3 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr + 3]]
  l4 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr + 4]]
  l5 = flexedge_length0[edge_adr + flex_elemedge[elemedge_adr + 5]]
  return vec6(l0 * l0, l1 * l1, l2 * l2, l3 * l3, l4 * l4, l5 * l5)


@wp.func
def _elem_rate_mask(
  # Model:
  flex_elemedge: wp.array[int],
  flexedge_J_rownnz: wp.array[int],
  # In:
  edge_adr: int,
  elemedge_adr: int,
) -> vec6:
  """One for edges whose velocity smooth._flex_edges computes, zero without an edge Jacobian."""
  return vec6(
    wp.where(flexedge_J_rownnz[edge_adr + flex_elemedge[elemedge_adr]] > 0, 1.0, 0.0),
    wp.where(flexedge_J_rownnz[edge_adr + flex_elemedge[elemedge_adr + 1]] > 0, 1.0, 0.0),
    wp.where(flexedge_J_rownnz[edge_adr + flex_elemedge[elemedge_adr + 2]] > 0, 1.0, 0.0),
    wp.where(flexedge_J_rownnz[edge_adr + flex_elemedge[elemedge_adr + 3]] > 0, 1.0, 0.0),
    wp.where(flexedge_J_rownnz[edge_adr + flex_elemedge[elemedge_adr + 4]] > 0, 1.0, 0.0),
    wp.where(flexedge_J_rownnz[edge_adr + flex_elemedge[elemedge_adr + 5]] > 0, 1.0, 0.0),
  )


@wp.func
def _elem_rows(
  # In:
  vec: wp.array2d[wp.vec3],
  worldid: int,
  verts: wp.vec4i,
) -> mat43:
  return _rows4(vec[worldid, verts[0]], vec[worldid, verts[1]], vec[worldid, verts[2]], vec[worldid, verts[3]])


# The element kernels are separate modules: a model compiles only the law it uses.
@wp.kernel(module="unique", enable_backward=True)
def _flex3d_phi_default(
  # Model:
  opt_timestep: wp.array[float],
  flex_dim: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_elemedgeadr: wp.array[int],
  flex_elem: wp.array[int],
  flex_elemedge: wp.array[int],
  flexedge_length0: wp.array[float],
  flex_stiffness: wp.array[float],
  flex_damping: wp.array[float],
  flex_rigid: wp.array[bool],
  flexedge_J_rownnz: wp.array[int],
  flex_elemflexid: wp.array[int],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  vert_vel: wp.array2d[wp.vec3],
  vert_lam: wp.array2d[wp.vec3],
  vert_acc: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array2d[float],
):
  worldid, elemid = wp.tid()
  f = flex_elemflexid[elemid]
  if flex_dim[f] != 3 or flex_rigid[f]:
    return
  stiffness_adr_base = flex_stiffnessadr[f]
  if stiffness_adr_base < 0:
    return
  # MuJoCo convention: a zero first entry disables stretch stiffness for the whole flex
  if flex_stiffness[stiffness_adr_base] == 0.0:
    return
  local_elemid = elemid - flex_elemadr[f]
  stiffness_adr = stiffness_adr_base + local_elemid * wp.static(FLEX_STIFFNESS_3D)
  if flex_stiffness[stiffness_adr + 21] != 0.0:
    return

  timestep = opt_timestep[worldid % opt_timestep.shape[0]]
  vbase = flex_vertadr[f]
  elem_adr = flex_elemdataadr[f] + local_elemid * 4
  verts = wp.vec4i(
    vbase + flex_elem[elem_adr],
    vbase + flex_elem[elem_adr + 1],
    vbase + flex_elem[elem_adr + 2],
    vbase + flex_elem[elem_adr + 3],
  )
  edge_adr = flex_edgeadr[f]
  elemedge_adr = flex_elemedgeadr[f] + local_elemid * 6

  g = _edges(_elem_rows(vert_pos, worldid, verts))
  phi_out[worldid, elemid] = _phi_default(
    _metric6(flex_stiffness, stiffness_adr),
    g,
    _edge_dot(g, g) - _elem_len0sq(flex_elemedge, flexedge_length0, edge_adr, elemedge_adr),
    _elem_rate_mask(flex_elemedge, flexedge_J_rownnz, edge_adr, elemedge_adr),
    _edges(_elem_rows(vert_vel, worldid, verts)),
    _edges(_elem_rows(vert_lam, worldid, verts)),
    _edges(_elem_rows(vert_acc, worldid, verts)),
    flex_damping[f],
    timestep,
  )


@wp.kernel(module="unique", enable_backward=True)
def _flex3d_phi_snh(
  # Model:
  opt_timestep: wp.array[float],
  flex_dim: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_elemedgeadr: wp.array[int],
  flex_elem: wp.array[int],
  flex_elemedge: wp.array[int],
  flex_vert0: wp.array[wp.vec3],
  flexedge_length0: wp.array[float],
  flex_size: wp.array[wp.vec3],
  flex_stiffness: wp.array[float],
  flex_damping: wp.array[float],
  flex_rigid: wp.array[bool],
  flex_elemflexid: wp.array[int],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  vert_vel: wp.array2d[wp.vec3],
  vert_pos_frozen: wp.array2d[wp.vec3],
  vert_vel_frozen: wp.array2d[wp.vec3],
  stiffness_frozen: wp.array[float],
  damping_frozen: wp.array[float],
  length0_frozen: wp.array[float],
  vert_lam: wp.array2d[wp.vec3],
  vert_acc: wp.array2d[wp.vec3],
  nmode: int,
  # Out:
  phi_out: wp.array2d[float],
):
  worldid, elemid = wp.tid()
  f = flex_elemflexid[elemid]
  if flex_dim[f] != 3 or flex_rigid[f]:
    return
  stiffness_adr_base = flex_stiffnessadr[f]
  if stiffness_adr_base < 0:
    return
  # MuJoCo convention: a zero first entry disables stretch stiffness for the whole flex
  if stiffness_frozen[stiffness_adr_base] == 0.0:
    return
  local_elemid = elemid - flex_elemadr[f]
  stiffness_adr = stiffness_adr_base + local_elemid * wp.static(FLEX_STIFFNESS_3D)
  if stiffness_frozen[stiffness_adr + 21] == 0.0:
    return

  timestep = opt_timestep[worldid % opt_timestep.shape[0]]
  vbase = flex_vertadr[f]
  elem_adr = flex_elemdataadr[f] + local_elemid * 4
  verts = wp.vec4i(
    vbase + flex_elem[elem_adr],
    vbase + flex_elem[elem_adr + 1],
    vbase + flex_elem[elem_adr + 2],
    vbase + flex_elem[elem_adr + 3],
  )
  edge_adr = flex_edgeadr[f]
  elemedge_adr = flex_elemedgeadr[f] + local_elemid * 6

  # rest edges from vertex 0, as in passive.snh_project
  vert0 = flex_vert0[verts[0]]
  scale = 2.0 * flex_size[f]
  phi_out[worldid, elemid] = _phi_snh(
    _metric6(flex_stiffness, stiffness_adr),
    flex_stiffness[stiffness_adr + 21],
    flex_stiffness[stiffness_adr + 22],
    flex_stiffness[stiffness_adr + 23],
    _elem_rows(vert_pos, worldid, verts),
    _elem_rows(vert_vel, worldid, verts),
    flex_damping[f],
    _metric6(stiffness_frozen, stiffness_adr),
    stiffness_frozen[stiffness_adr + 21],
    stiffness_frozen[stiffness_adr + 22],
    stiffness_frozen[stiffness_adr + 23],
    _elem_rows(vert_pos_frozen, worldid, verts),
    _elem_rows(vert_vel_frozen, worldid, verts),
    damping_frozen[f],
    _elem_rows(vert_lam, worldid, verts),
    _elem_rows(vert_acc, worldid, verts),
    _elem_len0sq(flex_elemedge, flexedge_length0, edge_adr, elemedge_adr),
    _elem_len0sq(flex_elemedge, length0_frozen, edge_adr, elemedge_adr),
    wp.cw_mul(scale, flex_vert0[verts[1]] - vert0),
    wp.cw_mul(scale, flex_vert0[verts[2]] - vert0),
    wp.cw_mul(scale, flex_vert0[verts[3]] - vert0),
    timestep,
    nmode,
  )


@wp.func
def _eq_kbimp(
  # In:
  solref: wp.vec2,
  solimp: vec5,
  pos_imp: float,
) -> wp.vec3:
  """Constraint (k, b, imp) matching constraint._contact_kbimp for discrete equality rows.

  Evaluates the smooth interpolation at dmin == dmax (when width > MJ_MINVAL) rather than the
  0.5 * (dmin + dmax) fast path so derivatives with respect to (dmin, dmax) match MuJoCo C, while
  matching constraint._contact_kbimp's clamp to dmax when dmin > dmax and power > 1.
  """
  timeconst = solref[0]
  dampratio = solref[1]
  dmin = wp.clamp(solimp[0], MJ_MINIMP, MJ_MAXIMP)
  dmax = wp.clamp(solimp[1], MJ_MINIMP, MJ_MAXIMP)
  width_raw = solimp[2]
  width = wp.max(MJ_MINVAL, width_raw)
  mid = wp.clamp(solimp[3], MJ_MINIMP, MJ_MAXIMP)
  power = wp.max(1.0, solimp[4])

  dmax_sq = dmax * dmax
  if solref[0] <= 0.0:
    k = -solref[0] / wp.max(MJ_MINVAL, dmax_sq)
  else:
    k = 1.0 / wp.max(MJ_MINVAL, dmax_sq * timeconst * timeconst * dampratio * dampratio)
  if solref[1] <= 0.0:
    b = -solref[1] / wp.max(MJ_MINVAL, dmax)
  else:
    b = 2.0 / wp.max(MJ_MINVAL, dmax * timeconst)

  imp_x = wp.abs(pos_imp) / width
  if width_raw <= MJ_MINVAL:
    imp = 0.5 * (dmin + dmax)
  elif imp_x <= 0.0:
    imp = dmin
  elif imp_x >= 1.0:
    imp = dmax
  elif power == 1.0:
    imp = dmin + imp_x * (dmax - dmin)
  elif imp_x <= mid:
    imp_y = (1.0 / wp.pow(mid, power - 1.0)) * wp.pow(imp_x, power)
    if dmin > dmax:
      imp = dmax
    else:
      imp = dmin + imp_y * (dmax - dmin)
  else:
    imp_y = 1.0 - (1.0 / wp.pow(1.0 - mid, power - 1.0)) * wp.pow(1.0 - imp_x, power)
    if dmin > dmax:
      imp = dmax
    else:
      imp = dmin + imp_y * (dmax - dmin)

  return wp.vec3(k, b, imp)


@wp.kernel(module="unique", enable_backward=True)
def _flex_eq_phi(
  # Model:
  opt_timestep: wp.array[float],
  flex_vertadr: wp.array[int],
  flex_edgeadr: wp.array[int],
  flex_edgenum: wp.array[int],
  flex_edge: wp.array[wp.vec2i],
  flexedge_length0: wp.array[float],
  flexedge_invweight0: wp.array[float],
  eq_obj1id: wp.array[int],
  eq_solref: wp.array2d[wp.vec2],
  eq_solimp: wp.array2d[vec5],
  eq_flex_adr: wp.array[int],
  flexedge_efcadr: wp.array[int],
  # Data in:
  eq_active_in: wp.array2d[bool],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  vert_vel: wp.array2d[wp.vec3],
  vert_lam: wp.array2d[wp.vec3],
  vert_acc: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array3d[float],
):
  worldid, eqflexid, edgeid = wp.tid()
  eqid = eq_flex_adr[eqflexid]
  if not eq_active_in[worldid, eqid]:
    return
  f = eq_obj1id[eqid]
  edgeadr = flex_edgeadr[f]
  if edgeid < edgeadr or edgeid >= edgeadr + flex_edgenum[f]:
    return
  if flexedge_efcadr[edgeid] < 0:
    return

  vbase = flex_vertadr[f]
  v = flex_edge[edgeid]
  v0 = vbase + v[0]
  v1 = vbase + v[1]

  vec = vert_pos[worldid, v1] - vert_pos[worldid, v0]
  len_sq = wp.dot(vec, vec)
  # Zero-length edges have J = 0 in smooth._flex_edges; skip before sqrt to avoid Inf gradients.
  if len_sq <= MJ_MINVAL * MJ_MINVAL:
    return
  length = adjoint_util.safe_sqrt(len_sq)
  axis = vec / length

  pos = length - flexedge_length0[edgeid]
  vel = wp.dot(axis, vert_vel[worldid, v1] - vert_vel[worldid, v0])
  j_acc = wp.dot(axis, vert_acc[worldid, v1] - vert_acc[worldid, v0])
  j_lam = wp.dot(axis, vert_lam[worldid, v1] - vert_lam[worldid, v0])

  timestep = opt_timestep[worldid % opt_timestep.shape[0]]
  solref = eq_solref[worldid % eq_solref.shape[0], eqid]
  solimp = eq_solimp[worldid % eq_solimp.shape[0], eqid]
  kbimp = _eq_kbimp(solref, solimp, pos)
  k = kbimp[0]
  b = kbimp[1]
  imp = kbimp[2]

  invweight = flexedge_invweight0[edgeid]
  f_denom = 1.0 + timestep * b + timestep * timestep * k * imp
  R0 = wp.max(MJ_MINVAL, (1.0 - imp) * invweight / imp)
  Rmin = wp.max(MJ_MINVAL, (1.0 - MJ_MAXIMP) * invweight / MJ_MAXIMP)
  R = wp.max(R0 / f_denom, Rmin)
  D = 1.0 / R

  aref = (-k * imp * pos - (b + timestep * k * imp) * vel) / f_denom
  phi_out[worldid, eqflexid, edgeid] = -j_lam * D * (j_acc - aref)


@wp.func
def _rod_hinge_diff(xa: wp.vec3, xv: wp.vec3, xb: wp.vec3) -> tuple[bool, wp.vec3, wp.mat33, wp.mat33]:
  """Branch- and sqrt-safe passive._rod_hinge for Warp AD."""
  e0 = xv - xa
  e1 = xb - xv
  l0_sq = wp.dot(e0, e0)
  l1_sq = wp.dot(e1, e1)
  if l0_sq < MJ_MINVAL * MJ_MINVAL or l1_sq < MJ_MINVAL * MJ_MINVAL:
    return False, wp.vec3(0.0), wp.mat33(0.0), wp.mat33(0.0)
  l0 = adjoint_util.safe_sqrt(l0_sq)
  l1 = adjoint_util.safe_sqrt(l1_sq)
  denom = l0 * l1 + wp.dot(e0, e1)
  if denom < MJ_MINVAL:
    return False, wp.vec3(0.0), wp.mat33(0.0), wp.mat33(0.0)
  inv_denom = 1.0 / denom
  kb = (2.0 * inv_denom) * wp.cross(e0, e1)
  g0 = (l1 / l0) * e0 + e1
  g1 = (l0 / l1) * e1 + e0
  A0 = inv_denom * (-2.0 * wp.skew(e1) - wp.outer(kb, g0))
  A1 = inv_denom * (2.0 * wp.skew(e0) - wp.outer(kb, g1))
  return True, kb, A0, A1


@wp.func
def _rod_hinge_weights_diff(kb: wp.vec3, k: float, kb0: float) -> tuple[wp.vec3, wp.mat33, wp.mat33]:
  """Branch-safe passive._rod_hinge_weights avoiding 0/0 gradients at kb == 0 or kb0 == 0."""
  r2 = wp.dot(kb, kb)
  I3 = wp.identity(n=3, dtype=float)
  Wd = (2.0 * k) * I3
  nn = wp.mat33(0.0)
  r = float(0.0)
  has_r = r2 >= MJ_MINVAL * MJ_MINVAL
  if has_r:
    r = adjoint_util.safe_sqrt(r2)
    n = kb / r
    nn = wp.outer(n, n)
    Wd = (2.0 * k) * nn

  if kb0 == 0.0:
    return (2.0 * k) * kb, (2.0 * k) * I3, Wd

  e2 = wp.static(passive._ROD_SMOOTH * passive._ROD_SMOOTH)
  gam = wp.static((1.0 + passive._ROD_SMOOTH * passive._ROD_SMOOTH) ** 0.5)
  c = r / kb0
  rho2 = c * c + e2
  rho = adjoint_util.safe_sqrt(rho2)
  s = 1.0 - gam / rho
  g = (2.0 * k * s) * kb

  Wk = wp.mat33(0.0)
  if has_r:
    tang = wp.max(0.0, s)
    rad = wp.max(0.0, 1.0 - gam * e2 / (rho * rho2))
    Wk = (2.0 * k) * (tang * (I3 - nn) + rad * nn)
  return g, Wk, Wd


@wp.func
def _orthogonals_diff(a: wp.vec3) -> tuple[wp.vec3, wp.vec3]:
  """Differentiable math.orthogonals for a unit tangent vector a."""
  ref = wp.vec3(0.0, 1.0, 0.0)
  if not (-0.5 < a[1] and a[1] < 0.5):
    ref = wp.vec3(0.0, 0.0, 1.0)
  b_raw = ref - a * wp.dot(a, ref)
  b = b_raw / adjoint_util.safe_sqrt(wp.dot(b_raw, b_raw))
  c = wp.cross(a, b)
  return b, c


@wp.func
def _rod_pair_diff(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3) -> tuple[bool, wp.vec4, mat43, mat43, mat43, mat43]:
  """Differentiable passive._rod_pair using branch- and sqrt-safe helpers."""
  oka, kba, A0, A1 = _rod_hinge_diff(x0, x1, x2)
  okb, kbb, B0, B1 = _rod_hinge_diff(x1, x2, x3)
  edge = x2 - x1
  ledge_sq = wp.dot(edge, edge)
  if not oka or not okb or ledge_sq < MJ_MINVAL * MJ_MINVAL:
    return False, wp.vec4(0.0), mat43(), mat43(), mat43(), mat43()

  ledge = adjoint_util.safe_sqrt(ledge_sq)
  u, v = _orthogonals_diff(edge / ledge)
  om = wp.vec4(wp.dot(kba, u), wp.dot(kba, v), wp.dot(kbb, u), wp.dot(kbb, v))

  ua0 = wp.transpose(A0) * u
  va0 = wp.transpose(A0) * v
  ua1 = wp.transpose(A1) * u
  va1 = wp.transpose(A1) * v
  ub0 = wp.transpose(B0) * u
  vb0 = wp.transpose(B0) * v
  ub1 = wp.transpose(B1) * u
  vb1 = wp.transpose(B1) * v
  z3 = wp.vec3(0.0)

  J0 = _rows4(-ua0, -va0, z3, z3)
  J1 = _rows4(ua0 - ua1, va0 - va1, -ub0, -vb0)
  J2 = _rows4(ua1, va1, ub0 - ub1, vb0 - vb1)
  J3 = _rows4(z3, z3, ub1, vb1)
  return True, om, J0, J1, J2, J3


@wp.func
def _rod_pair_weights_diff(
  om: wp.vec4, w0: float, w1: float, r0a: float, r0b: float, tc: float, ts: float
) -> tuple[wp.vec4, wp.mat44, wp.mat44]:
  """Branch-safe passive._rod_pair_weights avoiding wp.where 0/0 gradients."""
  kt2 = tc * tc + ts * ts
  kt = adjoint_util.safe_sqrt(kt2) if kt2 > 0.0 else 0.0
  if w0 <= 0.0 and w1 <= 0.0 and kt <= 0.0:
    return wp.vec4(0.0), wp.mat44(0.0), wp.mat44(0.0)

  e2 = wp.static(passive._ROD_SMOOTH * passive._ROD_SMOOTH)
  gam = wp.static((1.0 + passive._ROD_SMOOTH * passive._ROD_SMOOTH) ** 0.5)
  eps_root = wp.static(passive._ROD_SMOOTH)

  ra2 = om[0] * om[0] + om[1] * om[1]
  has_ra = ra2 >= MJ_MINVAL * MJ_MINVAL
  ra = float(0.0)
  na0 = float(0.0)
  na1 = float(0.0)
  if has_ra:
    ra = adjoint_util.safe_sqrt(ra2)
    na0 = om[0] / ra
    na1 = om[1] / ra
  ca = float(0.0)
  rho2a = e2
  rhoa = eps_root
  sa = float(1.0)
  alpa = float(0.0)
  if r0a > 0.0:
    ca = ra / r0a
    rho2a = ca * ca + e2
    rhoa = adjoint_util.safe_sqrt(rho2a)
    sa = 1.0 - gam / rhoa
    alpa = gam / (rhoa * r0a)

  rb2 = om[2] * om[2] + om[3] * om[3]
  has_rb = rb2 >= MJ_MINVAL * MJ_MINVAL
  rb = float(0.0)
  nb0 = float(0.0)
  nb1 = float(0.0)
  if has_rb:
    rb = adjoint_util.safe_sqrt(rb2)
    nb0 = om[2] / rb
    nb1 = om[3] / rb
  cb = float(0.0)
  rho2b = e2
  rhob = eps_root
  sb = float(1.0)
  alpb = float(0.0)
  if r0b > 0.0:
    cb = rb / r0b
    rho2b = cb * cb + e2
    rhob = adjoint_util.safe_sqrt(rho2b)
    sb = 1.0 - gam / rhob
    alpb = gam / (rhob * r0b)

  nta0 = alpa * om[0]
  nta1 = alpa * om[1]
  ntb0 = alpb * om[2]
  ntb1 = alpb * om[3]

  rad_ma = float(1.0)
  na_perp0 = float(1.0)
  na_perp1 = float(1.0)
  if has_ra:
    rad_ma = e2 / rho2a
    na_perp0 = na1 * na1
    na_perp1 = na0 * na0
  Ma00 = alpa * (na_perp0 + rad_ma * na0 * na0)
  Ma01 = alpa * (rad_ma - 1.0) * na0 * na1
  Ma11 = alpa * (na_perp1 + rad_ma * na1 * na1)

  rad_mb = float(1.0)
  nb_perp0 = float(1.0)
  nb_perp1 = float(1.0)
  if has_rb:
    rad_mb = e2 / rho2b
    nb_perp0 = nb1 * nb1
    nb_perp1 = nb0 * nb0
  Mb00 = alpb * (nb_perp0 + rad_mb * nb0 * nb0)
  Mb01 = alpb * (rad_mb - 1.0) * nb0 * nb1
  Mb11 = alpb * (nb_perp1 + rad_mb * nb1 * nb1)

  tba0 = tc * ntb0 + ts * ntb1
  tba1 = -ts * ntb0 + tc * ntb1
  tab0 = tc * nta0 - ts * nta1
  tab1 = ts * nta0 + tc * nta1
  da0 = kt * nta0 - tba0
  da1 = kt * nta1 - tba1
  db0 = kt * ntb0 - tab0
  db1 = kt * ntb1 - tab1

  if has_ra:
    Mada0 = alpa * ((-na1 * tba0 + na0 * tba1) * na1 + rad_ma * (na0 * da0 + na1 * da1) * na0)
    Mada1 = alpa * ((na1 * tba0 - na0 * tba1) * na0 + rad_ma * (na0 * da0 + na1 * da1) * na1)
  else:
    Mada0 = Ma00 * da0 + Ma01 * da1
    Mada1 = Ma01 * da0 + Ma11 * da1

  if has_rb:
    Mbdb0 = alpb * ((-nb1 * tab0 + nb0 * tab1) * nb1 + rad_mb * (nb0 * db0 + nb1 * db1) * nb0)
    Mbdb1 = alpb * ((nb1 * tab0 - nb0 * tab1) * nb0 + rad_mb * (nb0 * db0 + nb1 * db1) * nb1)
  else:
    Mbdb0 = Mb00 * db0 + Mb01 * db1
    Mbdb1 = Mb01 * db0 + Mb11 * db1

  g = wp.vec4(
    2.0 * w0 * sa * om[0] + 2.0 * Mada0,
    2.0 * w0 * sa * om[1] + 2.0 * Mada1,
    2.0 * w1 * sb * om[2] + 2.0 * Mbdb0,
    2.0 * w1 * sb * om[3] + 2.0 * Mbdb1,
  )

  tanga = float(1.0)
  rada = float(1.0)
  if r0a > 0.0:
    tanga = wp.max(0.0, sa)
    rada = wp.max(0.0, 1.0 - gam * e2 / (rhoa * rho2a))
  tangb = float(1.0)
  radb = float(1.0)
  if r0b > 0.0:
    tangb = wp.max(0.0, sb)
    radb = wp.max(0.0, 1.0 - gam * e2 / (rhob * rho2b))

  if r0a > 0.0 and not has_ra:
    Wka00 = float(0.0)
    Wka01 = float(0.0)
    Wka11 = float(0.0)
  else:
    Wka00 = 2.0 * w0 * (tanga * na_perp0 + rada * na0 * na0)
    Wka01 = 2.0 * w0 * (rada - tanga) * na0 * na1
    Wka11 = 2.0 * w0 * (tanga * na_perp1 + rada * na1 * na1)

  if r0b > 0.0 and not has_rb:
    Wkb00 = float(0.0)
    Wkb01 = float(0.0)
    Wkb11 = float(0.0)
  else:
    Wkb00 = 2.0 * w1 * (tangb * nb_perp0 + radb * nb0 * nb0)
    Wkb01 = 2.0 * w1 * (radb - tangb) * nb0 * nb1
    Wkb11 = 2.0 * w1 * (tangb * nb_perp1 + radb * nb1 * nb1)

  Ma2_00 = Ma00 * Ma00 + Ma01 * Ma01
  Ma2_01 = Ma00 * Ma01 + Ma01 * Ma11
  Ma2_11 = Ma01 * Ma01 + Ma11 * Ma11

  Mb2_00 = Mb00 * Mb00 + Mb01 * Mb01
  Mb2_01 = Mb00 * Mb01 + Mb01 * Mb11
  Mb2_11 = Mb01 * Mb01 + Mb11 * Mb11

  MaTt00 = Ma00 * tc - Ma01 * ts
  MaTt01 = Ma00 * ts + Ma01 * tc
  MaTt10 = Ma01 * tc - Ma11 * ts
  MaTt11 = Ma01 * ts + Ma11 * tc

  Kab00 = -2.0 * (MaTt00 * Mb00 + MaTt01 * Mb01)
  Kab01 = -2.0 * (MaTt00 * Mb01 + MaTt01 * Mb11)
  Kab10 = -2.0 * (MaTt10 * Mb00 + MaTt11 * Mb01)
  Kab11 = -2.0 * (MaTt10 * Mb01 + MaTt11 * Mb11)

  Wk = wp.mat44(
    Wka00 + 2.0 * kt * Ma2_00,
    Wka01 + 2.0 * kt * Ma2_01,
    Kab00,
    Kab01,
    Wka01 + 2.0 * kt * Ma2_01,
    Wka11 + 2.0 * kt * Ma2_11,
    Kab10,
    Kab11,
    Kab00,
    Kab10,
    Wkb00 + 2.0 * kt * Mb2_00,
    Wkb01 + 2.0 * kt * Mb2_01,
    Kab01,
    Kab11,
    Wkb01 + 2.0 * kt * Mb2_01,
    Wkb11 + 2.0 * kt * Mb2_11,
  )

  if not has_ra:
    Wda00 = 2.0 * w0
    Wda01 = float(0.0)
    Wda11 = 2.0 * w0
  else:
    Wda00 = 2.0 * w0 * na0 * na0
    Wda01 = 2.0 * w0 * na0 * na1
    Wda11 = 2.0 * w0 * na1 * na1

  if not has_rb:
    Wdb00 = 2.0 * w1
    Wdb01 = float(0.0)
    Wdb11 = 2.0 * w1
  else:
    Wdb00 = 2.0 * w1 * nb0 * nb0
    Wdb01 = 2.0 * w1 * nb0 * nb1
    Wdb11 = 2.0 * w1 * nb1 * nb1

  qd = wp.vec4(0.0)
  if has_ra and has_rb and r0a > 0.0 and r0b > 0.0:
    scla_d = alpa * (cb / rhob)
    sclb_d = alpb * (ca / rhoa)
    qd = wp.vec4(scla_d * na1, -scla_d * na0, -sclb_d * nb1, sclb_d * nb0)

  Wd = wp.mat44(
    Wda00,
    Wda01,
    0.0,
    0.0,
    Wda01,
    Wda11,
    0.0,
    0.0,
    0.0,
    0.0,
    Wdb00,
    Wdb01,
    0.0,
    0.0,
    Wdb01,
    Wdb11,
  ) + (2.0 * kt) * wp.outer(qd, qd)

  return g, Wk, Wd


@wp.kernel(module="unique", enable_backward=True)
def _flex1d_centerline_phi(
  # Model:
  opt_timestep: wp.array[float],
  flex_vertadr: wp.array[int],
  flex_bending: wp.array[float],
  flex_damping: wp.array[float],
  flex_rigid: wp.array[bool],
  flex_rodhinge_map: wp.array[wp.vec2i],
  flex_rod_is_chain: wp.array[bool],
  # In:
  vert_pos: wp.array2d[wp.vec3],
  vert_vel: wp.array2d[wp.vec3],
  vert_lam: wp.array2d[wp.vec3],
  vert_acc: wp.array2d[wp.vec3],
  # Out:
  phi_out: wp.array2d[float],
):
  """Residual contraction lam^T (b_h - A_h a) for non-chain 1D rods (single-hinge & hinge-pair)."""
  worldid, hingeid = wp.tid()
  mapping = flex_rodhinge_map[hingeid]
  f = mapping[0]
  adr = mapping[1]
  if flex_rigid[f] or flex_rod_is_chain[f]:
    return

  h = opt_timestep[worldid % opt_timestep.shape[0]]
  d = flex_damping[f]
  vbase = flex_vertadr[f]
  v0 = vbase + int(flex_bending[adr + 0])
  v1 = vbase + int(flex_bending[adr + 1])
  v2 = vbase + int(flex_bending[adr + 2])
  v3_raw = int(flex_bending[adr + 3])

  x0 = vert_pos[worldid, v0]
  x1 = vert_pos[worldid, v1]
  x2 = vert_pos[worldid, v2]
  xv0 = vert_vel[worldid, v0]
  xv1 = vert_vel[worldid, v1]
  xv2 = vert_vel[worldid, v2]
  xl0 = vert_lam[worldid, v0]
  xl1 = vert_lam[worldid, v1]
  xl2 = vert_lam[worldid, v2]
  xa0 = vert_acc[worldid, v0]
  xa1 = vert_acc[worldid, v1]
  xa2 = vert_acc[worldid, v2]

  if v3_raw < 0:
    ok, kb, A0, A1 = _rod_hinge_diff(x0, x1, x2)
    if not ok:
      return
    k = flex_bending[adr + 4]
    kb0 = flex_bending[adr + 6]
    g, Wk, Wd = _rod_hinge_weights_diff(kb, k, kb0)
    u_vel = A0 * (xv1 - xv0) + A1 * (xv2 - xv1)
    u_acc = A0 * (xa1 - xa0) + A1 * (xa2 - xa1)
    u_lam = A0 * (xl1 - xl0) + A1 * (xl2 - xl1)
    phi_out[worldid, hingeid] = -wp.dot(u_lam, g + (h * Wk + d * Wd) * (u_vel + h * u_acc))
    return

  v3 = vbase + v3_raw
  x3 = vert_pos[worldid, v3]
  ok, om, J0, J1, J2, J3 = _rod_pair_diff(x0, x1, x2, x3)
  if not ok:
    return
  w0 = flex_bending[adr + 4]
  w1 = flex_bending[adr + 5]
  r0a = flex_bending[adr + 6]
  r0b = flex_bending[adr + 7]
  tc = flex_bending[adr + 8]
  ts = flex_bending[adr + 9]
  g4, Wk4, Wd4 = _rod_pair_weights_diff(om, w0, w1, r0a, r0b, tc, ts)
  xv3 = vert_vel[worldid, v3]
  xl3 = vert_lam[worldid, v3]
  xa3 = vert_acc[worldid, v3]
  u_vel4 = J0 * xv0 + J1 * xv1 + J2 * xv2 + J3 * xv3
  u_acc4 = J0 * xa0 + J1 * xa1 + J2 * xa2 + J3 * xa3
  u_lam4 = J0 * xl0 + J1 * xl1 + J2 * xl2 + J3 * xl3
  phi_out[worldid, hingeid] = -wp.dot(u_lam4, g4 + (h * Wk4 + d * Wd4) * (u_vel4 + h * u_acc4))


@wp.func
def _rod_pt_diff(t_from: wp.vec3, t_to: wp.vec3, u_in: wp.vec3) -> tuple[bool, wp.vec3, wp.vec3]:
  """Differentiable support.rod_parallel_transport using safe_sqrt."""
  denom = 1.0 + wp.dot(t_from, t_to)
  if denom < MJ_MINVAL:
    return False, wp.vec3(0.0), wp.vec3(0.0)
  u_raw = u_in - (wp.dot(t_to, u_in) / denom) * (t_from + t_to)
  nu2 = wp.dot(u_raw, u_raw)
  if nu2 < MJ_MINVAL * MJ_MINVAL:
    return False, wp.vec3(0.0), wp.vec3(0.0)
  nu = adjoint_util.safe_sqrt(nu2)
  u_out = u_raw / nu
  v_out = wp.cross(t_to, u_out)
  return True, u_out, v_out


@wp.func
def _adj_rod_pt(
  t_from: wp.vec3, t_to: wp.vec3, u_in: wp.vec3, u_val: wp.vec3, u_bar: wp.vec3
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
  """Analytic VJP of support.rod_parallel_transport(t_from, t_to, u_in) -> u_val."""
  denom = 1.0 + wp.dot(t_from, t_to)
  alpha = wp.dot(t_to, u_in) / denom
  s = t_from + t_to
  u_raw = u_in - alpha * s
  nu = adjoint_util.safe_sqrt(wp.dot(u_raw, u_raw))
  u_raw_bar = (u_bar - wp.dot(u_bar, u_val) * u_val) / nu
  alpha_bar = -wp.dot(u_raw_bar, s)
  num_bar = alpha_bar / denom
  denom_bar = -alpha_bar * alpha / denom
  s_bar = -alpha * u_raw_bar
  t_from_bar = s_bar + denom_bar * t_to
  t_to_bar = s_bar + num_bar * u_in + denom_bar * t_from
  u_in_bar = u_raw_bar + num_bar * t_to
  return t_from_bar, t_to_bar, u_in_bar


@wp.func
def _adj_orthogonals_u(a: wp.vec3, b_val: wp.vec3, b_bar: wp.vec3) -> wp.vec3:
  """Analytic VJP of math.orthogonals(a)[0] -> b_val for unit vector a."""
  ref = wp.vec3(0.0, 1.0, 0.0)
  if not (-0.5 < a[1] and a[1] < 0.5):
    ref = wp.vec3(0.0, 0.0, 1.0)
  b_raw = ref - a * wp.dot(a, ref)
  nb = adjoint_util.safe_sqrt(wp.dot(b_raw, b_raw))
  b_raw_bar = (b_bar - wp.dot(b_bar, b_val) * b_val) / nb
  return -wp.dot(b_raw_bar, a) * ref - wp.dot(a, ref) * b_raw_bar


@wp.kernel(enable_backward=False)
def _flex1d_chain_replay(
  # Model:
  flex_vertadr: wp.array[int],
  flex_bendingadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_bending: wp.array[float],
  flex_rigid: wp.array[bool],
  flex_rod_is_chain: wp.array[bool],
  flex_rod_root_clamped: wp.array[bool],
  flex_rod_tail_clamped: wp.array[bool],
  flex_rod_hingeadr: wp.array[int],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_vert: wp.array[wp.vec2i],
  # Data in:
  plastic_in: wp.array2d[float],
  xquat_in: wp.array2d[wp.quat],
  flexvert_xpos_in: wp.array2d[wp.vec3],
  flex_rod_ref_ok_in: wp.array2d[bool],
  flex_rod_frame0_loc_in: wp.array3d[wp.vec3],
  flex_rod_frame0_ref_in: wp.array3d[wp.vec3],
  flex_rod_tail_loc_in: wp.array3d[wp.vec3],
  # Out:
  edge_t_out: wp.array2d[wp.vec3],
  edge_u_out: wp.array2d[wp.vec3],
  edge_tp_out: wp.array2d[wp.vec3],
  edge_l_out: wp.array2d[float],
  edge_mode_out: wp.array2d[int],
  edge_anchored_out: wp.array2d[bool],
  eval_chain_ok_out: wp.array2d[bool],
  ref_chain_ok_out: wp.array2d[bool],
  chain_has_ktheta_out: wp.array2d[bool],
  hinge_dpsi_shift_out: wp.array2d[float],
):
  """Replays forward 1D DER rod director propagation and caches per-edge states and modes."""
  worldid, f = wp.tid()
  eval_chain_ok_out[worldid, f] = False
  ref_chain_ok_out[worldid, f] = False
  chain_has_ktheta_out[worldid, f] = False
  if flex_rigid[f] or not flex_rod_is_chain[f] or not flex_rod_ref_ok_in[worldid, f]:
    return

  bendingadr = flex_bendingadr[f]
  hadr = flex_rod_hingeadr[f]
  eadr = flex_rod_edgeadr[f]
  nedge = flex_rod_edgenum[f]
  nhinge = nedge - 1
  if eadr < 0 or nhinge <= 0:
    return

  va = flex_vertadr[f]
  padr = flex_plasticadr[f]
  root_clamped = flex_rod_root_clamped[f]
  tail_clamped = flex_rod_tail_clamped[f]

  t_prev = wp.vec3(0.0)
  u_prev = wp.vec3(0.0)
  anc_prev = bool(False)
  all_ok_kb = bendingadr >= 0 and hadr >= 0
  has_ktheta = bool(False)

  for e in range(nedge):
    eid = eadr + e
    verts_e = flex_rodedge_vert[eid]
    de = flexvert_xpos_in[worldid, va + verts_e[1]] - flexvert_xpos_in[worldid, va + verts_e[0]]
    le = wp.length(de)
    if le < MJ_MINVAL:
      return
    te = de / le

    # Determine edge director mode matching support.rod_chain_edge_director verbatim:
    # 0=clamped, 1=plastic-anchored, 2=spatial-from-prev, 3=unanchored-root-ref, 4=orthogonals.
    mode = int(-1)
    anc = bool(False)
    tp = te
    ue = wp.vec3(0.0)

    if (e == 0 and root_clamped) or (e == nhinge and tail_clamped):
      if e == 0:
        tc_loc = flex_rod_frame0_loc_in[worldid, f, 0]
        if wp.dot(tc_loc, tc_loc) < 0.25:
          return
        bodyid = flex_vertbodyid[va + verts_e[0]]
        R_body = math.quat_to_mat(xquat_in[worldid, bodyid])
        tc = R_body @ tc_loc
        uc = R_body @ flex_rod_frame0_loc_in[worldid, f, 1]
      else:
        tc_loc = flex_rod_tail_loc_in[worldid, f, 0]
        if wp.dot(tc_loc, tc_loc) < 0.25:
          return
        bodyid = flex_vertbodyid[va + verts_e[1]]
        R_body = math.quat_to_mat(xquat_in[worldid, bodyid])
        tc = R_body @ tc_loc
        uc = R_body @ flex_rod_tail_loc_in[worldid, f, 1]
      ok_pt, ue, _ve = support.rod_parallel_transport(tc, te, uc)
      if not ok_pt:
        return
      mode = 0
      anc = True
      tp = tc
    else:
      has_st, t_s, u_s = support.rod_edge_state(plastic_in, worldid, padr, e)
      if has_st:
        ok_pt, ue, _ve = support.rod_parallel_transport(t_s, te, u_s)
        if ok_pt:
          mode = 1
          anc = True
          tp = t_s
      if mode < 0:
        ok_pt = bool(False)
        if e > 0:
          ok_pt, ue, _ve = support.rod_parallel_transport(t_prev, te, u_prev)
          if ok_pt:
            mode = 2
        else:
          t0_ref = flex_rod_frame0_ref_in[worldid, f, 0]
          u0_ref = flex_rod_frame0_ref_in[worldid, f, 1]
          if wp.dot(t0_ref, t0_ref) > 0.25:
            ok_pt, ue, _ve = support.rod_parallel_transport(t0_ref, te, u0_ref)
            if ok_pt:
              mode = 3
        if not ok_pt:
          ue, _ve = math.orthogonals(te)
          mode = 4
        anc = False
        tp = te

    if e > 0:
      h = e - 1
      ok_pth, u_trans, v_trans = support.rod_parallel_transport(t_prev, te, u_prev)
      if not ok_pth:
        return
      dpsi_raw = wp.atan2(wp.dot(ue, v_trans), wp.dot(ue, u_trans))
      shift = float(0.0)
      if padr >= 0 and anc_prev and anc:
        psi_prev = plastic_in[worldid, padr + 6 * nedge + h]
        shift = -2.0 * wp.pi * wp.round((dpsi_raw - psi_prev) / (2.0 * wp.pi))
      if hadr >= 0:
        hinge_dpsi_shift_out[worldid, hadr + h] = shift
      if all_ok_kb:
        b_h = bendingadr + 1 + ROD_HINGE_SIZE * h
        gv0 = va + int(flex_bending[b_h + 0])
        gv1 = va + int(flex_bending[b_h + 1])
        gv2 = va + int(flex_bending[b_h + 2])
        ok_kb, _kb_c, _A0_c, _A1_c = passive._rod_hinge(
          flexvert_xpos_in[worldid, gv0],
          flexvert_xpos_in[worldid, gv1],
          flexvert_xpos_in[worldid, gv2],
        )
        if not ok_kb:
          all_ok_kb = False
        if flex_bending[b_h + 5] != 0.0 or flex_bending[b_h + 6] > 0.0 or flex_bending[b_h + 9] != 0.0:
          has_ktheta = True

    edge_t_out[worldid, eid] = te
    edge_u_out[worldid, eid] = ue
    edge_tp_out[worldid, eid] = tp
    edge_l_out[worldid, eid] = le
    edge_mode_out[worldid, eid] = mode
    edge_anchored_out[worldid, eid] = anc
    t_prev = te
    u_prev = ue
    anc_prev = anc

  if padr >= 0:
    ref_chain_ok_out[worldid, f] = True
  if all_ok_kb:
    eval_chain_ok_out[worldid, f] = True
    chain_has_ktheta_out[worldid, f] = has_ktheta


@wp.kernel(module="unique", enable_backward=True)
def _flex1d_chain_phi(
  # Model:
  opt_timestep: wp.array[float],
  qpos0: wp.array2d[float],
  jnt_qposadr: wp.array[int],
  jnt_dofadr: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_bending: wp.array[float],
  flex_damping: wp.array[float],
  flex_rigid: wp.array[bool],
  flex_rodhinge_map: wp.array[wp.vec2i],
  flex_rod_is_chain: wp.array[bool],
  flex_rod_has_twist: wp.array[bool],
  flex_rod_hingeadr: wp.array[int],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_jnt: wp.array[int],
  # Data in:
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  flex_rodhinge_om0_in: wp.array2d[wp.vec2],
  # In:
  lam_in: wp.array2d[float],
  vert_pos: wp.array2d[wp.vec3],
  vert_vel: wp.array2d[wp.vec3],
  vert_lam: wp.array2d[wp.vec3],
  vert_acc: wp.array2d[wp.vec3],
  edge_t: wp.array2d[wp.vec3],
  edge_u: wp.array2d[wp.vec3],
  edge_tp: wp.array2d[wp.vec3],
  edge_anchored: wp.array2d[bool],
  eval_chain_ok: wp.array2d[bool],
  ref_chain_ok: wp.array2d[bool],
  chain_has_ktheta: wp.array2d[bool],
  hinge_dpsi_shift: wp.array2d[float],
  has_plastic_next_grad: bool,
  adj_plastic_next: wp.array2d[float],
  # Out:
  phi_out: wp.array2d[float],
):
  """Per-hinge residual and next-plastic dpsi contraction for open 1D DER rod chains.

  Every per-edge force (ge, -grad, ktheta) splits additively across its incident hinges, so one
  parallel Warp-AD launch computes all state, twist-DOF, director, and parameter gradients.
  """
  worldid, hingeid = wp.tid()
  mapping = flex_rodhinge_map[hingeid]
  f = mapping[0]
  adr = mapping[1]
  if flex_rigid[f] or not flex_rod_is_chain[f]:
    return

  h = opt_timestep[worldid % opt_timestep.shape[0]]
  q0_id = worldid % qpos0.shape[0]
  d = flex_damping[f]
  h_idx = hingeid - flex_rod_hingeadr[f]
  eadr = flex_rod_edgeadr[f]
  nedge = flex_rod_edgenum[f]
  e0_id = eadr + h_idx
  e1_id = e0_id + 1

  jnt0 = flex_rodedge_jnt[e0_id]
  jnt1 = flex_rodedge_jnt[e1_id]
  dof0 = jnt_dofadr[jnt0] if jnt0 >= 0 else -1
  dof1 = jnt_dofadr[jnt1] if jnt1 >= 0 else -1
  qadr0 = jnt_qposadr[jnt0] if jnt0 >= 0 else -1
  qadr1 = jnt_qposadr[jnt1] if jnt1 >= 0 else -1
  theta0 = (qpos_in[worldid, qadr0] - qpos0[q0_id, qadr0]) if qadr0 >= 0 else 0.0
  theta1 = (qpos_in[worldid, qadr1] - qpos0[q0_id, qadr1]) if qadr1 >= 0 else 0.0
  w0_tw = qvel_in[worldid, dof0] if dof0 >= 0 else 0.0
  w1_tw = qvel_in[worldid, dof1] if dof1 >= 0 else 0.0
  a0_tw = qacc_in[worldid, dof0] if dof0 >= 0 else 0.0
  a1_tw = qacc_in[worldid, dof1] if dof1 >= 0 else 0.0
  lam0_tw = lam_in[worldid, dof0] if dof0 >= 0 else 0.0
  lam1_tw = lam_in[worldid, dof1] if dof1 >= 0 else 0.0

  k1 = flex_bending[adr + 4]
  k2 = k1 + flex_bending[adr + 5]
  kt = flex_bending[adr + 8]

  phi = float(0.0)
  # Torsional coupling velocity shift & metric (derivative._eff_rod_twist_shift /
  # _eff_mul_add_rod_twist / _eff_twist_solve / solver._add_rod_twist_metric_dense) apply
  # whenever flex_rod_has_twist[f], independent of eval_chain_ok. The forward drops the
  # metric when scale_f = h^2 + h*d <= 0, while the velocity shift has no such gate.
  if flex_rod_has_twist[f] and kt > 0.0 and (dof0 >= 0 or dof1 >= 0):
    phi -= (lam1_tw - lam0_tw) * (2.0 * kt) * h * (w1_tw - w0_tw)
    scale_f = h * h + h * d
    if scale_f > 0.0:
      phi -= (lam1_tw - lam0_tw) * (2.0 * kt) * scale_f * (a1_tw - a0_tw)

  eval_ok = eval_chain_ok[worldid, f]
  ref_ok = ref_chain_ok[worldid, f]
  vbase = flex_vertadr[f]
  v0 = vbase + int(flex_bending[adr + 0])
  v1 = vbase + int(flex_bending[adr + 1])
  v2 = vbase + int(flex_bending[adr + 2])
  x0 = vert_pos[worldid, v0]
  x1 = vert_pos[worldid, v1]
  x2 = vert_pos[worldid, v2]
  xv0 = vert_vel[worldid, v0]
  xv1 = vert_vel[worldid, v1]
  xv2 = vert_vel[worldid, v2]
  xl0 = vert_lam[worldid, v0]
  xl1 = vert_lam[worldid, v1]
  xl2 = vert_lam[worldid, v2]
  xa0 = vert_acc[worldid, v0]
  xa1 = vert_acc[worldid, v1]
  xa2 = vert_acc[worldid, v2]

  if eval_ok or ref_ok:
    t0 = edge_t[worldid, e0_id]
    u0 = edge_u[worldid, e0_id]
    t1 = edge_t[worldid, e1_id]
    u1 = edge_u[worldid, e1_id]
    _ok_pt, u_trans, v_trans = _rod_pt_diff(t0, t1, u0)
    dpsi_raw = wp.atan2(wp.dot(u1, v_trans), wp.dot(u1, u_trans))

    # Forward._next_rod_twist unwrapped dpsi_h cotangent into d_out.plastic.
    padr = flex_plasticadr[f]
    if has_plastic_next_grad and ref_ok and padr >= 0:
      psi_bar = adj_plastic_next[worldid, padr + 6 * nedge + h_idx]
      if psi_bar != 0.0:
        phi += psi_bar * dpsi_raw

  if not eval_ok:
    # When eval_rod_chains skips a chain (e.g. one hinge folded 180 deg), passive._flex_rod_bending
    # and _flex_rod_mul fall back to the single-hinge rod_stencil on the remaining valid hinges.
    ok_fb, kb_fb, A0_fb, A1_fb = _rod_hinge_diff(x0, x1, x2)
    if ok_fb:
      g_fb, Wk_fb, Wd_fb = _rod_hinge_weights_diff(kb_fb, flex_bending[adr + 4], flex_bending[adr + 6])
      u_vel_fb = A0_fb * (xv1 - xv0) + A1_fb * (xv2 - xv1)
      u_acc_fb = A0_fb * (xa1 - xa0) + A1_fb * (xa2 - xa1)
      u_lam_fb = A0_fb * (xl1 - xl0) + A1_fb * (xl2 - xl1)
      phi -= wp.dot(u_lam_fb, g_fb + (h * Wk_fb + d * Wd_fb) * (u_vel_fb + h * u_acc_fb))
    phi_out[worldid, hingeid] = phi
    return

  dpsi_h = dpsi_raw + hinge_dpsi_shift[worldid, hingeid]

  _ok_kb, kb, A0, A1 = _rod_hinge_diff(x0, x1, x2)
  e0_vec = x1 - x0
  e1_vec = x2 - x1
  l0 = adjoint_util.safe_sqrt(wp.dot(e0_vec, e0_vec))
  l1 = adjoint_util.safe_sqrt(wp.dot(e1_vec, e1_vec))

  v0_dir = wp.cross(t0, u0)
  v1_dir = wp.cross(t1, u1)
  om0_h = flex_rodhinge_om0_in[worldid, hingeid]
  w1_0 = om0_h[0]
  w2_0 = om0_h[1]

  c0 = wp.cos(theta0)
  s0 = wp.sin(theta0)
  m1_0 = c0 * u0 + s0 * v0_dir
  m2_0 = -s0 * u0 + c0 * v0_dir
  om0_0 = wp.dot(kb, u0)
  om0_1 = wp.dot(kb, v0_dir)
  w1_s0 = c0 * om0_0 + s0 * om0_1
  w2_s0 = -s0 * om0_0 + c0 * om0_1
  dw1_0 = w1_s0 - w1_0
  dw2_0 = w2_s0 - w2_0
  g0_h = k1 * dw1_0 * w2_s0 - k2 * dw2_0 * w1_s0
  kth0_h = wp.max(0.0, k1 * (w2_s0 * w2_s0 - dw1_0 * w1_s0) + k2 * (w1_s0 * w1_s0 - dw2_0 * w2_s0))

  c1 = wp.cos(theta1)
  s1 = wp.sin(theta1)
  m1_1 = c1 * u1 + s1 * v1_dir
  m2_1 = -s1 * u1 + c1 * v1_dir
  om1_0 = wp.dot(kb, u1)
  om1_1 = wp.dot(kb, v1_dir)
  w1_s1 = c1 * om1_0 + s1 * om1_1
  w2_s1 = -s1 * om1_0 + c1 * om1_1
  dw1_1 = w1_s1 - w1_0
  dw2_1 = w2_s1 - w2_0
  g1_h = k1 * dw1_1 * w2_s1 - k2 * dw2_1 * w1_s1
  kth1_h = wp.max(0.0, k1 * (w2_s1 * w2_s1 - dw1_1 * w1_s1) + k2 * (w1_s1 * w1_s1 - dw2_1 * w2_s1))

  dtheta = theta1 - theta0 + dpsi_h
  tau_h = 2.0 * kt * dtheta
  g0_h = g0_h - tau_h
  g1_h = g1_h + tau_h

  # Bending force, Rayleigh damping, velocity shift, and metric.
  g_kb = (k1 * dw1_0) * m1_0 + (k2 * dw2_0) * m2_0 + (k1 * dw1_1) * m1_1 + (k2 * dw2_1) * m2_1
  Wk_h = k1 * (wp.outer(m1_0, m1_0) + wp.outer(m1_1, m1_1)) + k2 * (wp.outer(m2_0, m2_0) + wp.outer(m2_1, m2_1))
  k1k2 = k1 * k2
  kd1 = adjoint_util.safe_sqrt(k1k2) if k1k2 > 0.0 else 0.0
  Wd_iso = kd1 * (wp.outer(m1_0, m1_0) + wp.outer(m1_1, m1_1)) + k2 * (wp.outer(m2_0, m2_0) + wp.outer(m2_1, m2_1))
  r_kb2 = wp.dot(kb, kb)
  if r_kb2 < MJ_MINVAL * MJ_MINVAL:
    Wd_h = Wd_iso
  else:
    n_kb = kb / adjoint_util.safe_sqrt(r_kb2)
    Wd_h = wp.dot(n_kb, Wd_iso * n_kb) * wp.outer(n_kb, n_kb)

  u_vel = A0 * (xv1 - xv0) + A1 * (xv2 - xv1)
  u_acc = A0 * (xa1 - xa0) + A1 * (xa2 - xa1)
  u_lam = A0 * (xl1 - xl0) + A1 * (xl2 - xl1)
  phi -= wp.dot(u_lam, g_kb + (h * Wk_h + d * Wd_h) * (u_vel + h * u_acc))

  # Material-frame twist spring force (-grad) on twist DOFs.
  if dof0 >= 0:
    phi -= lam0_tw * g0_h
  if dof1 >= 0:
    phi -= lam1_tw * g1_h

  # Edge holonomy and parallel-transport vertex forces (ge0 on v0->v1, ge1 on v1->v2).
  ge0_h = (tau_h / (2.0 * l0)) * kb
  if edge_anchored[worldid, e0_id]:
    tp0 = edge_tp[worldid, e0_id]
    denom0 = l0 * (1.0 + wp.dot(tp0, t0))
    if denom0 >= MJ_MINVAL:
      ge0_h += (-g0_h / denom0) * wp.cross(tp0, t0)

  ge1_h = (tau_h / (2.0 * l1)) * kb
  if edge_anchored[worldid, e1_id]:
    tp1 = edge_tp[worldid, e1_id]
    denom1 = l1 * (1.0 + wp.dot(tp1, t1))
    if denom1 >= MJ_MINVAL:
      ge1_h += (-g1_h / denom1) * wp.cross(tp1, t1)

  phi += wp.dot(xl0 - xl1, ge0_h) + wp.dot(xl1 - xl2, ge1_h)

  # Twist-angle bending stiffness shift & metric (derivative._eff_rod_ktheta_stiff).
  if flex_rod_has_twist[f] and chain_has_ktheta[worldid, f]:
    if dof0 >= 0:
      phi -= lam0_tw * h * kth0_h * (w0_tw + h * a0_tw)
    if dof1 >= 0:
      phi -= lam1_tw * h * kth1_h * (w1_tw + h * a1_tw)

  # Frame-indifferent torsional Rayleigh damper (passive._flex_rod_bending).
  if kt > 0.0 and (jnt0 >= 0 or jnt1 >= 0):
    gamma_dot = (w1_tw - w0_tw) + wp.dot(kb, xv1 - xv0) / (2.0 * l0) + wp.dot(kb, xv2 - xv1) / (2.0 * l1)
    gamma_lam = (lam1_tw - lam0_tw) + wp.dot(kb, xl1 - xl0) / (2.0 * l0) + wp.dot(kb, xl2 - xl1) / (2.0 * l1)
    phi -= d * (2.0 * kt) * gamma_lam * gamma_dot

  # Vertex j_psi torsional metric term (passive._flex_rod_mul / derivative._eff_flex_rod_stiff
  # gate on wt = (h^2 + h*d) * 2*kt > 0).
  wt_jpsi = (h * h + h * d) * (2.0 * kt)
  if wt_jpsi > 0.0:
    jpsi_acc = wp.dot(kb, xa1 - xa0) / (2.0 * l0) + wp.dot(kb, xa2 - xa1) / (2.0 * l1)
    jpsi_lam = wp.dot(kb, xl1 - xl0) / (2.0 * l0) + wp.dot(kb, xl2 - xl1) / (2.0 * l1)
    phi -= wt_jpsi * jpsi_lam * jpsi_acc

  phi_out[worldid, hingeid] = phi


@wp.kernel(enable_backward=False)
def _flex1d_chain_director_vjp(
  # Model:
  flex_vertadr: wp.array[int],
  flex_plasticadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_rigid: wp.array[bool],
  flex_rod_is_chain: wp.array[bool],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_vert: wp.array[wp.vec2i],
  # Data in:
  plastic_in: wp.array2d[float],
  xquat_in: wp.array2d[wp.quat],
  flex_rod_frame0_loc_in: wp.array3d[wp.vec3],
  flex_rod_frame0_ref_in: wp.array3d[wp.vec3],
  flex_rod_tail_loc_in: wp.array3d[wp.vec3],
  # In:
  edge_t: wp.array2d[wp.vec3],
  edge_u: wp.array2d[wp.vec3],
  edge_l: wp.array2d[float],
  edge_mode: wp.array2d[int],
  eval_chain_ok: wp.array2d[bool],
  ref_chain_ok: wp.array2d[bool],
  adj_edge_tp: wp.array2d[wp.vec3],
  adj_plastic_next: wp.array2d[float],
  # Out:
  adj_edge_t_out: wp.array2d[wp.vec3],
  adj_edge_u_out: wp.array2d[wp.vec3],
  adj_xpos_out: wp.array2d[wp.vec3],
  adj_plastic_out: wp.array2d[float],
):
  """Reverse-chain sweep propagating edge director cotangents into vertex positions & d.plastic."""
  worldid, f = wp.tid()
  if flex_rigid[f] or not flex_rod_is_chain[f]:
    return
  eadr = flex_rod_edgeadr[f]
  nedge = flex_rod_edgenum[f]
  nhinge = nedge - 1
  if eadr < 0 or nhinge <= 0:
    return

  padr = flex_plasticadr[f]
  va = flex_vertadr[f]
  eval_ok = eval_chain_ok[worldid, f]
  ref_ok = ref_chain_ok[worldid, f]

  # If _next_rod_twist skipped this chain, d_out.plastic is an unmodified copy of d.plastic.
  if not ref_ok and padr >= 0 and adj_plastic_next and adj_plastic_out:
    for i in range(6 * nedge + nhinge):
      adj_plastic_out[worldid, padr + i] += adj_plastic_next[worldid, padr + i]
  if not eval_ok and not ref_ok:
    return

  # Add d_out.plastic (t_e, u_e) cotangents onto per-edge director cotangents.
  if ref_ok and padr >= 0 and adj_plastic_next:
    for e in range(nedge):
      base = padr + 6 * e
      adj_edge_t_out[worldid, eadr + e] += wp.vec3(
        adj_plastic_next[worldid, base + 0],
        adj_plastic_next[worldid, base + 1],
        adj_plastic_next[worldid, base + 2],
      )
      adj_edge_u_out[worldid, eadr + e] += wp.vec3(
        adj_plastic_next[worldid, base + 3],
        adj_plastic_next[worldid, base + 4],
        adj_plastic_next[worldid, base + 5],
      )

  # Walk backwards along the chain: e = nedge - 1 .. 0.
  for k in range(nedge):
    e = nedge - 1 - k
    eid = eadr + e
    t_e = edge_t[worldid, eid]
    u_e = edge_u[worldid, eid]
    l_e = edge_l[worldid, eid]
    mode = edge_mode[worldid, eid]
    t_bar = adj_edge_t_out[worldid, eid]
    u_bar = adj_edge_u_out[worldid, eid]
    tp_bar = adj_edge_tp[worldid, eid]
    verts_e = flex_rodedge_vert[eid]

    if mode == 0:
      # Clamped static root or tail end: (tc, uc) is constant wrt qpos.
      if e == 0:
        bodyid = flex_vertbodyid[va + verts_e[0]]
        R_body = math.quat_to_mat(xquat_in[worldid, bodyid])
        tc = R_body @ flex_rod_frame0_loc_in[worldid, f, 0]
        uc = R_body @ flex_rod_frame0_loc_in[worldid, f, 1]
      else:
        bodyid = flex_vertbodyid[va + verts_e[1]]
        R_body = math.quat_to_mat(xquat_in[worldid, bodyid])
        tc = R_body @ flex_rod_tail_loc_in[worldid, f, 0]
        uc = R_body @ flex_rod_tail_loc_in[worldid, f, 1]
      _tf_bar, tt_bar, _ui_bar = _adj_rod_pt(tc, t_e, uc, u_e, u_bar)
      t_bar += tt_bar
    elif mode == 1:
      # Anchored on d.plastic[padr + 6*e : +6].
      base = padr + 6 * e
      t_s = wp.vec3(plastic_in[worldid, base + 0], plastic_in[worldid, base + 1], plastic_in[worldid, base + 2])
      u_s = wp.vec3(plastic_in[worldid, base + 3], plastic_in[worldid, base + 4], plastic_in[worldid, base + 5])
      tf_bar, tt_bar, ui_bar = _adj_rod_pt(t_s, t_e, u_s, u_e, u_bar)
      t_bar += tt_bar
      if adj_plastic_out:
        ts_bar = tf_bar + tp_bar
        adj_plastic_out[worldid, base + 0] += ts_bar[0]
        adj_plastic_out[worldid, base + 1] += ts_bar[1]
        adj_plastic_out[worldid, base + 2] += ts_bar[2]
        adj_plastic_out[worldid, base + 3] += ui_bar[0]
        adj_plastic_out[worldid, base + 4] += ui_bar[1]
        adj_plastic_out[worldid, base + 5] += ui_bar[2]
    elif mode == 2:
      # Unanchored spatial transport from edge e - 1.
      t_prev = edge_t[worldid, eid - 1]
      u_prev = edge_u[worldid, eid - 1]
      tf_bar, tt_bar, ui_bar = _adj_rod_pt(t_prev, t_e, u_prev, u_e, u_bar)
      t_bar += tt_bar
      adj_edge_t_out[worldid, eid - 1] += tf_bar
      adj_edge_u_out[worldid, eid - 1] += ui_bar
    elif mode == 3:
      # Unanchored root transport from static qpos0 reference frame.
      t0_ref = flex_rod_frame0_ref_in[worldid, f, 0]
      u0_ref = flex_rod_frame0_ref_in[worldid, f, 1]
      _tf_bar, tt_bar, _ui_bar = _adj_rod_pt(t0_ref, t_e, u0_ref, u_e, u_bar)
      t_bar += tt_bar
    else:
      # Fallback math.orthogonals(t_e).
      t_bar += _adj_orthogonals_u(t_e, u_e, u_bar)

    de_bar = (t_bar - wp.dot(t_bar, t_e) * t_e) / l_e
    adj_xpos_out[worldid, va + verts_e[1]] += de_bar
    adj_xpos_out[worldid, va + verts_e[0]] -= de_bar


@wp.kernel(enable_backward=False)
def _integrator_vjp(
  # Model:
  opt_timestep: wp.array[float],
  # Data in:
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  # In:
  adj_qpos_next: wp.array2d[float],
  adj_qvel_next: wp.array2d[float],
  adj_qacc_next: wp.array2d[float],
  # Out:
  adj_qvel_out: wp.array2d[float],
  adj_qacc_out: wp.array2d[float],
  nonfinite_out: wp.array[int],
):
  worldid, dofid = wp.tid()
  timestep = opt_timestep[worldid % opt_timestep.shape[0]]
  # v' = v + h a, q' = q + h v' for slide joints
  qpos_bar = float(0.0)
  if adj_qpos_next:
    qpos_bar = adj_qpos_next[worldid, dofid]
  qvel_bar = float(0.0)
  if adj_qvel_next:
    qvel_bar = adj_qvel_next[worldid, dofid]
  qacc_bar = float(0.0)
  if adj_qacc_next:
    qacc_bar = adj_qacc_next[worldid, dofid]
  vel_bar = qvel_bar + timestep * qpos_bar
  a_bar = timestep * vel_bar + qacc_bar
  adj_qvel_out[worldid, dofid] = vel_bar
  adj_qacc_out[worldid, dofid] = a_bar
  if not (
    wp.isfinite(qpos_in[worldid, dofid])
    and wp.isfinite(qvel_in[worldid, dofid])
    and wp.isfinite(qacc_in[worldid, dofid])
    and wp.isfinite(a_bar)
  ):
    wp.atomic_max(nonfinite_out, worldid, 1)  # kernel_analyzer: ignore[atomic]


@wp.kernel(enable_backward=False)
def _write_input_adjoints(
  # In:
  adj_qpos_next: wp.array2d[float],
  adj_qvel: wp.array2d[float],
  res_qpos: wp.array2d[float],
  res_qvel: wp.array2d[float],
  nonfinite: wp.array[int],
  # Out:
  adj_qpos_out: wp.array2d[float],
  adj_qvel_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  bad = nonfinite[worldid] != 0
  if adj_qpos_out:
    if bad:
      adj_qpos_out[worldid, dofid] = wp.nan
    else:
      qpos_bar = res_qpos[worldid, dofid]
      if adj_qpos_next:
        qpos_bar += adj_qpos_next[worldid, dofid]
      adj_qpos_out[worldid, dofid] += qpos_bar
  if adj_qvel_out:
    if bad:
      adj_qvel_out[worldid, dofid] = wp.nan
    else:
      adj_qvel_out[worldid, dofid] += adj_qvel[worldid, dofid] + res_qvel[worldid, dofid]


@wp.kernel(enable_backward=False)
def _accum_user_adjoint(
  # In:
  adj_in: wp.array2d[Any],
  # Out:
  adj_out: wp.array2d[Any],
):
  w, i = wp.tid()
  adj_out[w, i] += adj_in[w, i]


@wp.kernel(enable_backward=False)
def _check_plastic_finite(
  # Data in:
  plastic_in: wp.array2d[float],
  # Out:
  nonfinite_out: wp.array[int],
):
  worldid, pid = wp.tid()
  if not wp.isfinite(plastic_in[worldid, pid]):
    wp.atomic_max(nonfinite_out, worldid, 1)  # kernel_analyzer: ignore[atomic]


@wp.kernel(enable_backward=False)
def _sanitize_bwd_state(
  # Model:
  qpos0: wp.array2d[float],
  # Data in:
  qpos_in: wp.array2d[float],
  qvel_in: wp.array2d[float],
  qacc_in: wp.array2d[float],
  # In:
  rhs: wp.array2d[float],
  nonfinite: wp.array[int],
  # Data out:
  qpos_out: wp.array2d[float],
  qvel_out: wp.array2d[float],
  qacc_out: wp.array2d[float],
  # Out:
  rhs_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  if nonfinite[worldid] != 0:
    qpos_out[worldid, dofid] = qpos0[worldid % qpos0.shape[0], dofid]
    qvel_out[worldid, dofid] = 0.0
    qacc_out[worldid, dofid] = 0.0
    rhs_out[worldid, dofid] = 0.0
  else:
    qpos_out[worldid, dofid] = qpos_in[worldid, dofid]
    qvel_out[worldid, dofid] = qvel_in[worldid, dofid]
    qacc_out[worldid, dofid] = qacc_in[worldid, dofid]
    rhs_out[worldid, dofid] = rhs[worldid, dofid]


@wp.kernel(enable_backward=False)
def _sanitize_plastic(
  # Data in:
  plastic_in: wp.array2d[float],
  # In:
  nonfinite: wp.array[int],
  # Data out:
  plastic_out: wp.array2d[float],
):
  worldid, pid = wp.tid()
  if nonfinite[worldid] != 0:
    plastic_out[worldid, pid] = 0.0
  else:
    plastic_out[worldid, pid] = plastic_in[worldid, pid]


@wp.kernel(enable_backward=False)
def _fill_nonfinite_nan(
  # In:
  nonfinite: wp.array[int],
  # Out:
  vec_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  if nonfinite[worldid] != 0:
    vec_out[worldid, dofid] = wp.nan


@wp.kernel(enable_backward=False)
def _or_overflow(
  # In:
  src: wp.array[int],
  # Out:
  dst_out: wp.array[int],
):
  worldid = wp.tid()
  dst_out[worldid] = dst_out[worldid] | src[worldid]


@wp.kernel(enable_backward=False)
def _pcg_residual_and_scale_squares(
  # Data in:
  qHDiagInv_in: wp.array2d[float],
  # In:
  rhs: wp.array2d[float],
  ax: wp.array2d[float],
  x: wp.array2d[float],
  # Out:
  res_squares_out: wp.array[float],
  scale_squares_out: wp.array[float],
):
  worldid, dofid = wp.tid()
  r = rhs[worldid, dofid] - ax[worldid, dofid]
  wp.atomic_add(res_squares_out, worldid, r * r)  # kernel_analyzer: ignore[atomic]
  qh_inv = qHDiagInv_in[worldid, dofid]
  if qh_inv > MJ_MINVAL:
    sx = x[worldid, dofid] / qh_inv
    wp.atomic_add(scale_squares_out, worldid, sx * sx)  # kernel_analyzer: ignore[atomic]


@cache_kernel
def _check_pcg_convergence(warn_overflow: int):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    opt_tolerance: wp.array[float],
    # In:
    rhs_squares: wp.array[float],
    res_squares: wp.array[float],
    scale_squares: wp.array[float],
    # Data out:
    overflow_out: wp.array[int],
  ):
    worldid = wp.tid()
    rhs_sq = rhs_squares[worldid]
    if not wp.isfinite(rhs_sq) or rhs_sq <= 0.0:
      return
    tol = wp.max(opt_tolerance[worldid % opt_tolerance.shape[0]], _PCG_CONV_TOL_FLOOR)
    res_sq = res_squares[worldid]
    scale_sq = scale_squares[worldid]
    if not wp.isfinite(res_sq) or not wp.isfinite(scale_sq) or wp.sqrt(res_sq) > tol * wp.sqrt(wp.max(1.0, scale_sq)):
      if wp.static(bool(warn_overflow & OverflowType.ITERATIONS)):
        wp.printf(
          "adjoint PCG did not converge (rel residual > %g) - consider increasing opt.iterations\n"
          "To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS (or = 0 for all)\n",
          tol,
        )
      overflow_out[worldid] = overflow_out[worldid] | OverflowType.ITERATIONS

  return kernel


@wp.kernel(enable_backward=False)
def _sum_squares(
  # In:
  vec: wp.array2d[float],
  # Out:
  sum_out: wp.array[float],
):
  worldid, dofid = wp.tid()
  v = vec[worldid, dofid]
  wp.atomic_add(sum_out, worldid, v * v)  # kernel_analyzer: ignore[atomic]


@wp.kernel(enable_backward=False)
def _normalize(
  # In:
  vec: wp.array2d[float],
  sum_squares: wp.array[float],
  # Out:
  vec_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  sq = sum_squares[worldid]
  if wp.isfinite(sq) and sq > 0.0:
    vec_out[worldid, dofid] = vec[worldid, dofid] / wp.sqrt(sq)
  else:
    vec_out[worldid, dofid] = 0.0


@wp.kernel(enable_backward=False)
def _residual(
  # In:
  rhs: wp.array2d[float],
  # Out:
  res_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  res_out[worldid, dofid] = rhs[worldid, dofid] - res_out[worldid, dofid]


@wp.kernel(enable_backward=False)
def _add_scaled(
  # In:
  vec: wp.array2d[float],
  sum_squares: wp.array[float],
  # Out:
  vec_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  vec_out[worldid, dofid] += wp.sqrt(sum_squares[worldid]) * vec[worldid, dofid]


@wp.kernel(enable_backward=False)
def _scale(
  # In:
  sum_squares: wp.array[float],
  # Out:
  vec_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  sq = sum_squares[worldid]
  if not wp.isfinite(sq):
    vec_out[worldid, dofid] = wp.nan
  else:
    vec_out[worldid, dofid] *= wp.sqrt(sq)


def _normalized(vec: wp.array, vec_out: wp.array) -> wp.array:
  """Writes vec scaled to unit norm per world and returns the squared norms."""
  device = vec.device
  sum_squares = wp.zeros(vec.shape[0], dtype=float, device=device)
  wp.launch(_sum_squares, dim=vec.shape, inputs=[vec], outputs=[sum_squares], device=device)
  wp.launch(_normalize, dim=vec.shape, inputs=[vec, sum_squares], outputs=[vec_out], device=device)
  return sum_squares


@event_scope
def metric_solve(m: Model, d: Data, x: wp.array, rhs: wp.array, overflow_out: wp.array | None = None):
  """Solves the effective-metric system A x = rhs with the forward's matrix-free PCG.

  derivative.eff_solve returns zero for a right-hand side below MJ_MINVAL and stops at a relative
  residual of 1e-5. Cotangents can be arbitrarily small and need more digits, so the right-hand
  side is normalised per world and the solution is refined on the true residual.
  """
  unit = wp.empty_like(rhs)
  work = wp.empty_like(rhs)
  delta = wp.empty_like(rhs)
  efm_con, flex_scratch = derivative.eff_mul_m_scratch(m, d)
  rhs_squares = _normalized(rhs, unit)
  derivative.eff_solve(m, d, x, unit)
  for _ in range(_SOLVE_REFINEMENTS):
    derivative.eff_mul_m(m, d, work, x, efm_con=efm_con, flex_scratch=flex_scratch)
    wp.launch(_residual, dim=rhs.shape, inputs=[unit], outputs=[work])
    res_squares = _normalized(work, work)
    derivative.eff_solve(m, d, delta, work)
    wp.launch(_add_scaled, dim=rhs.shape, inputs=[delta, res_squares], outputs=[x])
  if overflow_out is not None:
    derivative.eff_mul_m(m, d, work, x, efm_con=efm_con, flex_scratch=flex_scratch)
    res_squares = wp.zeros(rhs.shape[0], dtype=float, device=rhs.device)
    scale_squares = wp.zeros(rhs.shape[0], dtype=float, device=rhs.device)
    wp.launch(
      _pcg_residual_and_scale_squares,
      dim=rhs.shape,
      inputs=[d.qHDiagInv, unit, work, x],
      outputs=[res_squares, scale_squares],
      device=rhs.device,
    )
    wp.launch(
      _check_pcg_convergence(int(m.opt.warn_overflow)),
      dim=rhs.shape[0],
      inputs=[m.opt.tolerance, rhs_squares, res_squares, scale_squares],
      outputs=[overflow_out],
      device=rhs.device,
    )
  wp.launch(_scale, dim=rhs.shape, inputs=[rhs_squares], outputs=[x])


@cache_kernel
def _add_jtdj_mul(is_sparse: bool):
  @wp.kernel(module="unique", enable_backward=False)
  def kernel(
    # Model:
    nv: int,
    # Data in:
    nefc_in: wp.array[int],
    efc_J_rownnz_in: wp.array2d[int],
    efc_J_rowadr_in: wp.array2d[int],
    efc_J_colind_in: wp.array3d[int],
    efc_J_in: wp.array3d[float],
    efc_D_in: wp.array2d[float],
    # In:
    vec_in: wp.array2d[float],
    # Out:
    res_out: wp.array2d[float],
  ):
    worldid, efcid = wp.tid()
    if efcid >= nefc_in[worldid]:
      return
    d_val = efc_D_in[worldid, efcid]
    if d_val == 0.0:
      return
    if wp.static(is_sparse):
      rownnz = efc_J_rownnz_in[worldid, efcid]
      rowadr = efc_J_rowadr_in[worldid, efcid]
      jx = float(0.0)
      for i in range(rownnz):
        sid = rowadr + i
        jx += efc_J_in[worldid, 0, sid] * vec_in[worldid, efc_J_colind_in[worldid, 0, sid]]
      djx = d_val * jx
      for i in range(rownnz):
        sid = rowadr + i
        col = efc_J_colind_in[worldid, 0, sid]
        wp.atomic_add(res_out, worldid, col, efc_J_in[worldid, 0, sid] * djx)  # kernel_analyzer: ignore[atomic]
    else:
      jx = float(0.0)
      for i in range(nv):
        jx += efc_J_in[worldid, efcid, i] * vec_in[worldid, i]
      djx = d_val * jx
      for i in range(nv):
        jval = efc_J_in[worldid, efcid, i]
        if jval != 0.0:
          wp.atomic_add(res_out, worldid, i, jval * djx)  # kernel_analyzer: ignore[atomic]

  return kernel


@wp.kernel(enable_backward=False)
def _dot_worlds(
  # In:
  a: wp.array2d[float],
  b: wp.array2d[float],
  # Out:
  dot_out: wp.array[float],
):
  worldid, dofid = wp.tid()
  wp.atomic_add(dot_out, worldid, a[worldid, dofid] * b[worldid, dofid])  # kernel_analyzer: ignore[atomic]


@wp.kernel(enable_backward=False)
def _cg_scale_factors(
  # In:
  norm_squares: wp.array[float],
  unit_dot_z: wp.array[float],
  inertia_scale: wp.array[float],
  # Out:
  scale_out: wp.array[float],
):
  worldid = wp.tid()
  sq = norm_squares[worldid]
  udz = unit_dot_z[worldid]
  if not wp.isfinite(sq) or sq <= 0.0 or not wp.isfinite(udz):
    scale_out[worldid] = 0.0
    return
  isc = inertia_scale[worldid]
  s_p = wp.sqrt(2.0 / wp.max(MJ_MINVAL, isc * udz))
  s_g = 1.0 / wp.max(MJ_MINVAL, isc)
  scale_out[worldid] = wp.max(s_p, s_g)


@wp.kernel(enable_backward=False)
def _mul_scale(
  # In:
  vec: wp.array2d[float],
  scale: wp.array[float],
  # Out:
  vec_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  vec_out[worldid, dofid] = scale[worldid] * vec[worldid, dofid]


@wp.kernel(enable_backward=False)
def _div_scale(
  # In:
  scale: wp.array[float],
  # Out:
  vec_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  s = scale[worldid]
  vec_out[worldid, dofid] = vec_out[worldid, dofid] / s if s > 0.0 else 0.0


@wp.kernel(enable_backward=False)
def _copy_scaled(
  # In:
  vec: wp.array2d[float],
  sum_squares: wp.array[float],
  # Out:
  vec_out: wp.array2d[float],
):
  worldid, dofid = wp.tid()
  sq = sum_squares[worldid]
  if not wp.isfinite(sq):
    vec_out[worldid, dofid] = wp.nan
  else:
    vec_out[worldid, dofid] = wp.sqrt(sq) * vec[worldid, dofid]


@event_scope
def _cg_constrained_solve(
  m: Model,
  d_bwd: Data,
  x: wp.array,
  rhs: wp.array,
  bc: BackwardContext,
  overflow_out: wp.array | None = None,
):
  """Solves (A + J^T D J) x = rhs matrix-free via the forward's CG solver.

  The right-hand side is normalised per world and scaled so both the initial preconditioned energy
  0.5 * isc * b^T P^{-1} b and gradient norm isc * |b| are at least 1, preventing early termination
  on stiff constraints or small cotangents without modifying solver tolerances or iterations. One
  iterative refinement pass on the true residual recovers full float32 accuracy.
  """
  nworld, nv = rhs.shape
  unit = wp.empty_like(rhs)
  work = wp.empty_like(rhs)
  delta = wp.empty_like(rhs)
  z = wp.empty_like(rhs)
  scaled_rhs = wp.empty_like(rhs)
  unit_dot_z = wp.empty(nworld, dtype=float)
  scale = wp.empty(nworld, dtype=float)
  inertia_scale = wp.empty(nworld, dtype=float)
  zero_nv = wp.zeros((nworld, nv), dtype=float)
  zero_efc = wp.zeros((nworld, d_bwd.njmax), dtype=float)

  solver.launch_inertia_scale(m, d_bwd.M, inertia_scale)
  has_passive = not ((m.opt.disableflags & DisableBit.SPRING) and (m.opt.disableflags & DisableBit.DAMPER))
  need_tw_diag = m.nefmdof > 0 or (m.nflexrodedge > 0 and has_passive)
  need_solve_ld_scratch = d_bwd.qLD.shape[1] > m.qLD_block_total and bool(m.opt.deterministic & DeterminismType.ATOMICS)
  if (
    bc.solver_ctx is not None
    and bc.solver_ctx.Mgrad.shape == (nworld, m.nv_pad)
    and bc.solver_ctx.Jaref.shape[1] == d_bwd.njmax
    and (bc.solver_ctx.tw_diag is not None) == need_tw_diag
    and (bc.solver_ctx.tw_diag is None or bc.solver_ctx.tw_diag.shape == (nworld, nv))
    and (not need_solve_ld_scratch or bc.solver_ctx.solve_ld_scratch is not None)
  ):
    solver_ctx = bc.solver_ctx
  else:
    solver_ctx = solver._create_solver_context(m, d_bwd)

  if solver_ctx.tw_diag is not None:
    derivative.eff_prec_fold(m, d_bwd, tw_diag=solver_ctx.tw_diag)

  opt_lin = dataclasses.replace(
    m.opt,
    disableflags=m.opt.disableflags & ~int(DisableBit.WARMSTART),
    run_qacc_smooth=True,
  )
  m_lin = dataclasses.replace(m, opt=opt_lin)
  d_bwd.overflow.zero_()

  def _cg_pass(b_unit: wp.array, b_squares: wp.array, x_out: wp.array):
    if m.nefmK > 0 or m.nflexrodhinge > 0 or m.efm0_active:
      derivative.eff_prec(m, d_bwd, z, b_unit, x_scratch=solver_ctx.solve_ld_scratch, tw_diag=solver_ctx.tw_diag)
    else:
      smooth.solve_LD(m, d_bwd, d_bwd.qHLD, d_bwd.qHDiagInv, z, b_unit, x_scratch=solver_ctx.solve_ld_scratch)
    unit_dot_z.zero_()
    wp.launch(_dot_worlds, dim=rhs.shape, inputs=[b_unit, z], outputs=[unit_dot_z])
    wp.launch(_cg_scale_factors, dim=nworld, inputs=[b_squares, unit_dot_z, inertia_scale], outputs=[scale])
    wp.launch(_mul_scale, dim=rhs.shape, inputs=[b_unit, scale], outputs=[scaled_rhs])
    solver_ctx.ls_exhausted.zero_()
    d_lin = dataclasses.replace(
      d_bwd,
      qfrc_smooth=scaled_rhs,
      efm_c=zero_nv,
      efm_ca=zero_nv,
      qacc_warmstart=zero_nv,
      qacc_smooth=zero_nv,
      qacc=x_out,
      efc=dataclasses.replace(d_bwd.efc, aref=zero_efc),
    )
    solver._solve(m_lin, d_lin, solver_ctx)
    wp.launch(_div_scale, dim=rhs.shape, inputs=[scale], outputs=[x_out])

  rhs_squares = _normalized(rhs, unit)
  _cg_pass(unit, rhs_squares, x)
  for _ in range(_SOLVE_REFINEMENTS):
    derivative.eff_mul_m(m, d_bwd, work, x)
    wp.launch(
      _add_jtdj_mul(m.is_sparse),
      dim=(nworld, d_bwd.njmax),
      inputs=[
        nv,
        d_bwd.nefc,
        d_bwd.efc.J_rownnz,
        d_bwd.efc.J_rowadr,
        d_bwd.efc.J_colind,
        d_bwd.efc.J,
        d_bwd.efc.D,
        x,
      ],
      outputs=[work],
    )
    wp.launch(_residual, dim=rhs.shape, inputs=[unit], outputs=[work])
    res_squares = _normalized(work, work)
    _cg_pass(work, res_squares, delta)
    wp.launch(_add_scaled, dim=rhs.shape, inputs=[delta, res_squares], outputs=[x])
  if overflow_out is not None:
    wp.launch(_or_overflow, dim=nworld, inputs=[d_bwd.overflow], outputs=[overflow_out])
  wp.launch(_scale, dim=rhs.shape, inputs=[rhs_squares], outputs=[x])


@event_scope
def _newton_constrained_solve(
  m: Model,
  d_bwd: Data,
  x: wp.array,
  rhs: wp.array,
  bc: BackwardContext,
):
  """Solves (A + J^T D J) x = rhs via the forward's Newton Hessian assembly and Cholesky."""
  nworld, nv = rhs.shape
  unit = wp.empty_like(rhs)
  rhs_squares = _normalized(rhs, unit)

  need_hfactor = nv > H_ONE_TILE_MAX
  need_sparse_tiles = nv > solver._SPARSE_BLOCK_CHOLESKY_DIM
  if (
    bc.solver_ctx is not None
    and bc.solver_ctx.h.shape == (nworld, m.nv_pad, m.nv_pad)
    and bc.solver_ctx.Jaref.shape[1] == d_bwd.njmax
    and (not need_hfactor or bc.solver_ctx.hfactor.shape == (nworld, m.nv_pad, m.nv_pad))
    and (not need_sparse_tiles or bc.solver_ctx.h_tile_nz is not None)
  ):
    solver_ctx = bc.solver_ctx
  else:
    solver_ctx = solver._create_solver_context(m, d_bwd)
  solver_ctx.grad.zero_()
  solver_ctx.ls_exhausted.zero_()
  solver_ctx.efm_con, solver_ctx.flex_scratch = derivative.eff_mul_m_scratch(m, d_bwd)

  zero_nv = wp.zeros((nworld, nv), dtype=float)
  zero_efc = wp.zeros((nworld, d_bwd.njmax), dtype=float)
  d_lin = dataclasses.replace(
    d_bwd,
    qfrc_smooth=unit,
    efm_c=zero_nv,
    efm_ca=zero_nv,
    qacc=zero_nv,
    qfrc_constraint=wp.zeros((nworld, nv), dtype=float),
    efc=dataclasses.replace(d_bwd.efc, aref=zero_efc),
  )
  solver.init_context(m, d_lin, solver_ctx, grad=True)
  wp.launch(_copy_scaled, dim=rhs.shape, inputs=[solver_ctx.search, rhs_squares], outputs=[x])


@event_scope
def _solve_adjoint_system(
  m: Model,
  d_bwd: Data,
  lam: wp.array,
  rhs: wp.array,
  has_eq: bool,
  use_newton: bool,
  bc: BackwardContext,
  overflow_out: wp.array | None = None,
):
  """Solves the symmetric adjoint system H lam = rhs via the forward's solver."""
  if use_newton:
    _newton_constrained_solve(m, d_bwd, lam, rhs, bc)
  elif has_eq:
    _cg_constrained_solve(m, d_bwd, lam, rhs, bc, overflow_out)
  else:
    metric_solve(m, d_bwd, lam, rhs, overflow_out)


# Single-source-of-truth field tuples for Model structure and SNH survey caches. Every Model
# scalar and array read in _model_reasons / _stiffness_reasons / _stiffness_survey must appear
# here so cache keys, per-array weakref validation, and gate reads cannot drift apart.
_MODEL_REASON_SCALARS = (
  "nflex",
  "nq",
  "nv",
  "neq",
  "nu",
  "na",
  "ntendon",
  "nplastic",
  "nmocap",
  "nflexrodhinge",
  "nflexrodedge",
  "has_non_simple_flex",
  "has_flex_passive",
  "has_flex_edge_stiff_damp",
  "has_fluid",
  "flg_adhesion",
  "flg_surfacevel",
)
_MODEL_REASON_ARRAYS = (
  "flex_dim",
  "flex_interp",
  "flex_simple",
  "flex_rigid",
  "flex_passive",
  "flex_edgestiffness",
  "flex_edgedamping",
  "flex_edgeequality",
  "flex_stiffnessadr",
  "flex_bendingadr",
  "flex_vertadr",
  "flex_vertbodyid",
  "flex_plasticadr",
  "flex_plasticmode",
  "flex_rod_is_chain",
  "flex_rod_has_twist",
  "flex_rod_root_clamped",
  "flex_rod_tail_clamped",
  "flex_rod_edgeadr",
  "flex_rod_edgenum",
  "flex_rodedge_vert",
  "flex_rodedge_jnt",
  "jnt_type",
  "jnt_bodyid",
  "jnt_qposadr",
  "jnt_dofadr",
  "jnt_pos",
  "jnt_plasticadr",
  "body_parentid",
  "body_weldid",
  "body_dofnum",
  "body_simple",
  "body_dofadr",
  "body_ipos",
  "dof_parentid",
  "eq_type",
  "eq_flex_adr",
  "eq_obj1id",
  "flex_efcnum",
  "flex_efcnnz",
  "body_gravcomp",
  "jnt_limited",
  "jnt_stiffness",
  "jnt_stiffnesspoly",
  "dof_damping",
  "dof_dampingpoly",
  "dof_frictionloss",
)
_STIFFNESS_SURVEY_SCALARS = ("nflex", "nflexelem", "nflexstiffness", "has_flex_snh")
_STIFFNESS_SURVEY_ARRAYS = (
  "flex_stiffness",
  "flex_dim",
  "flex_elem",
  "flex_vert0",
  "flex_size",
  "flex_stiffnessadr",
  "flex_elemadr",
  "flex_elemflexid",
  "flex_vertadr",
  "flex_elemdataadr",
)


class _HostArrays:
  """Lazy `.numpy()` reader restricted to a declared tuple of keyed Model array fields."""

  def __init__(self, m: Model, allowed: tuple[str, ...]):
    self._m = m
    self._allowed = frozenset(allowed)
    self._cache: dict[str, np.ndarray] = {}

  def __getitem__(self, name: str) -> np.ndarray:
    if name not in self._allowed:
      raise KeyError(f"Model array {name!r} is not in the cache key tuple")
    arr = self._cache.get(name)
    if arr is None:
      src = getattr(self._m, name)
      if src.device.is_capturing:
        raise NotImplementedError("call create_backward_context or record a supported step before CUDA graph capture")
      arr = src.numpy()
      self._cache[name] = arr
    return arr


def _cache_key(m: Model, scalars: tuple[str, ...], arrays: tuple[str, ...]) -> tuple[int, ...]:
  return (
    *(int(getattr(m, name)) for name in scalars),
    *(id(getattr(m, name)) for name in arrays),
  )


def _cache_refs(
  m: Model, arrays: tuple[str, ...], cache: dict[tuple[int, ...], Any], key: tuple[int, ...]
) -> tuple[weakref.ReferenceType[wp.array], ...]:
  def _evict(_ref, _cache=cache, _key=key):
    _cache.pop(_key, None)

  return tuple(weakref.ref(getattr(m, name), _evict) for name in arrays)


def _refs_match(m: Model, arrays: tuple[str, ...], refs: tuple[weakref.ReferenceType[wp.array], ...]) -> bool:
  return all(ref() is getattr(m, name) for ref, name in zip(refs, arrays))


@wp.kernel(module="unique", enable_backward=False)
def _snh_stiffness_survey(
  # Model:
  flex_dim: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_elemadr: wp.array[int],
  flex_elemdataadr: wp.array[int],
  flex_stiffnessadr: wp.array[int],
  flex_elem: wp.array[int],
  flex_vert0: wp.array[wp.vec3],
  flex_size: wp.array[wp.vec3],
  flex_stiffness: wp.array[float],
  flex_elemflexid: wp.array[int],
  # Out:
  survey_out: wp.array2d[float],
):
  """Per-element SNH law mix and isotropic-metric residual survey in float64."""
  elemid = wp.tid()
  f = flex_elemflexid[elemid]
  if flex_dim[f] != 3:
    return
  adr = flex_stiffnessadr[f]
  # a zero first entry disables the whole flex
  if adr < 0 or flex_stiffness[adr] == 0.0:
    return
  local_elemid = elemid - flex_elemadr[f]
  k_adr = adr + local_elemid * wp.static(FLEX_STIFFNESS_3D)
  if flex_stiffness[k_adr + 21] == 0.0:
    if survey_out[0, f] == 0.0:
      wp.atomic_max(survey_out, 0, f, 1.0)  # kernel_analyzer: ignore[atomic]
    return
  if survey_out[1, f] == 0.0:
    wp.atomic_max(survey_out, 1, f, 1.0)  # kernel_analyzer: ignore[atomic]

  # Unpack symmetric 6x6 edge metric in float64 and flag any non-finite SNH entry.
  nonfinite = not (
    wp.isfinite(flex_stiffness[k_adr + 21])
    and wp.isfinite(flex_stiffness[k_adr + 22])
    and wp.isfinite(flex_stiffness[k_adr + 23])
  )
  metric = mat66d()
  idx = int(0)
  for i in range(6):
    for j in range(i, 6):
      val = wp.float64(flex_stiffness[k_adr + idx])
      if not wp.isfinite(val):
        nonfinite = True
      metric[i, j] = val
      metric[j, i] = val
      idx += 1

  # Rest-state vertex coordinates in float64: vert0 * (2 * size).
  vadr = flex_vertadr[f]
  eadr = flex_elemdataadr[f] + local_elemid * 4
  s_f = flex_size[f]
  sx = wp.float64(2.0) * wp.float64(s_f[0])
  sy = wp.float64(2.0) * wp.float64(s_f[1])
  sz = wp.float64(2.0) * wp.float64(s_f[2])

  v0_raw = flex_vert0[vadr + flex_elem[eadr]]
  v1_raw = flex_vert0[vadr + flex_elem[eadr + 1]]
  v2_raw = flex_vert0[vadr + flex_elem[eadr + 2]]
  v3_raw = flex_vert0[vadr + flex_elem[eadr + 3]]

  r0 = wp.vec3d(wp.float64(v0_raw[0]) * sx, wp.float64(v0_raw[1]) * sy, wp.float64(v0_raw[2]) * sz)
  r1 = wp.vec3d(wp.float64(v1_raw[0]) * sx, wp.float64(v1_raw[1]) * sy, wp.float64(v1_raw[2]) * sz)
  r2 = wp.vec3d(wp.float64(v2_raw[0]) * sx, wp.float64(v2_raw[1]) * sy, wp.float64(v2_raw[2]) * sz)
  r3 = wp.vec3d(wp.float64(v3_raw[0]) * sx, wp.float64(v3_raw[1]) * sy, wp.float64(v3_raw[2]) * sz)
  for c in range(3):
    if not (wp.isfinite(r0[c]) and wp.isfinite(r1[c]) and wp.isfinite(r2[c]) and wp.isfinite(r3[c])):
      nonfinite = True
  if nonfinite:
    if survey_out[3, f] == 0.0:
      wp.atomic_max(survey_out, 3, f, 1.0)  # kernel_analyzer: ignore[atomic]
    return

  # Elongation of edge e is 2 r_e^T E r_e, in passive.stretch_edge_endpoints(3) order.
  strain = mat66d()
  for e in range(6):
    if e == 0:
      re = r0 - r1
    elif e == 1:
      re = r1 - r2
    elif e == 2:
      re = r2 - r0
    elif e == 3:
      re = r2 - r3
    elif e == 4:
      re = r0 - r3
    else:
      re = r1 - r3
    strain[e, 0] = wp.float64(2.0) * re[0] * re[0]
    strain[e, 1] = wp.float64(2.0) * re[1] * re[1]
    strain[e, 2] = wp.float64(2.0) * re[2] * re[2]
    strain[e, 3] = wp.float64(4.0) * re[0] * re[1]
    strain[e, 4] = wp.float64(4.0) * re[0] * re[2]
    strain[e, 5] = wp.float64(4.0) * re[1] * re[2]

  # Quadratic part of an isotropic energy in Green strain (E00, E11, E22, E01, E02, E12):
  # orthogonal projection of T = S^T M S onto span(B0, B1), where B0 = diag(1, 1, 1, 2, 2, 2)
  # and B1 = outer([1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]). Gram [[15, 3], [3, 9]]^-1 =
  # (1 / 42) [[3, -1], [-1, 5]].
  tensor = wp.transpose(strain) * (metric * strain)
  c0 = tensor[0, 0] + tensor[1, 1] + tensor[2, 2] + wp.float64(2.0) * (tensor[3, 3] + tensor[4, 4] + tensor[5, 5])
  c1 = (
    tensor[0, 0]
    + tensor[0, 1]
    + tensor[0, 2]
    + tensor[1, 0]
    + tensor[1, 1]
    + tensor[1, 2]
    + tensor[2, 0]
    + tensor[2, 1]
    + tensor[2, 2]
  )
  a0 = (wp.float64(3.0) * c0 - c1) / wp.float64(42.0)
  a1 = (-c0 + wp.float64(5.0) * c1) / wp.float64(42.0)

  norm_t_sq = wp.float64(0.0)
  norm_diff_sq = wp.float64(0.0)
  for a in range(6):
    for b in range(6):
      t_ab = tensor[a, b]
      fit_ab = wp.float64(0.0)
      if a == b:
        fit_ab += a0 if a < 3 else wp.float64(2.0) * a0
      if a < 3 and b < 3:
        fit_ab += a1
      diff_ab = t_ab - fit_ab
      norm_t_sq += t_ab * t_ab
      norm_diff_sq += diff_ab * diff_ab

  denom = wp.max(wp.sqrt(norm_t_sq), wp.float64(MJ_MINVAL))
  dev = wp.sqrt(norm_diff_sq) / denom
  dev_f32 = float(dev)
  if not wp.isfinite(dev_f32):
    if survey_out[3, f] == 0.0:
      wp.atomic_max(survey_out, 3, f, 1.0)  # kernel_analyzer: ignore[atomic]
    return
  if dev_f32 > survey_out[2, f]:
    wp.atomic_max(survey_out, 2, f, dev_f32)  # kernel_analyzer: ignore[atomic]


def _stiffness_survey(m: Model) -> tuple[bool, float, bool, bool]:
  """Inspects flex_stiffness on device with a tiny per-flex readback.

  Returns whether a flex mixes default and SNH elements, the largest finite relative deviation of
  an SNH element metric from an isotropic material, whether any SNH element has a non-finite
  metric or rest geometry, and whether any element uses SNH.
  """
  if m.nflex == 0 or m.nflexelem == 0 or m.nflexstiffness == 0:
    return False, 0.0, False, False
  device = m.flex_stiffness.device
  if device.is_capturing:
    raise NotImplementedError("call create_backward_context or record a supported step before CUDA graph capture")
  survey = wp.zeros((4, m.nflex), dtype=float, device=device)
  wp.launch(
    _snh_stiffness_survey,
    dim=m.nflexelem,
    inputs=[
      m.flex_dim,
      m.flex_vertadr,
      m.flex_elemadr,
      m.flex_elemdataadr,
      m.flex_stiffnessadr,
      m.flex_elem,
      m.flex_vert0,
      m.flex_size,
      m.flex_stiffness,
      m.flex_elemflexid,
    ],
    outputs=[survey],
    device=device,
    record_tape=False,
  )
  out = survey.numpy()
  has_default = out[0] != 0.0
  has_snh = out[1] != 0.0
  # The forward keys the Rayleigh damper on the first element but the forces on each element.
  mixed = bool(np.any(has_default & has_snh))
  pure_snh = has_snh & ~has_default
  worst = float(out[2, pure_snh].max()) if np.any(pure_snh) else 0.0
  nonfinite = bool(np.any(out[3, pure_snh] != 0.0)) if np.any(pure_snh) else False
  return mixed, worst, nonfinite, bool(np.any(has_snh))


# Cache by all inspected scalar values and array identities (weakref-validated per array) so
# dataclasses.replace(m) shallow copies hit without retaining models or their device buffers.
_SUPPORTED_CACHE: dict[
  tuple[int, ...],
  tuple[tuple[weakref.ReferenceType[wp.array], ...], tuple[str, ...], int, int, bool, bool],
] = {}
_STIFFNESS_CACHE: dict[
  tuple[int, ...],
  tuple[tuple[weakref.ReferenceType[wp.array], ...], tuple[str, ...]],
] = {}


def _model_reasons(m: Model) -> tuple[list[str], int, int, bool, bool]:
  """Inspects the fixed model structure and caches the verdict per array identity.

  As in adjoint._model_supported, array contents are read once per model: joint stiffness, damping,
  friction loss, limits or gravity compensation edited in place after the first recorded step are
  not re-checked. Option flags and flex_stiffness are checked in step_supported.

  Returns (reasons, need_rows, need_nnz, has_centerline_rod, has_chain_rod) where need_rows and
  need_nnz are the total flex edge equality constraint rows and Jacobian nonzeros across all
  EqType.FLEX records.
  """
  key = _cache_key(m, _MODEL_REASON_SCALARS, _MODEL_REASON_ARRAYS)
  cached = _SUPPORTED_CACHE.get(key)
  if cached is not None and _refs_match(m, _MODEL_REASON_ARRAYS, cached[0]):
    if not cached[1] or m.flex_dim.device.is_capturing:
      return list(cached[1]), cached[2], cached[3], cached[4], cached[5]

  h = _HostArrays(m, _MODEL_REASON_ARRAYS)
  reasons = []
  has_centerline_rod = False
  has_chain_rod = False
  is_chain = np.zeros(m.nflex, dtype=bool)
  flex_rigid = np.zeros(m.nflex, dtype=bool)
  body_weldid = h["body_weldid"]
  twist_jnts: set[int] = set()
  expected_plastic = 0

  if m.nflex == 0:
    reasons.append("the discrete integrator without a flex")
  else:
    flex_dim = h["flex_dim"]
    flex_rigid = h["flex_rigid"]
    is_chain = h["flex_rod_is_chain"]
    if np.any((flex_dim != 1) & (flex_dim != 3)):
      reasons.append("flexes with dimension other than 1 or 3 (2D shells)")
    if np.any((flex_dim == 1) & (h["flex_stiffnessadr"] >= 0)):
      reasons.append("1D flexes with stretch stiffness")
    if np.any(h["flex_interp"] != 0):
      reasons.append("interpolated flexes")
    if m.has_non_simple_flex or not np.all(h["flex_simple"]):
      reasons.append("flex vertices on bodies that are not 3-slider bodies")
    if m.has_flex_passive or np.any(h["flex_passive"] != 0):
      reasons.append("passive flex contact")
    if m.has_flex_edge_stiff_damp or np.any(h["flex_edgestiffness"] != 0.0) or np.any(h["flex_edgedamping"] != 0.0):
      reasons.append("flex edge stiffness or damping")
    flex_eq = h["flex_edgeequality"]
    if np.any((flex_eq != 0) & (flex_eq != 1)):
      reasons.append("flex strain equality constraints")
    if np.any(h["flex_plasticmode"] != 0):
      reasons.append("elastoplastic flexes")
    plastic_adr = h["flex_plasticadr"]
    if np.any((~is_chain) & (plastic_adr >= 0)):
      reasons.append("plasticity on non-chain flexes")
    if np.any((~flex_rigid) & h["flex_rod_has_twist"] & (~is_chain)):
      reasons.append("unsupported 1D rod twist configuration")

    # Validate open 1D DER rod chains: static clamped ends, twist joints, and d.plastic layout.
    rod_edgeadr = h["flex_rod_edgeadr"]
    rod_edgenum = h["flex_rod_edgenum"]
    rodedge_vert = h["flex_rodedge_vert"]
    rodedge_jnt = h["flex_rodedge_jnt"]
    root_clamped = h["flex_rod_root_clamped"]
    tail_clamped = h["flex_rod_tail_clamped"]
    vertadr = h["flex_vertadr"]
    vertbodyid = h["flex_vertbodyid"]
    clamped_moving = False
    dup_twist_jnt = False
    plastic_bad = False
    plastic_used = np.zeros(m.nplastic, dtype=bool)
    for f in range(m.nflex):
      if not is_chain[f] or flex_rigid[f]:
        continue
      eadr = int(rod_edgeadr[f])
      nedge = int(rod_edgenum[f])
      va = int(vertadr[f])
      if root_clamped[f] and nedge > 0:
        b_root = int(vertbodyid[va + int(rodedge_vert[eadr, 0])])
        if int(body_weldid[b_root]) != 0:
          clamped_moving = True
      if tail_clamped[f] and nedge > 0:
        b_tail = int(vertbodyid[va + int(rodedge_vert[eadr + nedge - 1, 1])])
        if int(body_weldid[b_tail]) != 0:
          clamped_moving = True
      for e in range(nedge):
        j = int(rodedge_jnt[eadr + e])
        if j >= 0:
          if j in twist_jnts:
            dup_twist_jnt = True
          twist_jnts.add(j)
      padr = int(plastic_adr[f])
      if padr >= 0:
        size_f = 6 * nedge + max(0, nedge - 1)
        if padr + size_f > m.nplastic or np.any(plastic_used[padr : padr + size_f]):
          plastic_bad = True
        else:
          plastic_used[padr : padr + size_f] = True
        expected_plastic += size_f
    if clamped_moving:
      reasons.append("clamped 1D rod ends on moving bodies")
    if dup_twist_jnt:
      reasons.append("duplicate 1D rod twist joints")
    if plastic_bad:
      reasons.append("malformed 1D rod plastic layout")

    has_chain_rod = bool(m.nflexrodedge > 0 and m.nflexrodhinge > 0 and np.any((flex_dim == 1) & (~flex_rigid) & is_chain))
    has_centerline_rod = bool(
      m.nflexrodhinge > 0 and np.any((flex_dim == 1) & (~flex_rigid) & (~is_chain) & (h["flex_bendingadr"] >= 0))
    )

  if m.nv == 0:
    reasons.append("models with zero degrees of freedom (nv == 0)")

  jnt_type = h["jnt_type"]
  jnt_bodyid = h["jnt_bodyid"]
  jnt_qposadr = h["jnt_qposadr"]
  jnt_dofadr = h["jnt_dofadr"]
  jnt_pos = h["jnt_pos"]
  body_parentid = h["body_parentid"]
  body_dofnum = h["body_dofnum"]
  body_simple = h["body_simple"]
  body_dofadr = h["body_dofadr"]
  body_ipos = h["body_ipos"]
  dof_parentid = h["dof_parentid"]

  if m.nq != m.nv or not np.array_equal(jnt_qposadr, jnt_dofadr):
    reasons.append("models with nq != nv or non-identity qpos/dof mapping")

  twist_bodies: set[int] = set()
  bad_joint = False
  for j in range(len(jnt_type)):
    jt = int(jnt_type[j])
    if j in twist_jnts:
      b = int(jnt_bodyid[j])
      dof = int(jnt_dofadr[j])
      if (
        jt != int(JointType.HINGE)
        or int(body_dofnum[b]) != 1
        or int(dof_parentid[dof]) != -1
        or int(body_weldid[int(body_parentid[b])]) != 0
        or np.any(jnt_pos[:, j] != 0.0)
        or np.any(body_ipos[:, b] != 0.0)
      ):
        bad_joint = True
      twist_bodies.add(b)
    elif jt != int(JointType.SLIDE):
      bad_joint = True
  if bad_joint:
    reasons.append("joints other than flex vertex slide joints and 1D rod twist hinges (rigid bodies)")
  else:
    moving_bad = False
    for b in range(len(body_dofnum)):
      dn = int(body_dofnum[b])
      if dn == 0 or b in twist_bodies:
        continue
      if dn != 3 or int(body_simple[b]) != 2 or int(dof_parentid[int(body_dofadr[b])]) != -1:
        moving_bad = True
    if moving_bad:
      reasons.append("moving bodies that are not free-standing 3-slider bodies")
  if twist_bodies and any(int(body_weldid[b]) in twist_bodies and b not in twist_bodies for b in range(len(body_weldid))):
    reasons.append("bodies welded to a 1D rod twist-hinge body")

  if m.nu or m.na:
    reasons.append("actuators")
  if m.ntendon:
    reasons.append("tendons")
  if m.nmocap:
    reasons.append("mocap bodies")
  need_rows = 0
  need_nnz = 0
  if m.neq:
    eq_type = h["eq_type"]
    if np.any(eq_type != int(EqType.FLEX)):
      reasons.append("equality constraints other than flex edge equality")
    elif m.eq_flex_adr.size:
      flex_ids = h["eq_obj1id"][h["eq_flex_adr"]]
      need_rows = int(np.sum(h["flex_efcnum"][flex_ids]))
      need_nnz = int(np.sum(h["flex_efcnnz"][flex_ids]))
  if np.any(h["jnt_plasticadr"] >= 0):
    reasons.append("joint plasticity")
  if m.nplastic != expected_plastic:
    reasons.append("plasticity other than 1D DER rod reference frames")
  if m.has_fluid:
    reasons.append("fluid forces")
  if m.flg_adhesion:
    reasons.append("adhesion")
  if m.flg_surfacevel:
    reasons.append("surface velocity")
  if np.any(h["body_gravcomp"] != 0.0):
    reasons.append("gravity compensation")
  if np.any(h["jnt_limited"] != 0):
    reasons.append("joint limits")
  if np.any(h["jnt_stiffness"] != 0.0) or np.any(h["jnt_stiffnesspoly"] != 0.0):
    reasons.append("joint stiffness")
  if np.any(h["dof_damping"] != 0.0) or np.any(h["dof_dampingpoly"] != 0.0):
    reasons.append("joint damping")
  if np.any(h["dof_frictionloss"] != 0.0):
    reasons.append("joint friction loss")

  refs = _cache_refs(m, _MODEL_REASON_ARRAYS, _SUPPORTED_CACHE, key)
  _SUPPORTED_CACHE[key] = (refs, tuple(reasons), need_rows, need_nnz, has_centerline_rod, has_chain_rod)
  return reasons, need_rows, need_nnz, has_centerline_rod, has_chain_rod


def _stiffness_reasons(m: Model) -> list[str]:
  """Checks element laws and SNH metrics, re-checking while SNH flex_stiffness is optimised.

  Models without SNH elements and models whose stiffness is not differentiated are checked once.
  The survey reads back four scalars per flex, so during CUDA graph capture it returns the cached
  verdict from create_backward_context (including any rejection) instead of launching a readback.
  """
  key = _cache_key(m, _STIFFNESS_SURVEY_SCALARS, _STIFFNESS_SURVEY_ARRAYS)
  cached = _STIFFNESS_CACHE.get(key)
  if cached is not None and _refs_match(m, _STIFFNESS_SURVEY_ARRAYS, cached[0]):
    cached_reasons = cached[1]
    if m.flex_stiffness.device.is_capturing:
      return list(cached_reasons)
    if not cached_reasons and (not m.has_flex_snh or not m.flex_stiffness.requires_grad):
      return []
  reasons = []
  mixed, anisotropy, nonfinite, has_snh = _stiffness_survey(m)
  if mixed:
    reasons.append("flexes mixing default and stable Neo-Hookean elements")
  if has_snh and not m.has_flex_snh:
    reasons.append("stable Neo-Hookean elements enabled after put_model (m.has_flex_snh is False)")
  if nonfinite:
    reasons.append("stable Neo-Hookean elements with a non-finite stiffness metric or rest geometry")
  if anisotropy > _SNH_ISOTROPY_TOL:
    reasons.append(
      f"stable Neo-Hookean elements with an anisotropic stiffness metric (relative deviation {anisotropy:.1e}); "
      "the analytic eigensystem of the projected Hessian is only differentiable for isotropic materials"
    )
  refs = _cache_refs(m, _STIFFNESS_SURVEY_ARRAYS, _STIFFNESS_CACHE, key)
  _STIFFNESS_CACHE[key] = (refs, tuple(reasons))
  return reasons


def step_supported(m: Model, d: Data, d_out: Data | None = None) -> tuple[str, ...]:
  """Returns the reasons the discrete step of this model has no analytic backward."""
  reasons, need_rows, need_nnz, _has_centerline_rod, _has_chain_rod = _model_reasons(m)
  if not reasons:
    reasons = _stiffness_reasons(m)
  # Option flags can change between steps and are never cached.
  if m.opt.disableflags & (DisableBit.SPRING | DisableBit.DAMPER):
    reasons.append("disabled springs or dampers")
  if m.opt.enableflags & EnableBit.SLEEP:
    reasons.append("sleep")
  if m.opt.solver not in (SolverType.CG, SolverType.NEWTON):
    reasons.append("solvers other than CG and NEWTON")
  if m.opt.iterations <= 0:
    reasons.append("opt.iterations <= 0")
  if m.opt.noslip_iterations > 0:
    reasons.append("noslip solver iterations")
  for name in ("passive", "control", "act_dyn", "act_gain", "act_bias"):
    if getattr(m.callback, name):
      reasons.append(f"the {name} callback")
  datas = (("d", d), ("d_out", d_out)) if d_out is not None else (("d", d),)
  if d_out is not None and m.is_sparse and d.njmax_nnz != d_out.njmax_nnz:
    reasons.append(f"mismatched sparse njmax_nnz between d ({d.njmax_nnz}) and d_out ({d_out.njmax_nnz})")
  if not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.CONTACT)):
    if any(data.njmax and data.naconmax for _, data in datas):
      reasons.append("contacts (disable contacts or constraints; contact rows are not differentiated)")
  eq_enabled = not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.EQUALITY))
  if eq_enabled and need_rows:
    for label, data in datas:
      if data.njmax < need_rows:
        reasons.append(f"{label}.njmax ({data.njmax}) smaller than flex equality rows ({need_rows})")
      if m.is_sparse and data.njmax_nnz < need_nnz:
        reasons.append(f"{label}.njmax_nnz ({data.njmax_nnz}) smaller than flex equality Jacobian nonzeros ({need_nnz})")
  parameters = [
    prefix + name
    for prefix, obj in (("", m), ("opt.", m.opt))
    for name, value in vars(obj).items()
    if isinstance(value, wp.array) and value.size and value.requires_grad and prefix + name not in _PARAMETER_FIELDS
  ]
  if parameters:
    reasons.append("parameter gradients for " + ", ".join(sorted(parameters)))
  inputs = [
    name
    for name in _UNSUPPORTED_USER_FIELDS
    if any(getattr(data, name).size and getattr(data, name).requires_grad for _, data in datas)
  ]
  if inputs:
    reasons.append("input gradients for " + ", ".join(inputs))
  if reasons:
    return (
      "adjoint.step_backward with the discrete integrator supports only stock 1D and 3D flexes and not: " + "; ".join(reasons),
    )
  return ()


@event_scope
def _accumulate_flex_vjp(
  m: Model,
  d: Data,
  d_out: Data,
  d_bwd: Data,
  lam: wp.array,
  xvel: wp.array,
  xlam: wp.array,
  xacc: wp.array,
  has_eq: bool,
  has_centerline_rod: bool,
  has_chain_rod: bool,
  adj_xpos: wp.array,
  adj_xvel: wp.array,
  res_qpos: wp.array,
  res_qvel: wp.array,
):
  """Accumulates local flex-law and edge-equality residual VJPs into state/param grads."""
  nworld = d_bwd.nworld
  xpos = d_bwd.flexvert_xpos
  damping_grad = m.flex_damping.grad if m.flex_damping.requires_grad else None
  length0_grad = m.flexedge_length0.grad if m.flexedge_length0.requires_grad else None
  bending_grad = m.flex_bending.grad if m.flex_bending.requires_grad else None

  # Per-law guards avoid compiling unused module="unique" VJP kernels and cloning scratch buffers.
  if m.nflexelem > 0 and m.nflexstiffness > 0:
    stiffness_grad = m.flex_stiffness.grad if m.flex_stiffness.requires_grad else None
    phi_elem = wp.zeros((nworld, m.nflexelem), dtype=float, requires_grad=True)
    phi_elem.grad.fill_(1.0)
    elem = [
      (m.opt.timestep, None),
      (m.flex_dim, None),
      (m.flex_vertadr, None),
      (m.flex_edgeadr, None),
      (m.flex_elemadr, None),
      (m.flex_elemdataadr, None),
      (m.flex_stiffnessadr, None),
      (m.flex_elemedgeadr, None),
      (m.flex_elem, None),
      (m.flex_elemedge, None),
    ]
    stretch_pairs = [
      *elem,
      (m.flexedge_length0, length0_grad),
      (m.flex_stiffness, stiffness_grad),
      (m.flex_damping, damping_grad),
      (m.flex_rigid, None),
      (m.flexedge_J_rownnz, None),
      (m.flex_elemflexid, None),
      (xpos, adj_xpos),
      (xvel, adj_xvel),
      (xlam, None),
      (xacc, None),
    ]
    adjoint_util._launch_vjp(_flex3d_phi_default, (nworld, m.nflexelem), stretch_pairs, [phi_elem], [phi_elem.grad])
    if m.has_flex_snh:
      # Frozen copies must not alias an array whose gradient Warp would pick up implicitly.
      stiffness_frozen = wp.clone(m.flex_stiffness, requires_grad=False)
      damping_frozen = wp.clone(m.flex_damping, requires_grad=False)
      length0_frozen = wp.clone(m.flexedge_length0, requires_grad=False)
      snh_pairs = [
        *elem,
        (m.flex_vert0, None),
        (m.flexedge_length0, length0_grad),
        (m.flex_size, None),
        (m.flex_stiffness, stiffness_grad),
        (m.flex_damping, damping_grad),
        (m.flex_rigid, None),
        (m.flex_elemflexid, None),
        (xpos, adj_xpos),
        (xvel, adj_xvel),
        (xpos, None),
        (xvel, None),
        (stiffness_frozen, None),
        (damping_frozen, None),
        (length0_frozen, None),
        (xlam, None),
        (xacc, None),
        (_SNH_MODES, _SNH_MODES),
      ]
      adjoint_util._launch_vjp(_flex3d_phi_snh, (nworld, m.nflexelem), snh_pairs, [phi_elem], [phi_elem.grad])

  if has_centerline_rod:
    phi_cl = wp.zeros((nworld, m.nflexrodhinge), dtype=float, requires_grad=True)
    phi_cl.grad.fill_(1.0)
    cl_pairs = [
      (m.opt.timestep, None),
      (m.flex_vertadr, None),
      (m.flex_bending, bending_grad),
      (m.flex_damping, damping_grad),
      (m.flex_rigid, None),
      (m.flex_rodhinge_map, None),
      (m.flex_rod_is_chain, None),
      (xpos, adj_xpos),
      (xvel, adj_xvel),
      (xlam, None),
      (xacc, None),
    ]
    adjoint_util._launch_vjp(_flex1d_centerline_phi, (nworld, m.nflexrodhinge), cl_pairs, [phi_cl], [phi_cl.grad])

  if has_chain_rod:
    edge_t = wp.zeros((nworld, m.nflexrodedge), dtype=wp.vec3)
    edge_u = wp.zeros((nworld, m.nflexrodedge), dtype=wp.vec3)
    edge_tp = wp.zeros((nworld, m.nflexrodedge), dtype=wp.vec3)
    edge_l = wp.zeros((nworld, m.nflexrodedge), dtype=float)
    edge_mode = wp.zeros((nworld, m.nflexrodedge), dtype=int)
    edge_anchored = wp.zeros((nworld, m.nflexrodedge), dtype=bool)
    eval_chain_ok = wp.zeros((nworld, m.nflex), dtype=bool)
    ref_chain_ok = wp.zeros((nworld, m.nflex), dtype=bool)
    chain_has_ktheta = wp.zeros((nworld, m.nflex), dtype=bool)
    hinge_dpsi_shift = wp.zeros((nworld, m.nflexrodhinge), dtype=float)

    wp.launch(
      _flex1d_chain_replay,
      dim=(nworld, m.nflex),
      inputs=[
        m.flex_vertadr,
        m.flex_bendingadr,
        m.flex_plasticadr,
        m.flex_vertbodyid,
        m.flex_bending,
        m.flex_rigid,
        m.flex_rod_is_chain,
        m.flex_rod_root_clamped,
        m.flex_rod_tail_clamped,
        m.flex_rod_hingeadr,
        m.flex_rod_edgeadr,
        m.flex_rod_edgenum,
        m.flex_rodedge_vert,
        d_bwd.plastic,
        d_bwd.xquat,
        xpos,
        d_bwd.flex_rod_ref_ok,
        d_bwd.flex_rod_frame0_loc,
        d_bwd.flex_rod_frame0_ref,
        d_bwd.flex_rod_tail_loc,
      ],
      outputs=[
        edge_t,
        edge_u,
        edge_tp,
        edge_l,
        edge_mode,
        edge_anchored,
        eval_chain_ok,
        ref_chain_ok,
        chain_has_ktheta,
        hinge_dpsi_shift,
      ],
    )

    adj_edge_t = wp.zeros((nworld, m.nflexrodedge), dtype=wp.vec3)
    adj_edge_u = wp.zeros((nworld, m.nflexrodedge), dtype=wp.vec3)
    adj_edge_tp = wp.zeros((nworld, m.nflexrodedge), dtype=wp.vec3)
    has_plastic_out_grad = d_out.plastic.grad is not None and d_out.plastic.size > 0
    adj_plastic_out_arg = d_out.plastic.grad if has_plastic_out_grad else d_bwd.plastic

    phi_chain = wp.zeros((nworld, m.nflexrodhinge), dtype=float, requires_grad=True)
    phi_chain.grad.fill_(1.0)
    chain_pairs = [
      (m.opt.timestep, None),
      (m.qpos0, None),
      (m.jnt_qposadr, None),
      (m.jnt_dofadr, None),
      (m.flex_vertadr, None),
      (m.flex_plasticadr, None),
      (m.flex_bending, bending_grad),
      (m.flex_damping, damping_grad),
      (m.flex_rigid, None),
      (m.flex_rodhinge_map, None),
      (m.flex_rod_is_chain, None),
      (m.flex_rod_has_twist, None),
      (m.flex_rod_hingeadr, None),
      (m.flex_rod_edgeadr, None),
      (m.flex_rod_edgenum, None),
      (m.flex_rodedge_jnt, None),
      (d_bwd.qpos, res_qpos),
      (d_bwd.qvel, res_qvel),
      (d_bwd.qacc, None),
      (d_bwd.flex_rodhinge_om0, None),
      (lam, None),
      (xpos, adj_xpos),
      (xvel, adj_xvel),
      (xlam, None),
      (xacc, None),
      (edge_t, adj_edge_t),
      (edge_u, adj_edge_u),
      (edge_tp, adj_edge_tp),
      (edge_anchored, None),
      (eval_chain_ok, None),
      (ref_chain_ok, None),
      (chain_has_ktheta, None),
      (hinge_dpsi_shift, None),
      (has_plastic_out_grad, None),
      (adj_plastic_out_arg, None),
    ]
    adjoint_util._launch_vjp(_flex1d_chain_phi, (nworld, m.nflexrodhinge), chain_pairs, [phi_chain], [phi_chain.grad])

    wp.launch(
      _flex1d_chain_director_vjp,
      dim=(nworld, m.nflex),
      inputs=[
        m.flex_vertadr,
        m.flex_plasticadr,
        m.flex_vertbodyid,
        m.flex_rigid,
        m.flex_rod_is_chain,
        m.flex_rod_edgeadr,
        m.flex_rod_edgenum,
        m.flex_rodedge_vert,
        d_bwd.plastic,
        d_bwd.xquat,
        d_bwd.flex_rod_frame0_loc,
        d_bwd.flex_rod_frame0_ref,
        d_bwd.flex_rod_tail_loc,
        edge_t,
        edge_u,
        edge_l,
        edge_mode,
        eval_chain_ok,
        ref_chain_ok,
        adj_edge_tp,
        d_out.plastic.grad,
      ],
      outputs=[adj_edge_t, adj_edge_u, adj_xpos, d.plastic.grad],
    )

  if has_eq:
    solref_grad = m.eq_solref.grad if m.eq_solref.requires_grad else None
    solimp_grad = m.eq_solimp.grad if m.eq_solimp.requires_grad else None
    phi_eq = wp.zeros((nworld, m.eq_flex_adr.size, m.nflexedge), dtype=float, requires_grad=True)
    phi_eq.grad.fill_(1.0)
    eq_pairs = [
      (m.opt.timestep, None),
      (m.flex_vertadr, None),
      (m.flex_edgeadr, None),
      (m.flex_edgenum, None),
      (m.flex_edge, None),
      (m.flexedge_length0, length0_grad),
      (m.flexedge_invweight0, None),
      (m.eq_obj1id, None),
      (m.eq_solref, solref_grad),
      (m.eq_solimp, solimp_grad),
      (m.eq_flex_adr, None),
      (m.flexedge_efcadr, None),
      (d_bwd.eq_active, None),
      (xpos, adj_xpos),
      (xvel, adj_xvel),
      (xlam, None),
      (xacc, None),
    ]
    adjoint_util._launch_vjp(_flex_eq_phi, (nworld, m.eq_flex_adr.size, m.nflexedge), eq_pairs, [phi_eq], [phi_eq.grad])


@event_scope
def step_backward(m: Model, d: Data, d_out: Data, bc: BackwardContext):
  """Maps d_out state gradients to d and to supported flex/equality parameters.

  Reads d.qpos, d.qvel, d.plastic, d.eq_active and d_out.qacc. Position-dependent quantities are
  recomputed on bc.scratch, so d_out may have been refreshed by fwd_kinematics since the step.

  Body and site poses of d_out are step outputs computed before integration, as for the other
  integrators: their gradients map to d.qpos through the kinematics at d.qpos and are consumed.
  Overwritten output gradients on d_out are zeroed after accumulation into d.

  Iterative adjoint solves (matrix-free PCG and CG) OR ``OverflowType.ITERATIONS`` into
  ``d_out.overflow`` (and may emit the overflow warning) if they do not converge within
  ``m.opt.iterations``; the direct Newton Cholesky branch (``SolverType.NEWTON`` with
  ``d.njmax > 0``) does not write ``d_out.overflow``.

  Worlds with non-finite input state or output cotangents short-circuit the replay and adjoint
  solve so healthy worlds keep finite state gradients (and finite per-world batched parameter
  gradients), while shared Model parameter gradients follow sum-over-worlds semantics and become
  NaN if any world is non-finite (matching rigid adjoint.py).
  """
  nworld, nv = d.nworld, m.nv
  _reasons, _need_rows, _need_nnz, has_centerline_rod, has_chain_rod = _model_reasons(m)
  scratch = bc.scratch
  if scratch.nworld < nworld:
    raise ValueError(f"BackwardContext nworld ({scratch.nworld}) is smaller than Data nworld ({nworld})")
  if scratch.njmax < d.njmax:
    raise ValueError(f"BackwardContext njmax ({scratch.njmax}) is smaller than Data njmax ({d.njmax})")
  if m.is_sparse and scratch.njmax_nnz < d.njmax_nnz:
    raise ValueError(f"BackwardContext njmax_nnz ({scratch.njmax_nnz}) is smaller than Data njmax_nnz ({d.njmax_nnz})")
  has_eq = bool(m.eq_flex_adr.size and d.njmax > 0 and not (m.opt.disableflags & (DisableBit.CONSTRAINT | DisableBit.EQUALITY)))
  use_newton = m.opt.solver == SolverType.NEWTON and d.njmax > 0

  adj_qvel = wp.empty((nworld, nv), dtype=float)
  adj_qacc = wp.empty((nworld, nv), dtype=float)
  nonfinite = wp.zeros(nworld, dtype=int)
  wp.launch(
    _integrator_vjp,
    dim=(nworld, nv),
    inputs=[m.opt.timestep, d.qpos, d.qvel, d_out.qacc, d_out.qpos.grad, d_out.qvel.grad, d_out.qacc.grad],
    outputs=[adj_qvel, adj_qacc, nonfinite],
  )

  # Short-circuit worlds with non-finite state/cotangent before replay and iterative solves so
  # NaN states never burn full opt.iterations in PCG/CG, then restore NaN into lam for those worlds.
  wp.launch(_check_plastic_finite, dim=(nworld, m.nplastic), inputs=[d.plastic], outputs=[nonfinite])
  adj_qacc_clean = wp.empty((nworld, nv), dtype=float)
  wp.launch(
    _sanitize_bwd_state,
    dim=(nworld, nv),
    inputs=[m.qpos0, d.qpos, d.qvel, d_out.qacc, adj_qacc, nonfinite],
    outputs=[scratch.qpos, scratch.qvel, scratch.qacc, adj_qacc_clean],
  )
  wp.launch(_sanitize_plastic, dim=(nworld, m.nplastic), inputs=[d.plastic, nonfinite], outputs=[scratch.plastic])

  d_bwd = dataclasses.replace(
    scratch,
    nworld=nworld,
    eq_active=d.eq_active,
    mocap_pos=d.mocap_pos,
    mocap_quat=d.mocap_quat,
  )

  # Replay the position stage of forward.forward; the metric factorisation may have been skipped.
  smooth.kinematics(m, d_bwd)
  smooth.com_pos(m, d_bwd)
  smooth.flex(m, d_bwd)
  smooth.crb(m, d_bwd)
  if has_eq:
    d_bwd.nacon.zero_()
    constraint.make_constraint(m, d_bwd)
  elif use_newton:
    d_bwd.ne.zero_()
    d_bwd.nf.zero_()
    d_bwd.nl.zero_()
    d_bwd.nefc.zero_()
    d_bwd.nacon.zero_()
    d_bwd.efc.jtdaj_nblock.zero_()
  derivative.eff_build(m, d_bwd)
  derivative.eff_shift(m, d_bwd)
  derivative.eff_actuation(dataclasses.replace(m, opt=dataclasses.replace(m.opt, run_qacc_smooth=True)), d_bwd)
  if has_eq:
    constraint.regularize_constraint(m, d_bwd)

  lam = wp.empty((nworld, nv), dtype=float)
  _solve_adjoint_system(m, d_bwd, lam, adj_qacc_clean, has_eq, use_newton, bc, d_out.overflow)
  wp.launch(_fill_nonfinite_nan, dim=(nworld, nv), inputs=[nonfinite], outputs=[lam])

  # The stretch/bending forces, Hessians, dampers and edge equalities act on world-frame vertices
  # (and 1D rod twist DOFs directly in res_qpos / res_qvel).
  xlam = wp.empty((nworld, m.nflexvert), dtype=wp.vec3)
  xacc = wp.empty((nworld, m.nflexvert), dtype=wp.vec3)
  xvel = wp.empty((nworld, m.nflexvert), dtype=wp.vec3)
  passive.flex_gather(m, d_bwd, xlam, lam)
  passive.flex_gather(m, d_bwd, xacc, d_bwd.qacc)
  passive.flex_gather(m, d_bwd, xvel, d_bwd.qvel)

  adj_xpos = wp.zeros((nworld, m.nflexvert), dtype=wp.vec3)
  adj_xvel = wp.zeros((nworld, m.nflexvert), dtype=wp.vec3)
  res_qpos = wp.zeros((nworld, nv), dtype=float)
  res_qvel = wp.zeros((nworld, nv), dtype=float)
  _accumulate_flex_vjp(
    m,
    d,
    d_out,
    d_bwd,
    lam,
    xvel,
    xlam,
    xacc,
    has_eq,
    has_centerline_rod,
    has_chain_rod,
    adj_xpos,
    adj_xvel,
    res_qpos,
    res_qvel,
  )

  passive.flex_scatter(m, d_bwd, res_qpos, adj_xpos)
  passive.flex_scatter(m, d_bwd, res_qvel, adj_xvel)

  kinematics = [getattr(d_out, name) for name in _KINEMATICS_OUT_FIELDS]
  kinematics = [array for array in kinematics if array.size and array.grad is not None]
  if kinematics:
    bc.adj_qpos.zero_()
    bc.adj_mocap_pos.zero_()
    bc.adj_mocap_quat.zero_()
    forward_adjoint.kinematics_backward(m, d_out, d_bwd, bc)
    wp.launch(adjoint_util._accum_cols, dim=(nworld, nv), inputs=[bc.adj_qpos], outputs=[res_qpos])
    for array in kinematics:
      array.grad.zero_()

  wp.launch(
    _write_input_adjoints,
    dim=(nworld, nv),
    inputs=[d_out.qpos.grad, adj_qvel, res_qpos, res_qvel, nonfinite],
    outputs=[d.qpos.grad, d.qvel.grad],
  )
  if d.plastic.grad is not None:
    wp.launch(_fill_nonfinite_nan, dim=(nworld, m.nplastic), inputs=[nonfinite], outputs=[d.plastic.grad])

  # Applied forces enter qfrc_smooth linearly; rooted 3-slider Jacobians do not depend on qpos.
  if d.qfrc_applied.grad is not None:
    wp.launch(adjoint_util._accum_cols, dim=(nworld, nv), inputs=[lam], outputs=[d.qfrc_applied.grad])
  if d.xfrc_applied.grad is not None:
    wp.launch(
      forward_adjoint._xfrc_applied_vjp,
      dim=(nworld, m.nbody),
      inputs=[
        nv,
        m.body_parentid,
        m.body_rootid,
        m.dof_bodyid,
        m.body_isdofancestor,
        d_bwd.xipos,
        d_bwd.subtree_com,
        d_bwd.cdof,
        lam,
      ],
      outputs=[d.xfrc_applied.grad],
    )
  for name in _USER_FIELDS:
    src, dst = getattr(d, name), getattr(d_out, name)
    if src.grad is not None and dst.grad is not None and src.grad.ptr != dst.grad.ptr:
      wp.launch(_accum_user_adjoint, dim=src.shape, inputs=[dst.grad], outputs=[src.grad])

  # Overwritten outputs and distinct user-input copies must be consumed after accumulation.
  for name in _STEP_OUT_FIELDS + _USER_FIELDS:
    output = getattr(d_out, name)
    source = getattr(d, name)
    if output.grad is not None and (source.grad is None or output.grad.ptr != source.grad.ptr):
      output.grad.zero_()
