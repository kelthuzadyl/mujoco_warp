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
"""Analytic backward kernels and validation for stock 1D rod flex elasticity.

Covers both non-chain 1D centerline rods (`flex_rod_is_chain == False`, single-hinge and
hinge-pair stencils) and open 1D discrete-elastic-rod (DER) chains (`flex_rod_is_chain == True`,
anisotropic bending, twist DOFs, time-parallel director transport in `d.plastic`, and the folded
single-hinge fallback). Imported lazily from `mujoco_warp._src.diff.flex`.

See `mujoco_warp._src.diff.flex` for the per-mode `flex_bending` slot differentiation contract,
on-device survey rejections, cache contract, and point-discontinuity / folded-hinge limits.
"""

import weakref

import numpy as np
import warp as wp

from mujoco_warp._src import diff
from mujoco_warp._src import math
from mujoco_warp._src import support
from mujoco_warp._src.diff import flex
from mujoco_warp._src.types import MJ_MINVAL
from mujoco_warp._src.types import ROD_HINGE_SIZE
from mujoco_warp._src.types import Data
from mujoco_warp._src.types import DeterminismType
from mujoco_warp._src.types import Model
from mujoco_warp._src.types import mat43
from mujoco_warp._src.warp_util import cache_kernel
from mujoco_warp._src.warp_util import event_scope

# The per-hinge residual kernels differentiate through @wp.funcs defined here.
wp.set_module_options({"enable_backward": True})

# Smoothing of curved rod references at zero curvature, relative to the reference curvature
# (matches passive._ROD_SMOOTH).
_ROD_SMOOTH = 1.0e-4

_BENDING_SURVEY_SCALARS = ("nflex", "nflexbending", "nflexrodhinge", "nefmK")
_BENDING_SURVEY_ARRAYS = (
  "body_weldid",
  "body_dofnum",
  "body_dofadr",
  "flex_vertadr",
  "flex_vertnum",
  "flex_bendingadr",
  "flex_vertbodyid",
  "flex_bending",
  "flex_rigid",
  "flex_rodhinge_map",
  "flex_rod_hingeadr",
  "flex_rod_is_chain",
  "flex_rod_is_box",
  "flex_rod_box_size",
  "flex_rod_edgeadr",
  "flex_rod_edgenum",
  "flex_rodedge_vert",
  "flex_rodedge_jnt",
  "efm_K_rownnz",
  "efm_K_rowadr",
  "efm_K_colind",
)

_BENDING_CACHE: dict[
  tuple[int, ...],
  tuple[tuple[weakref.ReferenceType[wp.array], ...], tuple[str, ...]],
] = {}


@wp.func
def _hypot2(a: float, b: float) -> float:
  """Overflow-safe sqrt(a^2 + b^2) with exact smooth VJP and midpoint subgradient 0 at (0, 0)."""
  aa = wp.abs(a)
  ab = wp.abs(b)
  m = wp.max(aa, ab)
  if m == 0.0:
    return 0.0
  sa = aa / m
  sb = ab / m
  return m * wp.sqrt(sa * sa + sb * sb)


@wp.func_grad(_hypot2)
def _adj_hypot2(a: float, b: float, ret_bar: float):
  aa = wp.abs(a)
  ab = wp.abs(b)
  m = wp.max(aa, ab)
  if m > 0.0:
    sa = a / m
    sb = b / m
    h = wp.sqrt(sa * sa + sb * sb)
    wp.adjoint[a] += ret_bar * (sa / h)
    wp.adjoint[b] += ret_bar * (sb / h)


@wp.func
def _hypot3(v: wp.vec3) -> float:
  """Overflow- and underflow-safe |v| with exact smooth VJP and midpoint subgradient 0 at 0."""
  ax = wp.abs(v[0])
  ay = wp.abs(v[1])
  az = wp.abs(v[2])
  m = wp.max(wp.max(ax, ay), az)
  if m == 0.0:
    return 0.0
  sx = ax / m
  sy = ay / m
  sz = az / m
  return m * wp.sqrt(sx * sx + sy * sy + sz * sz)


@wp.func_grad(_hypot3)
def _adj_hypot3(v: wp.vec3, ret_bar: float):
  ax = wp.abs(v[0])
  ay = wp.abs(v[1])
  az = wp.abs(v[2])
  m = wp.max(wp.max(ax, ay), az)
  if m > 0.0:
    sx = v[0] / m
    sy = v[1] / m
    sz = v[2] / m
    h = wp.sqrt(sx * sx + sy * sy + sz * sz)
    wp.adjoint[v] += ret_bar * wp.vec3(sx / h, sy / h, sz / h)


@wp.func
def _norm_vec3(v: wp.vec3) -> float:
  """Euclidean norm |v| with single-division VJP (|v| >= MJ_MINVAL)."""
  return wp.sqrt(wp.dot(v, v))


@wp.func_grad(_norm_vec3)
def _adj_norm_vec3(v: wp.vec3, ret_bar: float):
  r = wp.sqrt(wp.dot(v, v))
  wp.adjoint[v] += ret_bar * (v / r)


@wp.func
def _unit_vec3(v: wp.vec3) -> wp.vec3:
  """Unit direction v / |v| with single-division VJP (|v| >= MJ_MINVAL)."""
  return v / wp.sqrt(wp.dot(v, v))


@wp.func_grad(_unit_vec3)
def _adj_unit_vec3(v: wp.vec3, ret_bar: wp.vec3):
  r = wp.sqrt(wp.dot(v, v))
  n = v / r
  wp.adjoint[v] += (ret_bar - wp.dot(ret_bar, n) * n) / r


@wp.func
def _unit_vec2(x: float, y: float) -> wp.vec2:
  """Unit 2D direction (x, y) / hypot(x, y) with single-division VJP (hypot >= MJ_MINVAL)."""
  r = _hypot2(x, y)
  return wp.vec2(x / r, y / r)


@wp.func_grad(_unit_vec2)
def _adj_unit_vec2(x: float, y: float, ret_bar: wp.vec2):
  r = _hypot2(x, y)
  nx = x / r
  ny = y / r
  dot_bn = ret_bar[0] * nx + ret_bar[1] * ny
  wp.adjoint[x] += (ret_bar[0] - dot_bn * nx) / r
  wp.adjoint[y] += (ret_bar[1] - dot_bn * ny) / r


@wp.func
def _rod_hinge_diff(xa: wp.vec3, xv: wp.vec3, xb: wp.vec3) -> tuple[bool, wp.vec3, wp.mat33, wp.mat33]:
  """Branch- and sqrt-safe curvature binormal matching passive._rod_hinge for Warp AD."""
  e0 = xv - xa
  e1 = xb - xv
  l0_sq = wp.dot(e0, e0)
  l1_sq = wp.dot(e1, e1)
  if l0_sq < MJ_MINVAL * MJ_MINVAL or l1_sq < MJ_MINVAL * MJ_MINVAL:
    return False, wp.vec3(0.0), wp.mat33(0.0), wp.mat33(0.0)
  l0 = _norm_vec3(e0)
  l1 = _norm_vec3(e1)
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
  """Branch-safe single-hinge weights avoiding 0/0 and small-kb0 overflow/underflow."""
  r2 = wp.dot(kb, kb)
  I3 = wp.identity(n=3, dtype=float)
  Wd = (2.0 * k) * I3
  nn = wp.mat33(0.0)
  r = float(0.0)
  has_r = r2 >= MJ_MINVAL * MJ_MINVAL
  if has_r:
    r = _norm_vec3(kb)
    n = _unit_vec3(kb)
    nn = wp.outer(n, n)
    Wd = (2.0 * k) * nn
  else:
    r = _hypot3(kb)

  if kb0 == 0.0:
    return (2.0 * k) * kb, (2.0 * k) * I3, Wd

  eps_root = wp.static(_ROD_SMOOTH)
  gam = wp.static((1.0 + _ROD_SMOOTH * _ROD_SMOOTH) ** 0.5)
  gam_over_e = wp.static(((1.0 + _ROD_SMOOTH * _ROD_SMOOTH) ** 0.5) / _ROD_SMOOTH)
  if r == 0.0:
    return (2.0 * k * (1.0 - gam_over_e)) * kb, wp.mat33(0.0), Wd

  # Parameterize via rs = sqrt(r^2 + (e*kb0)^2) = kb0 * rho so small kb0 > 0 never overflows
  # (r / kb0)^2 or underflows 1 / rho^3 in float32 AD.
  er0 = eps_root * kb0
  rs = _hypot2(r, er0)
  inv_rs = 1.0 / rs
  s = 1.0 - (gam * kb0) * inv_rs
  g = (2.0 * k * s) * kb

  Wk = wp.mat33(0.0)
  if has_r:
    u = er0 * inv_rs
    tang = wp.max(0.0, s)
    rad = wp.max(0.0, 1.0 - gam_over_e * (u * u * u))
    Wk = (2.0 * k) * (tang * (I3 - nn) + rad * nn)
  return g, Wk, Wd


@wp.func
def _orthogonals_diff(a: wp.vec3) -> tuple[wp.vec3, wp.vec3]:
  """Differentiable math.orthogonals for a unit tangent vector a."""
  ref = wp.vec3(0.0, 1.0, 0.0)
  if not (-0.5 < a[1] and a[1] < 0.5):
    ref = wp.vec3(0.0, 0.0, 1.0)
  b_raw = ref - a * wp.dot(a, ref)
  b = _unit_vec3(b_raw)
  c = wp.cross(a, b)
  return b, c


@wp.func
def _rod_pair_diff(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3) -> tuple[bool, wp.vec4, mat43, mat43, mat43, mat43]:
  """Differentiable rod hinge pair using branch- and sqrt-safe helpers."""
  oka, kba, A0, A1 = _rod_hinge_diff(x0, x1, x2)
  okb, kbb, B0, B1 = _rod_hinge_diff(x1, x2, x3)
  edge = x2 - x1
  ledge_sq = wp.dot(edge, edge)
  if not oka or not okb or ledge_sq < MJ_MINVAL * MJ_MINVAL:
    return False, wp.vec4(0.0), mat43(), mat43(), mat43(), mat43()

  u, v = _orthogonals_diff(_unit_vec3(edge))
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

  J0 = flex.rows4(-ua0, -va0, z3, z3)
  J1 = flex.rows4(ua0 - ua1, va0 - va1, -ub0, -vb0)
  J2 = flex.rows4(ua1, va1, ub0 - ub1, vb0 - vb1)
  J3 = flex.rows4(z3, z3, ub1, vb1)
  return True, om, J0, J1, J2, J3


@wp.func
def _rod_pair_weights_diff(
  om: wp.vec4, w0: float, w1: float, r0a: float, r0b: float, tc: float, ts: float
) -> tuple[wp.vec4, wp.mat44, wp.mat44]:
  """Branch-safe hinge-pair weights avoiding wp.where 0/0 and small-r0 cancellation."""
  kt = _hypot2(tc, ts)

  eps_root = wp.static(_ROD_SMOOTH)
  gam = wp.static((1.0 + _ROD_SMOOTH * _ROD_SMOOTH) ** 0.5)
  gam_over_e = wp.static(((1.0 + _ROD_SMOOTH * _ROD_SMOOTH) ** 0.5) / _ROD_SMOOTH)

  ra2 = om[0] * om[0] + om[1] * om[1]
  has_ra = ra2 >= MJ_MINVAL * MJ_MINVAL
  ra = _hypot2(om[0], om[1])
  na0 = float(0.0)
  na1 = float(0.0)
  if has_ra:
    na = _unit_vec2(om[0], om[1])
    na0 = na[0]
    na1 = na[1]
  sa = float(1.0)
  alpa = float(0.0)
  ua = float(1.0)
  cs_a = float(0.0)
  if r0a > 0.0:
    if ra > 0.0:
      er0a = eps_root * r0a
      rsa = _hypot2(ra, er0a)
      inv_rsa = 1.0 / rsa
      sa = 1.0 - (gam * r0a) * inv_rsa
      alpa = gam * inv_rsa
      ua = er0a * inv_rsa
      cs_a = ra * inv_rsa
    else:
      sa = 1.0 - gam_over_e
      alpa = gam_over_e / r0a

  rb2 = om[2] * om[2] + om[3] * om[3]
  has_rb = rb2 >= MJ_MINVAL * MJ_MINVAL
  rb = _hypot2(om[2], om[3])
  nb0 = float(0.0)
  nb1 = float(0.0)
  if has_rb:
    nb = _unit_vec2(om[2], om[3])
    nb0 = nb[0]
    nb1 = nb[1]
  sb = float(1.0)
  alpb = float(0.0)
  ub = float(1.0)
  cs_b = float(0.0)
  if r0b > 0.0:
    if rb > 0.0:
      er0b = eps_root * r0b
      rsb = _hypot2(rb, er0b)
      inv_rsb = 1.0 / rsb
      sb = 1.0 - (gam * r0b) * inv_rsb
      alpb = gam * inv_rsb
      ub = er0b * inv_rsb
      cs_b = rb * inv_rsb
    else:
      sb = 1.0 - gam_over_e
      alpb = gam_over_e / r0b

  nta0 = alpa * om[0]
  nta1 = alpa * om[1]
  ntb0 = alpb * om[2]
  ntb1 = alpb * om[3]

  rad_ma = float(1.0)
  na_perp0 = float(1.0)
  na_perp1 = float(1.0)
  if has_ra:
    rad_ma = ua * ua
    na_perp0 = na1 * na1
    na_perp1 = na0 * na0
  Ma00 = alpa * (na_perp0 + rad_ma * na0 * na0)
  Ma01 = alpa * (rad_ma - 1.0) * na0 * na1
  Ma11 = alpa * (na_perp1 + rad_ma * na1 * na1)

  rad_mb = float(1.0)
  nb_perp0 = float(1.0)
  nb_perp1 = float(1.0)
  if has_rb:
    rad_mb = ub * ub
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
    if has_ra:
      tanga = wp.max(0.0, sa)
      rada = wp.max(0.0, 1.0 - gam_over_e * (ua * ua * ua))
    else:
      tanga = float(0.0)
      rada = float(0.0)
  tangb = float(1.0)
  radb = float(1.0)
  if r0b > 0.0:
    if has_rb:
      tangb = wp.max(0.0, sb)
      radb = wp.max(0.0, 1.0 - gam_over_e * (ub * ub * ub))
    else:
      tangb = float(0.0)
      radb = float(0.0)

  Wka00 = 2.0 * w0 * (tanga * na_perp0 + rada * na0 * na0)
  Wka01 = 2.0 * w0 * (rada - tanga) * na0 * na1
  Wka11 = 2.0 * w0 * (tanga * na_perp1 + rada * na1 * na1)

  Wkb00 = 2.0 * w1 * (tangb * nb_perp0 + radb * nb0 * nb0)
  Wkb01 = 2.0 * w1 * (radb - tangb) * nb0 * nb1
  Wkb11 = 2.0 * w1 * (tangb * nb_perp1 + radb * nb1 * nb1)

  MaTt00 = Ma00 * tc - Ma01 * ts
  MaTt01 = Ma00 * ts + Ma01 * tc
  MaTt10 = Ma01 * tc - Ma11 * ts
  MaTt11 = Ma01 * ts + Ma11 * tc

  Kab00 = -2.0 * (MaTt00 * Mb00 + MaTt01 * Mb01)
  Kab01 = -2.0 * (MaTt00 * Mb01 + MaTt01 * Mb11)
  Kab10 = -2.0 * (MaTt10 * Mb00 + MaTt11 * Mb01)
  Kab11 = -2.0 * (MaTt10 * Mb01 + MaTt11 * Mb11)

  if kt > 0.0:
    Ma2_00 = Ma00 * Ma00 + Ma01 * Ma01
    Ma2_01 = Ma00 * Ma01 + Ma01 * Ma11
    Ma2_11 = Ma01 * Ma01 + Ma11 * Ma11

    Mb2_00 = Mb00 * Mb00 + Mb01 * Mb01
    Mb2_01 = Mb00 * Mb01 + Mb01 * Mb11
    Mb2_11 = Mb01 * Mb01 + Mb11 * Mb11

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
  else:
    Wk = wp.mat44(
      Wka00,
      Wka01,
      Kab00,
      Kab01,
      Wka01,
      Wka11,
      Kab10,
      Kab11,
      Kab00,
      Kab10,
      Wkb00,
      Wkb01,
      Kab01,
      Kab11,
      Wkb01,
      Wkb11,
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
  )
  if kt > 0.0 and has_ra and has_rb and r0a > 0.0 and r0b > 0.0:
    scla_d = alpa * cs_b
    sclb_d = alpb * cs_a
    qd = wp.vec4(scla_d * na1, -scla_d * na0, -sclb_d * nb1, sclb_d * nb0)
    Wd = Wd + (2.0 * kt) * wp.outer(qd, qd)

  return g, Wk, Wd


@cache_kernel
def _flex1d_centerline_phi(deterministic: bool = False):
  module_options = {"enable_backward": True}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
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
    """Residual contraction lam^T (b_h - A_h a) for non-chain 1D rods (single-hinge & pair)."""
    worldid, hingeid = wp.tid()
    mapping = flex_rodhinge_map[hingeid]
    f = mapping[0]
    adr = mapping[1]
    if flex_rigid[f] or flex_rod_is_chain[f]:
      return

    h = opt_timestep[worldid % opt_timestep.shape[0]]
    d = flex_damping[f]
    # Metric kernels clamp damping at 0 while explicit damping uses raw flex_damping[f].
    d_pos = float(0.0)
    if d >= 0.0:
      d_pos = d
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
      phi_out[worldid, hingeid] = -wp.dot(u_lam, g + (h * Wk + d * Wd) * u_vel + (h * h * Wk + h * d_pos * Wd) * u_acc)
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
    phi_out[worldid, hingeid] = -wp.dot(u_lam4, g4 + (h * Wk4 + d * Wd4) * u_vel4 + (h * h * Wk4 + h * d_pos * Wd4) * u_acc4)

  return kernel


@wp.func
def _rod_pt_diff(t_from: wp.vec3, t_to: wp.vec3, u_in: wp.vec3) -> tuple[bool, wp.vec3, wp.vec3]:
  """Differentiable support.rod_parallel_transport with branch-guarded sqrt."""
  denom = 1.0 + wp.dot(t_from, t_to)
  if denom < MJ_MINVAL:
    return False, wp.vec3(0.0), wp.vec3(0.0)
  u_raw = u_in - (wp.dot(t_to, u_in) / denom) * (t_from + t_to)
  nu2 = wp.dot(u_raw, u_raw)
  if nu2 < MJ_MINVAL * MJ_MINVAL:
    return False, wp.vec3(0.0), wp.vec3(0.0)
  u_out = _unit_vec3(u_raw)
  v_out = wp.cross(t_to, u_out)
  return True, u_out, v_out


@wp.func
def _adj_rod_pt(
  t_from: wp.vec3, t_to: wp.vec3, u_in: wp.vec3, u_val: wp.vec3, u_bar: wp.vec3
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
  """Analytic VJP of support.rod_parallel_transport(t_from, t_to, u_in) -> u_val."""
  denom = 1.0 + wp.dot(t_from, t_to)
  if denom < MJ_MINVAL:
    return wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
  alpha = wp.dot(t_to, u_in) / denom
  s = t_from + t_to
  u_raw = u_in - alpha * s
  nu2 = wp.dot(u_raw, u_raw)
  if nu2 < MJ_MINVAL * MJ_MINVAL:
    return wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0)
  nu = wp.sqrt(nu2)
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
def _rod_ktheta_diff(k1: float, dk: float, w1_s: float, w2_s: float, w1_0: float, w2_0: float, dw2: float) -> float:
  """Per-edge twist-angle bending stiffness ktheta with right-hand D_+ at dk == 0."""
  # Substituting k2 = k1 + dk into k1*(w2_s^2 - dw1*w1_s) + k2*(w1_s^2 - dw2*w2_s) cancels
  # +-k1*(w1_s^2 - w2_s^2), leaving k1*(w1_0*w1_s + w2_0*w2_s) + dk*(w1_s^2 - dw2*w2_s).
  # Factoring preserves tiny |dk| <= ulp(k1), and checking p1 == -p2 avoids CUDA FMA noise
  # when om0 . omega_s == 0 (straight hinges and orthogonal bends of curved hinges).
  p1 = w1_0 * w1_s
  p2 = w2_0 * w2_s
  s_dk = w1_s * w1_s - dw2 * w2_s
  if p1 == -p2:
    if dk == 0.0:
      if s_dk > 0.0:
        return dk * s_dk
      return 0.0
    if (dk > 0.0 and s_dk > 0.0) or (dk < 0.0 and s_dk < 0.0):
      # p1 + p2 == 0 in value, but keeps its (k1 * w1_0, k1 * w2_0) state derivatives.
      return k1 * (p1 + p2) + dk * s_dk
    return 0.0
  in_val = k1 * (p1 + p2) + dk * s_dk
  if in_val > 0.0:
    return in_val
  return 0.0


@wp.func
def _adj_orthogonals_u(a: wp.vec3, b_val: wp.vec3, b_bar: wp.vec3) -> wp.vec3:
  """Analytic VJP of math.orthogonals(a)[0] -> b_val for unit vector a."""
  ref = wp.vec3(0.0, 1.0, 0.0)
  if not (-0.5 < a[1] and a[1] < 0.5):
    ref = wp.vec3(0.0, 0.0, 1.0)
  b_raw = ref - a * wp.dot(a, ref)
  nb = wp.sqrt(wp.dot(b_raw, b_raw))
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
  hinge_dpsi_shift_out: wp.array2d[float],
):
  """Replays forward 1D DER rod director propagation and caches per-edge states and modes."""
  worldid, f = wp.tid()
  eval_chain_ok_out[worldid, f] = False
  ref_chain_ok_out[worldid, f] = False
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

  for e in range(nedge):
    eid = eadr + e
    verts_e = flex_rodedge_vert[eid]
    de = flexvert_xpos_in[worldid, va + verts_e[1]] - flexvert_xpos_in[worldid, va + verts_e[0]]
    le = wp.length(de)
    if le < MJ_MINVAL:
      return
    te = de / le

    # Edge director mode matching support.rod_chain_edge_director verbatim:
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
        ok_kb, _kb_c, _A0_c, _A1_c = _rod_hinge_diff(
          flexvert_xpos_in[worldid, gv0],
          flexvert_xpos_in[worldid, gv1],
          flexvert_xpos_in[worldid, gv2],
        )
        if not ok_kb:
          all_ok_kb = False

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


@cache_kernel
def _flex1d_chain_phi(deterministic: bool = False):
  module_options = {"enable_backward": True}
  if deterministic:
    module_options["deterministic"] = wp.DeterministicMode.RUN_TO_RUN

  @wp.kernel(module="unique", module_options=module_options)
  def kernel(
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
    lam: wp.array2d[float],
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
    # Metric kernels clamp damping at 0 while explicit damping uses raw flex_damping[f].
    d_pos = float(0.0)
    if d >= 0.0:
      d_pos = d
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
    lam0_tw = lam[worldid, dof0] if dof0 >= 0 else 0.0
    lam1_tw = lam[worldid, dof1] if dof1 >= 0 else 0.0

    k1 = flex_bending[adr + 4]
    dk = flex_bending[adr + 5]
    k2 = k1 + dk
    kt = flex_bending[adr + 8]

    phi = float(0.0)
    # Torsional coupling velocity shift & metric (derivative._eff_rod_twist_shift /
    # _eff_mul_add_rod_twist / _eff_twist_solve / solver._add_rod_twist_metric_dense) apply
    # whenever flex_rod_has_twist[f], independent of eval_chain_ok. Using kt >= 0 gives the
    # inward right-hand derivative D_+ at the admitted boundary kt == 0.
    if flex_rod_has_twist[f] and kt >= 0.0 and (dof0 >= 0 or dof1 >= 0):
      phi -= (lam1_tw - lam0_tw) * (2.0 * kt) * h * (w1_tw - w0_tw)
      scale_f = h * h + h * d_pos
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
      dpsi_raw = float(0.0)
      if _ok_pt:
        dpsi_raw = wp.atan2(wp.dot(u1, v_trans), wp.dot(u1, u_trans))

      # Forward._next_rod_twist unwrapped dpsi_h cotangent into d_out.plastic.
      padr = flex_plasticadr[f]
      if has_plastic_next_grad and ref_ok and padr >= 0:
        psi_bar = adj_plastic_next[worldid, padr + 6 * nedge + h_idx]
        if psi_bar != 0.0:
          phi += psi_bar * dpsi_raw

    if not eval_ok:
      # When eval_rod_chains skips a chain (e.g. a 180-deg fold), passive._flex_rod_bending and
      # _flex_rod_mul fall back to the single-hinge rod_stencil on the remaining valid hinges.
      ok_fb, kb_fb, A0_fb, A1_fb = _rod_hinge_diff(x0, x1, x2)
      if ok_fb:
        g_fb, Wk_fb, Wd_fb = _rod_hinge_weights_diff(kb_fb, flex_bending[adr + 4], flex_bending[adr + 6])
        u_vel_fb = A0_fb * (xv1 - xv0) + A1_fb * (xv2 - xv1)
        u_acc_fb = A0_fb * (xa1 - xa0) + A1_fb * (xa2 - xa1)
        u_lam_fb = A0_fb * (xl1 - xl0) + A1_fb * (xl2 - xl1)
        phi -= wp.dot(
          u_lam_fb,
          g_fb + (h * Wk_fb + d * Wd_fb) * u_vel_fb + (h * h * Wk_fb + h * d_pos * Wd_fb) * u_acc_fb,
        )
      phi_out[worldid, hingeid] = phi
      return

    dpsi_h = dpsi_raw + hinge_dpsi_shift[worldid, hingeid]

    _ok_kb, kb, A0, A1 = _rod_hinge_diff(x0, x1, x2)
    e0_vec = x1 - x0
    e1_vec = x2 - x1
    l0 = _norm_vec3(e0_vec)
    l1 = _norm_vec3(e1_vec)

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
    kth0_h = _rod_ktheta_diff(k1, dk, w1_s0, w2_s0, w1_0, w2_0, dw2_0)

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
    kth1_h = _rod_ktheta_diff(k1, dk, w1_s1, w2_s1, w1_0, w2_0, dw2_1)

    dtheta = theta1 - theta0 + dpsi_h
    tau_h = 2.0 * kt * dtheta
    g0_h = g0_h - tau_h
    g1_h = g1_h + tau_h

    # Bending force, Rayleigh damping, velocity shift, and metric.
    g_kb = (k1 * dw1_0) * m1_0 + (k2 * dw2_0) * m2_0 + (k1 * dw1_1) * m1_1 + (k2 * dw2_1) * m2_1
    Wk_h = k1 * (wp.outer(m1_0, m1_0) + wp.outer(m1_1, m1_1)) + k2 * (wp.outer(m2_0, m2_0) + wp.outer(m2_1, m2_1))
    k1k2 = k1 * k2
    kd1 = float(0.0)
    if k1k2 > 0.0:
      kd1 = wp.sqrt(k1k2)
    Wd_iso = kd1 * (wp.outer(m1_0, m1_0) + wp.outer(m1_1, m1_1)) + k2 * (wp.outer(m2_0, m2_0) + wp.outer(m2_1, m2_1))
    r_kb2 = wp.dot(kb, kb)
    if r_kb2 < MJ_MINVAL * MJ_MINVAL:
      Wd_h = Wd_iso
    else:
      n_kb = _unit_vec3(kb)
      Wd_h = wp.dot(n_kb, Wd_iso * n_kb) * wp.outer(n_kb, n_kb)

    u_vel = A0 * (xv1 - xv0) + A1 * (xv2 - xv1)
    u_acc = A0 * (xa1 - xa0) + A1 * (xa2 - xa1)
    u_lam = A0 * (xl1 - xl0) + A1 * (xl2 - xl1)
    phi -= wp.dot(u_lam, g_kb + (h * Wk_h + d * Wd_h) * u_vel + (h * h * Wk_h + h * d_pos * Wd_h) * u_acc)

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
    # _rod_ktheta_diff returns exact 0 (with right-hand D_+ wrt dk) when dk == 0 and om0 == 0.
    if flex_rod_has_twist[f]:
      if dof0 >= 0:
        phi -= lam0_tw * h * kth0_h * (w0_tw + h * a0_tw)
      if dof1 >= 0:
        phi -= lam1_tw * h * kth1_h * (w1_tw + h * a1_tw)

    # Frame-indifferent torsional Rayleigh damper (passive._flex_rod_bending).
    if kt >= 0.0 and (jnt0 >= 0 or jnt1 >= 0):
      gamma_dot = (w1_tw - w0_tw) + wp.dot(kb, xv1 - xv0) / (2.0 * l0) + wp.dot(kb, xv2 - xv1) / (2.0 * l1)
      gamma_lam = (lam1_tw - lam0_tw) + wp.dot(kb, xl1 - xl0) / (2.0 * l0) + wp.dot(kb, xl2 - xl1) / (2.0 * l1)
      phi -= d * (2.0 * kt) * gamma_lam * gamma_dot

    # Vertex j_psi torsional metric term (passive._flex_rod_mul / derivative._eff_flex_rod_stiff).
    if kt >= 0.0 and (h * h + h * d_pos) > 0.0:
      wt_jpsi = (h * h + h * d_pos) * (2.0 * kt)
      jpsi_acc = wp.dot(kb, xa1 - xa0) / (2.0 * l0) + wp.dot(kb, xa2 - xa1) / (2.0 * l1)
      jpsi_lam = wp.dot(kb, xl1 - xl0) / (2.0 * l0) + wp.dot(kb, xl2 - xl1) / (2.0 * l1)
      phi -= wt_jpsi * jpsi_lam * jpsi_acc

    phi_out[worldid, hingeid] = phi

  return kernel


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
  """Reverse sweep over 1D DER chain edges: maps director & plastic' cotangents to xpos/plastic."""
  worldid, f = wp.tid()
  if flex_rigid[f] or not flex_rod_is_chain[f]:
    return
  eadr = flex_rod_edgeadr[f]
  nedge = flex_rod_edgenum[f]
  nhinge = nedge - 1
  if eadr < 0 or nhinge <= 0:
    return
  padr = flex_plasticadr[f]
  ref_ok = ref_chain_ok[worldid, f]
  eval_ok = eval_chain_ok[worldid, f]

  # When forward._next_rod_twist exited early, d_out.plastic == d.plastic unchanged.
  # Still run the reverse director sweep when eval_ok is True (e.g. plastic-less anisotropic chain).
  if not ref_ok:
    if padr >= 0 and adj_plastic_next and adj_plastic_out:
      size_f = 6 * nedge + nhinge
      for k in range(size_f):
        adj_plastic_out[worldid, padr + k] += adj_plastic_next[worldid, padr + k]
    if not eval_ok:
      return
  elif padr >= 0 and adj_plastic_next:
    for e in range(nedge):
      eid = eadr + e
      base = padr + 6 * e
      adj_edge_t_out[worldid, eid] += wp.vec3(
        adj_plastic_next[worldid, base + 0],
        adj_plastic_next[worldid, base + 1],
        adj_plastic_next[worldid, base + 2],
      )
      adj_edge_u_out[worldid, eid] += wp.vec3(
        adj_plastic_next[worldid, base + 3],
        adj_plastic_next[worldid, base + 4],
        adj_plastic_next[worldid, base + 5],
      )

  if not eval_ok and not (ref_ok and padr >= 0 and adj_plastic_next):
    return

  va = flex_vertadr[f]
  for rev in range(nedge):
    e = nedge - 1 - rev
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
def check_plastic_finite(
  # Data in:
  plastic_in: wp.array2d[float],
  # In:
  adj_plastic_next: wp.array2d[float],
  # Out:
  nonfinite_out: wp.array[int],
):
  """Flags worlds with non-finite input plastic state or output plastic cotangents."""
  worldid, pid = wp.tid()
  bad = not wp.isfinite(plastic_in[worldid, pid])
  if adj_plastic_next and not wp.isfinite(adj_plastic_next[worldid, pid]):
    bad = True
  if bad:
    # Order-independent monotonic flag (0 -> 1).
    wp.atomic_max(nonfinite_out, worldid, 1)  # kernel_analyzer: ignore[atomic]


@wp.kernel(enable_backward=False)
def sanitize_plastic(
  # Data in:
  plastic_in: wp.array2d[float],
  # In:
  nonfinite: wp.array[int],
  # Data out:
  plastic_out: wp.array2d[float],
):
  """Zeroes replay plastic state on worlds flagged non-finite."""
  worldid, pid = wp.tid()
  if nonfinite[worldid] != 0:
    plastic_out[worldid, pid] = 0.0
  else:
    plastic_out[worldid, pid] = plastic_in[worldid, pid]


@wp.func
def _csr_has_col(rowadr: int, rownnz: int, target: int, colind: wp.array[int]) -> bool:
  for k in range(rownnz):
    if colind[rowadr + k] == target:
      return True
  return False


@wp.kernel(module="unique", enable_backward=False)
def _rod_bending_survey(
  # Model:
  body_weldid: wp.array[int],
  body_dofnum: wp.array[int],
  body_dofadr: wp.array[int],
  flex_vertadr: wp.array[int],
  flex_vertnum: wp.array[int],
  flex_bendingadr: wp.array[int],
  flex_vertbodyid: wp.array[int],
  flex_bending: wp.array[float],
  flex_rigid: wp.array[bool],
  nefmK: int,
  efm_K_rownnz: wp.array[int],
  efm_K_rowadr: wp.array[int],
  efm_K_colind: wp.array[int],
  nflexrodhinge: int,
  flex_rodhinge_map: wp.array[wp.vec2i],
  flex_rod_is_chain: wp.array[bool],
  flex_rod_is_box: wp.array[bool],
  flex_rod_box_size: wp.array[wp.vec2],
  flex_rod_hingeadr: wp.array[int],
  flex_rod_edgeadr: wp.array[int],
  flex_rod_edgenum: wp.array[int],
  flex_rodedge_vert: wp.array[wp.vec2i],
  flex_rodedge_jnt: wp.array[int],
  # Out:
  survey_out: wp.array2d[int],
):
  """Per-hinge consistency and domain survey for 1D rod flex_bending."""
  hingeid = wp.tid()
  mapping = flex_rodhinge_map[hingeid]
  f = mapping[0]
  adr = mapping[1]
  if flex_rigid[f]:
    return
  badr = flex_bendingadr[f]
  hadr = flex_rod_hingeadr[f]
  h_idx = hingeid - hadr

  n_bend = flex_bending.shape[0]
  if badr < 0 or badr >= n_bend or adr < 0 or adr + wp.static(ROD_HINGE_SIZE) > n_bend:
    # Order-independent monotonic flag (0 -> 1).
    wp.atomic_max(survey_out, 1, f, 1)  # kernel_analyzer: ignore[atomic]
    return

  nonfinite = not wp.isfinite(flex_bending[badr])
  for s in range(wp.static(ROD_HINGE_SIZE)):
    if not wp.isfinite(flex_bending[adr + s]):
      nonfinite = True
  if nonfinite:
    # Order-independent monotonic flag (0 -> 1).
    wp.atomic_max(survey_out, 0, f, 1)  # kernel_analyzer: ignore[atomic]
    return

  is_last = hingeid + 1 == nflexrodhinge
  if not is_last:
    is_last = flex_rodhinge_map[hingeid + 1][0] != f
  bad_struct = bool(False)
  if is_last:
    if flex_bending[badr] != float(h_idx + 1):
      bad_struct = True

  vnum_f = float(flex_vertnum[f])
  v0_f = flex_bending[adr + 0]
  v1_f = flex_bending[adr + 1]
  v2_f = flex_bending[adr + 2]
  v3_f = flex_bending[adr + 3]
  if (
    v0_f != wp.floor(v0_f)
    or v1_f != wp.floor(v1_f)
    or v2_f != wp.floor(v2_f)
    or v0_f < 0.0
    or v1_f < 0.0
    or v2_f < 0.0
    or v0_f >= vnum_f
    or v1_f >= vnum_f
    or v2_f >= vnum_f
  ):
    bad_struct = True

  if flex_rod_is_chain[f]:
    eadr = flex_rod_edgeadr[f]
    if v3_f != -1.0:
      bad_struct = True
    if not bad_struct:
      ev0 = flex_rodedge_vert[eadr + h_idx]
      ev1 = flex_rodedge_vert[eadr + h_idx + 1]
      if int(v0_f) != ev0[0] or int(v1_f) != ev0[1] or int(v1_f) != ev1[0] or int(v2_f) != ev1[1]:
        bad_struct = True
    if bad_struct:
      # Order-independent monotonic flag (0 -> 1).
      wp.atomic_max(survey_out, 1, f, 1)  # kernel_analyzer: ignore[atomic]

    jnt_exp = flex_rodedge_jnt[eadr + h_idx + 1]
    slot7 = flex_bending[adr + 7]
    bad_meta = (jnt_exp >= 0 and slot7 != float(jnt_exp)) or (jnt_exp < 0 and slot7 != -1.0)
    slot9 = flex_bending[adr + 9]
    if flex_rod_is_box[f]:
      if h_idx == 0:
        b_half = flex_rod_box_size[f][1]
        if slot9 == 0.0 or wp.abs(wp.abs(slot9) - b_half) > 1.0e-5 * wp.max(1.0, b_half):
          bad_meta = True
    elif slot9 != 0.0:
      bad_meta = True
    if bad_meta:
      # Order-independent monotonic flag (0 -> 1).
      wp.atomic_max(survey_out, 2, f, 1)  # kernel_analyzer: ignore[atomic]

    k1 = flex_bending[adr + 4]
    k2 = k1 + flex_bending[adr + 5]
    kt = flex_bending[adr + 8]
    if k1 <= 0.0 or k2 <= 0.0:
      # Order-independent monotonic flag (0 -> 1).
      wp.atomic_max(survey_out, 3, f, 1)  # kernel_analyzer: ignore[atomic]
    if kt < 0.0:
      # Order-independent monotonic flag (0 -> 1).
      wp.atomic_max(survey_out, 4, f, 1)  # kernel_analyzer: ignore[atomic]
    if flex_bending[adr + 6] < 0.0:
      # Order-independent monotonic flag (0 -> 1).
      wp.atomic_max(survey_out, 5, f, 1)  # kernel_analyzer: ignore[atomic]
  else:
    if v3_f != -1.0 and (v3_f != wp.floor(v3_f) or v3_f < 0.0 or v3_f >= vnum_f):
      bad_struct = True
    if not bad_struct and nefmK > 0:
      va = flex_vertadr[f]
      nvert = 3 if v3_f == -1.0 else 4
      v3_g = -1 if v3_f == -1.0 else va + int(v3_f)
      verts = wp.vec4i(va + int(v0_f), va + int(v1_f), va + int(v2_f), v3_g)
      for i in range(nvert):
        bi = body_weldid[flex_vertbodyid[verts[i]]]
        if body_dofnum[bi] != 3:
          continue
        dof_i = body_dofadr[bi]
        radr = efm_K_rowadr[dof_i]
        rnnz = efm_K_rownnz[dof_i]
        for j in range(nvert):
          bj = body_weldid[flex_vertbodyid[verts[j]]]
          if body_dofnum[bj] != 3:
            continue
          if not _csr_has_col(radr, rnnz, body_dofadr[bj], efm_K_colind):
            bad_struct = True
    if bad_struct:
      # Order-independent monotonic flag (0 -> 1).
      wp.atomic_max(survey_out, 1, f, 1)  # kernel_analyzer: ignore[atomic]

    if v3_f == -1.0:
      if flex_rod_edgenum[f] > 0 and (
        flex_bending[adr + 5] != 0.0 or flex_bending[adr + 7] != -1.0 or flex_bending[adr + 9] != 0.0
      ):
        # Order-independent monotonic flag (0 -> 1).
        wp.atomic_max(survey_out, 2, f, 1)  # kernel_analyzer: ignore[atomic]
      if flex_bending[adr + 4] < 0.0 or flex_bending[adr + 6] < 0.0:
        # Order-independent monotonic flag (0 -> 1).
        wp.atomic_max(survey_out, 5, f, 1)  # kernel_analyzer: ignore[atomic]
    elif v3_f >= 0.0:
      if (
        flex_bending[adr + 4] < 0.0 or flex_bending[adr + 5] < 0.0 or flex_bending[adr + 6] < 0.0 or flex_bending[adr + 7] < 0.0
      ):
        # Order-independent monotonic flag (0 -> 1).
        wp.atomic_max(survey_out, 5, f, 1)  # kernel_analyzer: ignore[atomic]


def bending_reasons(m: Model) -> list[str]:
  """Checks 1D rod flex_bending structural consistency, finiteness, and stiffness domains.

  Re-runs on every eager recorded step while flex_bending requires a gradient, reading back six
  ints per flex. Otherwise runs once per array identity; during CUDA graph capture returns the
  cached verdict. (flex_damping is validated across all flexes by flex._damping_reasons.)
  """
  if m.nflex == 0 or m.nflexrodhinge == 0:
    return []
  if m.flex_bending.ndim != 1 or m.flex_bending.shape[0] < m.nflexbending or m.flex_bending.shape[0] == 0:
    return [f"invalid flex_bending shape ({m.flex_bending.shape}); expected 1D of length >= {max(1, m.nflexbending)}"]
  if m.flex_rodhinge_map.ndim != 1 or m.flex_rodhinge_map.shape[0] < m.nflexrodhinge:
    return [f"invalid flex_rodhinge_map shape ({m.flex_rodhinge_map.shape}); expected 1D of length >= {m.nflexrodhinge}"]
  key = flex.cache_key(m, _BENDING_SURVEY_SCALARS, _BENDING_SURVEY_ARRAYS)
  cached = _BENDING_CACHE.get(key)
  if cached is not None and flex.refs_match(m, _BENDING_SURVEY_ARRAYS, cached[0]):
    cached_reasons = cached[1]
    if m.flex_bending.device.is_capturing:
      return list(cached_reasons)
    if not cached_reasons and not m.flex_bending.requires_grad:
      return []
  device = m.flex_bending.device
  if device.is_capturing:
    raise NotImplementedError("record a supported step before CUDA graph capture")
  survey = wp.zeros((6, m.nflex), dtype=int, device=device)
  wp.launch(
    _rod_bending_survey,
    dim=m.nflexrodhinge,
    inputs=[
      m.body_weldid,
      m.body_dofnum,
      m.body_dofadr,
      m.flex_vertadr,
      m.flex_vertnum,
      m.flex_bendingadr,
      m.flex_vertbodyid,
      m.flex_bending,
      m.flex_rigid,
      m.nefmK,
      m.efm_K_rownnz,
      m.efm_K_rowadr,
      m.efm_K_colind,
      m.nflexrodhinge,
      m.flex_rodhinge_map,
      m.flex_rod_is_chain,
      m.flex_rod_is_box,
      m.flex_rod_box_size,
      m.flex_rod_hingeadr,
      m.flex_rod_edgeadr,
      m.flex_rod_edgenum,
      m.flex_rodedge_vert,
      m.flex_rodedge_jnt,
    ],
    outputs=[survey],
    device=device,
    record_tape=False,
  )
  out = survey.numpy()
  reasons: list[str] = []
  if np.any(out[0] != 0):
    reasons.append("1D rods with non-finite flex_bending")
  if np.any(out[1] != 0):
    reasons.append("1D rods with inconsistent flex_bending hinge header, vertex indices, or mode tags")
  if np.any(out[2] != 0):
    reasons.append("1D rods with inconsistent flex_bending twist-joint or box-section metadata")
  if np.any(out[3] != 0):
    reasons.append("1D DER chains with non-positive bending stiffness (k1 <= 0 or k1 + dk <= 0)")
  if np.any(out[4] != 0):
    reasons.append("1D DER chains with negative torsional stiffness (kt < 0)")
  if np.any(out[5] != 0):
    reasons.append("1D rods with negative bending stiffness or rest curvature")
  refs = flex.cache_refs(m, _BENDING_SURVEY_ARRAYS, _BENDING_CACHE, key)
  _BENDING_CACHE[key] = (refs, tuple(reasons))
  return reasons


def rod_model_reasons(m: Model, h: flex.HostArrays) -> tuple[list[str], set[int], int, bool, bool]:
  """Validates 1D rod topology, clamped ends, twist joints, and `d.plastic` layout.

  Returns `(reasons, twist_jnts, expected_plastic, has_centerline_rod, has_chain_rod)`.
  """
  reasons: list[str] = []
  twist_jnts: set[int] = set()
  expected_plastic = 0

  flex_dim = h["flex_dim"]
  flex_rigid = h["flex_rigid"]
  is_chain = h["flex_rod_is_chain"]
  if np.any((flex_dim == 1) & (h["flex_stiffnessadr"] >= 0)):
    reasons.append("1D flexes with stretch stiffness")
  if np.any(h["flex_plasticmode"] != 0):
    reasons.append("flex plasticity")
  plastic_adr = h["flex_plasticadr"]
  if np.any((~is_chain) & (plastic_adr >= 0)):
    reasons.append("plasticity on non-chain flexes")
  if np.any((~flex_rigid) & h["flex_rod_has_twist"] & (~is_chain)):
    reasons.append("unsupported 1D rod twist configuration")

  body_weldid = h["body_weldid"]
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
  return reasons, twist_jnts, expected_plastic, has_centerline_rod, has_chain_rod


@event_scope
def accumulate_rod_vjp(
  m: Model,
  d: Data,
  d_out: Data,
  d_bwd: Data,
  lam: wp.array,
  xvel: wp.array,
  xlam: wp.array,
  xacc: wp.array,
  has_centerline_rod: bool,
  has_chain_rod: bool,
  adj_xpos: wp.array,
  adj_xvel: wp.array,
  res_qpos: wp.array,
  res_qvel: wp.array,
):
  """Accumulates 1D rod bending/twist/director VJPs into state, plastic, and parameter grads."""
  nworld = d_bwd.nworld
  det_atomics = bool(m.opt.deterministic & DeterminismType.ATOMICS)
  xpos = d_bwd.flexvert_xpos
  damping_grad = m.flex_damping.grad if m.flex_damping.requires_grad else None
  bending_grad = m.flex_bending.grad if m.flex_bending.requires_grad else None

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
    diff.launch_vjp(_flex1d_centerline_phi(det_atomics), (nworld, m.nflexrodhinge), cl_pairs, [phi_cl], [phi_cl.grad])

  if has_chain_rod:
    edge_t = wp.zeros((nworld, m.nflexrodedge), dtype=wp.vec3)
    edge_u = wp.zeros((nworld, m.nflexrodedge), dtype=wp.vec3)
    edge_tp = wp.zeros((nworld, m.nflexrodedge), dtype=wp.vec3)
    edge_l = wp.zeros((nworld, m.nflexrodedge), dtype=float)
    edge_mode = wp.zeros((nworld, m.nflexrodedge), dtype=int)
    edge_anchored = wp.zeros((nworld, m.nflexrodedge), dtype=bool)
    eval_chain_ok = wp.zeros((nworld, m.nflex), dtype=bool)
    ref_chain_ok = wp.zeros((nworld, m.nflex), dtype=bool)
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
      (hinge_dpsi_shift, None),
      (has_plastic_out_grad, None),
      (adj_plastic_out_arg, None),
    ]
    diff.launch_vjp(_flex1d_chain_phi(det_atomics), (nworld, m.nflexrodhinge), chain_pairs, [phi_chain], [phi_chain.grad])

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
