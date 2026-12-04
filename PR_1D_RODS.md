# 1D rod backward: text for the pull request

**Status (2026-12-04 22:50 UTC): NOT FINAL, second checkpoint.** The branch `flex-adjoint-1d` is at `396a18a4`. Everything found in four rounds of independent review that affects stock models is fixed and verified; the last review round found no blocking issue. A final check of a few extreme-value cases and of this text is still running; this line will say FINAL when it is done. The text below is accurate for `396a18a4` and can be used as it is.

- **Open the PR from:** https://github.com/google-deepmind/mujoco_warp/compare/main...kelthuzadyl:mujoco_warp:flex-adjoint-1d?expand=1 (choose "Create draft pull request")
- **Title:** `Analytic backward for the discrete step on stock 1D rod flexes`
- **Description:** everything below the line. Use the "Copy raw file" button on GitHub to get the markdown.

---

## Summary

Extends the analytic backward of the discrete step from #2033 (3D flexes) to stock 1D rod flexes.

**Stacked on #2033.** Until that merges, this PR also shows its commits. New here are three commits, `22bcafcf` (rods) and `7dadde47`, `396a18a4` (fixes from review), plus two merge commits that bring in `main` and #2033's current head (`d578c7b0`, `main` at `6b1cfe16`). Against #2033:

- `mujoco_warp/_src/diff/flex_rod.py` (new, 1,758 lines): rod hinge and hinge-pair math, reverse kernels for centerline rods and open DER chains, the `flex_bending` consistency survey. Imported lazily, so untaped runs and taped models without rods or plastic state never load it.
- `mujoco_warp/_src/diff/flex.py` (+355/−99): gate, `d.plastic` state and cotangent flow, twist-hinge kinematics and `xfrc_applied` torque VJPs, array-size checks before the parameter surveys.
- `mujoco_warp/_src/diff/flex_rod_test.py` (new, 2,999 lines): end-to-end tests against finite differences of MuJoCo C, and direct tests of each differentiated rod helper.
- `mujoco_warp/_src/diff/flex_test.py` (+35/−3): the rod case moves out of the unsupported list; malformed-array rejections.
- No change outside `mujoco_warp/_src/diff/`, and none to `diff/__init__.py`.

## What is supported

Under `IntegratorType.DISCRETE`, `SolverType.CG` and `SolverType.NEWTON`, alone or together with the 3D flexes of #2033:

- **Open DER chains:** circular and box sections, straight and curved rest shapes, free or statically clamped ends, twist hinge bodies, the director state in `d.plastic` (including the first, unanchored step), and the folded-hinge fallback.
- **Centerline rods:** single-hinge and hinge-pair records; straight, curved, branched and closed.
- **Edge equalities:** `EqType.FLEX` on rods, including the sparse Cholesky tier.
- **Differentiated inputs, outputs and parameters:** `qpos`, `qvel`, `qacc`, `plastic`, `qfrc_applied`, `xfrc_applied` (force and twist torque), `xpos` / `xquat` / `site_xpos`, and `flex_bending`, `flex_damping`, `flexedge_length0`, `eq_solref`, `eq_solimp`. The docstring of `diff/flex.py` lists which `flex_bending` slots are differentiated in each rod mode; index and switch slots have zero gradient.
- **CUDA graph capture** (warm and cold) and **`DeterminismType.ATOMICS`**.

## What is rejected

`step_supported` rejects, with a reason: `EnableBit.IPC`, sleep, contacts, 2D shells, interpolated flexes, rods with stretch stiffness, clamped ends on moving bodies, elastoplastic flexes and joints, twist hinges that are offset, duplicated, have welded children or are not direct children of the world, negative or non-finite `flex_damping` (all flexes), negative or non-finite `opt.timestep`, and inconsistent `flex_bending` (changed header or vertex indices, changed twist-joint or box slots, non-positive DER `k1` or `k1 + dk`, negative `kt`, negative stiffness or rest curvature, non-integer or out-of-range index slots), and empty or truncated parameter arrays. The parameter checks re-run on every eager recorded step while the array requires a gradient.

## Known limits

- **One-sided derivatives.** At `flex_damping == 0`, DER `kt == 0`, and DER `dk == 0` where the rest and current curvature are orthogonal (which includes every straight hinge of a circular rod), the result is the right-hand derivative. A centerline hinge pair with `(tc, ts) == (0, 0)` returns the midpoint of the two one-sided derivatives. Other clamps (curved-rod PSD clamp, DER `ktheta` `max(0, ·)`, twist unwrap) return the derivative of the branch the forward took.
- **Straight rod at exact rest with `flex_damping > 0`.** The forward is discontinuous at that single point (the damping weight switches from isotropic to rank one), so finite differences in `qpos` are not defined there; the backward differentiates the isotropic branch. An exactly folded hinge is singular in `qpos`.
- **Cached gate.** In-place edits of `flex_bending` or `flex_damping` after the first recorded step are re-checked only while the array requires a gradient (same contract as `flex_stiffness` in #2033). In-place edits of `opt.timestep` are never re-checked; replace the array instead.
- **Graph capture.** `diff` skips `step_supported` while capturing, as in #2033.
- **`eq_solref` with mixed signs or a zero entry.** mujoco_warp applies each sign rule independently while MuJoCo C substitutes the default. The backward follows mujoco_warp's forward, so it differs from C finite differences at exactly those values.
- **Forward convergence.** As in #2033, gradients are accurate once the forward solve has converged.
- **Extreme stiffness.** Where the forward itself is ill-conditioned in float32 (stiffness-to-mass ratio beyond about 1e7 per step), the Newton backward can return NaN; hinge-pair stiffnesses above about 1.8e19 overflow in the forward. Non-zero centerline rest curvatures below about 1e-16 are outside the supported range: the forward overflows below 1e-19, and gradients can be wrong or NaN there. A rest curvature of exactly 0 is fine.
- **Valid models only.** The gate checks parameter values and the sizes of `flex_bending`, `flex_damping`, `flex_stiffness` and `flexedge_length0`. Other structurally invalid arrays in a hand-built `Model` (wrong dtype, empty topology arrays) are not validated.

## How it was tested

On `396a18a4` (`main` at `6b1cfe16`):

- **CPU with the locked versions** (`warp-lang` 1.19.0, `mujoco-core` 4.0.2.dev1032532110): full suite `pytest --cpu -n 8`: 4700 passed, 80 skipped (`main` alone: 4538 passed, 74 skipped).
- **GPU (A100, `warp-lang` 1.17.0):** `diff/flex_rod_test.py` + `diff/flex_test.py` + `diff_test.py`: 1002 passed, 1 skipped. `forward_test.py`: 305 passed, 7 skipped.
- **Against finite differences of float64 MuJoCo C**, separate from the unit tests:
  - 16 rod models (DER chains, centerline single-hinge and hinge-pair, `EqType.FLEX`, a 30-vertex rod on sparse Cholesky, mixed 1D + 3D), CG and Newton, `nworld` 1 and 2, 1 and 5 steps, at compiled and at per-hinge perturbed parameters (GPU): 236 of 236 admitted runs pass. Worst relative error below 1e-3 on 15 models and 1.2e-3 on the stiff chain with edge equalities (`young=1e7`); a few near-zero directions pass on the absolute tolerance (1e-5).
  - The `dk` gradient: 104 cases over box and circular sections, `dk` positive, negative, zero and within 1e-10 of zero, orthogonal and generic bends, CG and Newton, 1 and 5 steps: all within 1.1e-3 on CPU and GPU; CPU and GPU gradients agree to 4.8e-6.
  - Rest curvature of centerline rods: 96 points from 0 and 1e-21 to 1 on single-hinge, hinge-pair, ring and star models: all finite on CPU and GPU, and within 8.8e-5 for rest curvature of 1e-18 and above on models with non-zero stiffness.
- **3D unchanged:** taped 3D gradients are bitwise identical to #2033 (48 arrays); 26 of 26 3D finite-difference cases pass (worst 2.2e-4).
- **Untaped `step(m, d)`:** bitwise identical to `main` on rod, 3D, humanoid and sleep scenes (CPU, 55 arrays).
- **Gate:** 362 invalid values in `flex_bending` index and switch slots (non-finite, fractional, negative, out of range, 1e20, 1e38) across the five rod modes, and 184 empty, truncated or mis-shaped parameter arrays, are all rejected without a crash on CPU and GPU; in-place updates of the continuous slots stay admitted.
- **Determinism and capture:** bitwise-repeatable gradients with `DeterminismType.ATOMICS` (5 repeats, 3 rod models); warm and cold CUDA graph capture replay equal to eager.
- **Tests bite:** 69 mutations and reverts, covering every test added in the two fix commits, each differentiated helper branch, and a sample of the earlier tests, each make a test fail on GPU.
- **Backward time** on rod models is unchanged by the fix commits (0.96–1.00× on an A100).
- `ruff` (0.14.1, 0.14.14, 0.17.6), `pre-commit run -a` and the kernel analyzer with `--check_atomic=True` (including `_src/diff/*.py`) are clean.

## Not tested

- GPU on `warp-lang` 1.19.0 or newer (needs a newer CUDA driver than these GPUs have); Python 3.14.
- Rod backward above 50 vertices (`nv` 196).
- Per-world batched `eq_solref` / `eq_solimp` on rods, and per-world mixed `eq_active` on rods.
- A DER chain that carries director state in `d.plastic` but has no twist joints.
- CI has not run on this branch.
