# 1D rod backward: text for the pull request

**Status (2026-12-04 19:10 UTC): NOT FINAL.** The branch `flex-adjoint-1d` is at `1286020c`. A fix for the two open items below is in progress; when it is pushed, this file is updated and this line will say FINAL.

- **Open the PR from:** https://github.com/google-deepmind/mujoco_warp/compare/main...kelthuzadyl:mujoco_warp:flex-adjoint-1d?expand=1 (choose "Create draft pull request")
- **Title:** `Analytic backward for the discrete step on stock 1D rod flexes`
- **Description:** everything below the line. Use the "Copy raw file" button on GitHub to get the markdown.

---

## Summary

Extends the analytic backward of the discrete step from #2033 (3D flexes) to stock 1D rod flexes.

**Stacked on #2033.** Until that merges, this PR also shows its commits. The only new code here is one commit, `22bcafcf`; the two merge commits around it (`d3543ee3`, `1286020c`) bring in `main` and #2033's current head (`d578c7b0`, `main` at `6b1cfe16`).

- **`22bcafcf`, rods:**
   - `mujoco_warp/_src/diff/flex_rod.py` (new, 1,651 lines): rod hinge and hinge-pair math, reverse kernels for centerline rods and open DER chains, the `flex_bending` consistency survey. Imported lazily, so untaped runs and taped models without rods or plastic state never load it.
   - `mujoco_warp/_src/diff/flex.py` (+334/−99 against #2033): gate, `d.plastic` state and cotangent flow, twist-hinge kinematics and `xfrc_applied` torque VJPs.
   - `mujoco_warp/_src/diff/flex_rod_test.py` (new, 1,359 lines).
   - `mujoco_warp/_src/diff/flex_test.py` (+2/−3): the rod case moves out of the unsupported list; two messages now say "1D and 3D".
   - No change outside `mujoco_warp/_src/diff/`, and none to `diff/__init__.py`.

## Open items (draft)

- **Wrong gradient for `flex_bending` slot 5 (`dk`) at `dk == 0`.** On circular DER chains whose adjacent edges are twisted relative to each other, this one gradient can fall outside both one-sided derivatives of MuJoCo C (wrong sign on some hinges). State gradients and all other parameter gradients are unaffected. Fix in progress: return the right-hand derivative, as at `flex_damping == 0` and `kt == 0`.
- **One untested helper.** The Mode-4 director VJP (`_adj_orthogonals_u`) is not exercised by any test yet; a direct finite-difference check of it agrees to 9e-4.

## What is supported

Under `IntegratorType.DISCRETE`, `SolverType.CG` and `SolverType.NEWTON`, alone or together with the 3D flexes of #2033:

- **Open DER chains:** circular and box sections, straight and curved rest shapes, free or statically clamped ends, twist hinge bodies, the director state in `d.plastic` (including the first, unanchored step), and the folded-hinge fallback.
- **Centerline rods:** single-hinge and hinge-pair records; straight, curved, branched and closed.
- **Edge equalities:** `EqType.FLEX` on rods, including the sparse Cholesky tier.
- **Differentiated inputs, outputs and parameters:** `qpos`, `qvel`, `qacc`, `plastic`, `qfrc_applied`, `xfrc_applied` (force and twist torque), `xpos` / `xquat` / `site_xpos`, and `flex_bending`, `flex_damping`, `flexedge_length0`, `eq_solref`, `eq_solimp`. The docstring of `diff/flex.py` lists which `flex_bending` slots are differentiated in each rod mode; index and switch slots have zero gradient.
- **CUDA graph capture** (warm and cold) and **`DeterminismType.ATOMICS`**.

## What is rejected

`step_supported` rejects, with a reason: `EnableBit.IPC`, sleep, contacts, 2D shells, interpolated flexes, rods with stretch stiffness, clamped ends on moving bodies, elastoplastic flexes and joints, twist hinges that are offset, duplicated or have welded children, negative or non-finite `flex_damping` (all flexes), negative or non-finite `opt.timestep`, and inconsistent `flex_bending` (changed header or vertex indices, changed twist-joint or box slots, non-positive DER `k1` or `k1 + dk`, negative `kt`, negative stiffness or rest curvature). The parameter checks re-run on every eager recorded step while the array requires a gradient.

## Known limits

- **One-sided derivatives.** At `flex_damping == 0` and DER `kt == 0` the result is the right-hand derivative. Other clamps (curved-rod PSD clamp, DER `ktheta` `max(0, ·)`, twist unwrap) return the derivative of the branch the forward took.
- **Straight rod at exact rest with `flex_damping > 0`.** The forward is discontinuous at that single point (the damping weight switches from isotropic to rank one), so finite differences in `qpos` are not defined there; the backward differentiates the isotropic branch. An exactly folded hinge is singular in `qpos`.
- **Cached gate.** In-place edits of `flex_bending` or `flex_damping` after the first recorded step are re-checked only while the array requires a gradient (same contract as `flex_stiffness` in #2033). In-place edits of `opt.timestep` are never re-checked; replace the array instead.
- **Graph capture.** `diff` skips `step_supported` while capturing, as in #2033.
- **`eq_solref` with mixed signs or a zero entry.** mujoco_warp applies each sign rule independently while MuJoCo C substitutes the default. The backward follows mujoco_warp's forward, so it differs from C finite differences at exactly those values.
- **Forward convergence.** As in #2033, gradients are accurate once the forward solve has converged.

## How it was tested

On `1286020c` (current head; `main` at `6b1cfe16`):

- **CPU with the locked versions** (Python 3.11.17, `warp-lang` 1.19.0, `mujoco-core` 4.0.2.dev1032532110): full suite `pytest --cpu -n 8`: 4674 passed, 80 skipped (`main` alone: 4538 passed, 74 skipped).
- **GPU (A100, `warp-lang` 1.17.0):** `diff/flex_rod_test.py` + `diff/flex_test.py` + `diff_test.py` + `forward_test.py`: 1281 passed, 8 skipped.
- **Against central finite differences of float64 MuJoCo C** (GPU), separate from the unit tests: 16 rod models (DER chains, centerline single-hinge and hinge-pair, `EqType.FLEX`, a 30-vertex rod on sparse Cholesky, mixed 1D + 3D), CG and Newton, `nworld` 1 and 2, 1 and 5 steps, at compiled and at per-hinge perturbed parameters: 236 of 236 admitted runs pass. Worst relative error 9.7e-4 on 15 models and 1.9e-3 on the stiff chain with edge equalities (`young=1e7`); on that model one near-zero `eq_solimp` direction is 2.6e-2 relative and passes on the absolute tolerance (1e-5).
- **Untaped `step(m, d)`:** bitwise identical to `main` on rod, 3D, humanoid and sleep scenes (CPU).
- `ruff` (0.14.14) and the kernel analyzer with `--check_atomic=True` (including `_src/diff/*.py`) are clean.

On `22bcafcf` (before merging #2033's current head; `main` at `a0c76597`), not repeated on the current head:

- **3D unchanged:** 26 of 26 3D finite-difference cases pass (worst 2.2e-4); 3D gradients are bitwise identical with and without the rods commit.
- **Tests bite:** each test in `flex_rod_test.py` fails when the code it covers is reverted (except for the untested helper listed above).
- `pre-commit run -a`: 5/5 hooks pass.

## Not tested

- GPU on `warp-lang` 1.19.0 or newer (needs a newer CUDA driver than these GPUs have); Python 3.14.
- Rod backward above 50 vertices (`nv` 196).
- Per-world batched `eq_solref` / `eq_solimp` on rods, and per-world mixed `eq_active` on rods.
- A DER chain that carries director state in `d.plastic` but has no twist joints.
- CI has not run on this branch.
