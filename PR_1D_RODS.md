# 1D rod backward: text for the pull request

**Status (2026-12-04 23:55 UTC): FINAL.** The branch `flex-adjoint-1d` is at `110d6342`. Every blocking finding from five rounds of independent review is fixed and re-verified, and the last two rounds found nothing blocking; what remains is stated in the description as limits. Use the title and description below.

- **Open the PR from:** https://github.com/google-deepmind/mujoco_warp/compare/main...kelthuzadyl:mujoco_warp:flex-adjoint-1d?expand=1 (choose "Create draft pull request" while #2033 is still open; it can be marked ready once #2033 has merged)
- **Title:** `Analytic backward for the discrete step on stock 1D rod flexes`
- **Description:** the text between the two lines below. Use the "Copy raw file" button on GitHub to get the markdown. It has no section headers on purpose: the repository's `AGENTS.md` asks for plain prose in PR descriptions.

After #2033 is merged (the repository squash-merges), the rod work moves onto `main` with `git cherry-pick 22bcafcf 7dadde47 396a18a4 110d6342` on a branch from the new `main`. The first three were tested to apply cleanly on a simulated squash of #2033 with an identical tree; the fourth is a small follow-up to the same files.

---

Extends the analytic backward of the discrete step from #2033 (3D flexes) to stock 1D rod flexes: open DER chains (circular and box sections, twist joints, the director state in `d.plastic`) and centerline rods (single-hinge and hinge-pair; straight, curved, branched, closed), under CG and Newton, with optional `EqType.FLEX` edge equalities, alone or mixed with 3D flexes.

This is stacked on #2033 and shows its commits until that merges. New here are `22bcafcf` (rods) and three review-fix commits after it (`7dadde47`, `396a18a4`, `110d6342`), plus two merges that bring in `main` and #2033's head. Against #2033 the change is confined to `mujoco_warp/_src/diff/`:

- `flex_rod.py` (new, 1,805 lines): the differentiated rod hinge and hinge-pair math, the reverse kernels, and a consistency survey of `flex_bending`. It is imported lazily, so untaped runs and taped models without rods or plastic state never load it.
- `flex.py` (+355/−99): the gate, `d.plastic` state and cotangent flow, twist-hinge kinematics and `xfrc_applied` torque VJPs, and shape checks on the surveyed parameter arrays.
- `flex_rod_test.py` (new, 3,037 lines) and `flex_test.py` (+35/−3): end-to-end tests against finite differences of float64 MuJoCo C, and direct tests of each differentiated helper.

Differentiated quantities are `qpos`, `qvel`, `qacc`, `plastic`, `qfrc_applied`, `xfrc_applied`, `xpos` / `xquat` / `site_xpos`, and the parameters `flex_bending`, `flex_damping`, `flexedge_length0`, `eq_solref`, `eq_solimp`. Index and switch slots of `flex_bending` have zero gradient; the docstring of `diff/flex.py` lists the differentiated slots per rod mode. CUDA graph capture and `DeterminismType.ATOMICS` work as in #2033.

`step_supported` rejects, with a reason, what the backward does not cover: IPC, sleep, contacts, shells, interpolated flexes, rods with stretch stiffness, clamped ends on moving bodies, elastoplasticity, twist hinges that are offset, duplicated, have welded children or are not direct children of the world, negative or non-finite `flex_damping` and `opt.timestep`, and a `flex_bending` whose header, vertex-index or twist-joint slots were changed or whose stiffnesses are out of range. The parameter checks re-run on each eager recorded step while that parameter requires a gradient.

Things to know:

- At the forward's kinks the result is one-sided: the right-hand derivative at `flex_damping == 0`, at DER `kt == 0`, and at DER `dk == 0` where rest and current curvature are orthogonal (which includes every straight hinge of a circular rod); the midpoint of the two one-sided derivatives at a hinge pair with `(tc, ts) == (0, 0)`; elsewhere the derivative of the branch the forward took.
- A straight rod at exact rest with `flex_damping > 0` is a point discontinuity of the forward, so finite differences in `qpos` are not defined there. An exactly folded hinge is singular in `qpos`.
- `eq_solref` with mixed signs or a zero entry follows mujoco_warp's forward, which differs from MuJoCo C at exactly those values.
- Where the forward itself is ill-conditioned in float32 (`h^2 K / M` beyond about 1e7), the Newton backward can return NaN. Hinge-pair rest curvatures below about 1e-18 (other than exactly 0) and torsion entries above about 1.8e19 overflow in the forward.
- As in #2033: gradients need a converged forward solve, the gate is cached per array identity (in-place edits are re-checked only while the array requires a gradient, and never for `opt.timestep`), it is skipped during graph capture, and it assumes a structurally valid `Model`.

Tested on `110d6342` (`main` at `6b1cfe16`). On CPU with the locked versions (`warp-lang` 1.19.0, `mujoco-core` 4.0.2.dev1032532110) the full suite gives 4702 passed, 80 skipped (`main` alone: 4538 passed, 74 skipped). On GPU (A100, `warp-lang` 1.17.0) the `diff` tests give 1004 passed, 1 skipped, and `forward_test.py` 305 passed, 7 skipped. Separately from the unit tests, gradients were compared with finite differences of float64 MuJoCo C on 16 rod models at compiled and at per-hinge perturbed parameters, CG and Newton, 1 and 5 steps (236 of 236 admitted runs pass; worst relative error 1.2e-3, on a stiff chain with edge equalities), on 104 `dk` cases around zero (within 1.1e-3; CPU and GPU agree to 4.8e-6), and over centerline rest curvatures from 1e-22 to 1e-4. Taped 3D gradients are bitwise identical to #2033 (48 arrays) and the untaped `step(m, d)` is bitwise identical to `main` (55 arrays, CPU). 362 invalid `flex_bending` index and switch values and 184 empty, truncated or mis-shaped surveyed parameter arrays are rejected without a crash (run on `396a18a4`). Each test added in the fix commits fails when its code is reverted or mutated. `ruff`, `pre-commit run -a` and the kernel analyzer with `--check_atomic=True` (including `_src/diff/*.py`) are clean.

Not tested: GPU on `warp-lang` 1.19.0 or newer (the driver on these GPUs is too old), Python 3.14, rods above 50 vertices, and per-world batched `eq_solref` / `eq_solimp` on rods. CI has not run on this branch.

---

Not part of the description: what is still open.

- CI has not run on this branch or on #2033 (the workflow waits for a maintainer's approval).
- GPU with `warp-lang` 1.19.0 or newer and Python 3.14 were not tested (see the last paragraph of the description).
- #1535 registers a rule with the same name (`step`); whichever lands second needs a small dispatch on the integrator. This is unchanged from #2033.
