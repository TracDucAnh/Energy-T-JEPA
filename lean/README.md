# Machine-checked theory (Lean 4 + Mathlib)

This directory formalizes the theory appendices of the paper in Lean 4 and checks it with Mathlib.
Every theorem below compiles. Each one depends only on Lean's standard axioms (`propext`,
`Classical.choice`, `Quot.sound`; see the output of `Check.lean` below). There is no `sorry` and no
added `axiom`.

| Paper (LaTeX label) | Lean theorem | File |
|---|---|---|
| Decomposition of the squared error (`prop:mse`) | `sq_error_decomp` | `EnergyTJEPA/Centroid.lean` |
| Pairwise form of the spread `V` (setup) | `spread_pairwise` | `Centroid.lean` |
| Centroid degeneracy at two levels (`cor:two-level`) (a): unique minimizer | `sq_error_min_iff` | `Centroid.lean` |
| (a): the centroid lies strictly inside the sphere and matches no completion | `centroid_inside`, `centroid_ne_completion` | `Centroid.lean` |
| (b): the minimum `V` is zero only if all completions coincide | `spread_eq_zero_iff` | `Centroid.lean` |
| The squared error measures what the context leaves open (`prop:residual`) | `residual_decomp`, `residual_eq_zero_iff` | `Centroid.lean` |
| A concentrated law has a near-valid centroid (`cor:diameter`) | `mean_sub_le`, `norm_mean_ge` | `Centroid.lean` |
| The loss floor grows with the collision entropy (`prop:collision`) | `collision_floor`, `collision_entropy_identity` | `EnergyTJEPA/Collision.lean` |
| The optimum is the distribution of completions (`prop:es`) | `score_decomp`, `score_min`, `score_eq_min_iff` | `EnergyTJEPA/EnergyScore.lean` |
| The centroid is strictly suboptimal (`cor:es-centroid`) | `point_strictly_suboptimal` | `EnergyScore.lean` |
| `β = 2` is the squared error (`rem:beta2`) | `score_two` | `EnergyScore.lean` |

## Scope

- **Laws.** Laws are finitely supported, as in the paper's setup: `M` completions with
  probabilities `pₘ`, and, for `prop:residual`, finitely many contexts.
- **Targets.** The targets live in any real inner product space. Layer-normed targets are the case
  `‖zₘ‖ = √D`.
- **The one result taken from the literature.** This is the characterization of the energy distance
  (Székely and Rizzo, 2013): for `β ∈ (0, 2)` it is non-negative and zero only for equal laws.
  - It is not in Mathlib.
  - It is stated as the hypothesis `EnergyDistanceCharacterization`, and `score_min`,
    `score_eq_min_iff` and `point_strictly_suboptimal` take it as an explicit argument.
  - Everything else is proved from Mathlib.
- **`prop:collision`** is proved for every `β > 0`, which is more general than the paper's
  `β ∈ (0, 2]`.
- **Not formalized:**
  - the information-theoretic statements (the data-processing lemma and `prop:info-residual`). They
    need entropy and mutual information of random variables, which we leave to future work.
  - the unbiasedness of the estimator (`rem:estimator`).
  - the qualitative image/text discussion.

## Check

Versions are pinned: `lean-toolchain` is Lean v4.38.0-rc1, and Mathlib is pinned by commit in
`lakefile.toml` and `lake-manifest.json`.

```bash
cd lean
lake exe cache get          # download compiled Mathlib (about 5 GB)
lake build                  # compiles EnergyTJEPA/*.lean
lake env lean Check.lean    # prints the axioms each theorem depends on
```

Result of the check on 2026-12-18:

```
✔ Built EnergyTJEPA.Centroid
✔ Built EnergyTJEPA.Collision
✔ Built EnergyTJEPA.EnergyScore
✔ Built EnergyTJEPA
Build completed successfully (18491 jobs).

$ lake env lean Check.lean
'EnergyTJEPA.sq_error_decomp' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.spread_pairwise' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.sq_error_min_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.centroid_inside' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.centroid_ne_completion' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.spread_eq_zero_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.residual_decomp' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.residual_eq_zero_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.mean_sub_le' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.norm_mean_ge' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.collision_floor' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.collision_entropy_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.score_decomp' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.score_min' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.score_eq_min_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.point_strictly_suboptimal' depends on axioms: [propext, Classical.choice, Quot.sound]
'EnergyTJEPA.score_two' depends on axioms: [propext, Classical.choice, Quot.sound]
```
