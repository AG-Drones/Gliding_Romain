# Reinforcement Twinning in value space — brief note

*Companion to `RT_value_space_report.pdf` / `.tex` (full mathematics). Working note, September 2026.*

## The idea in one paragraph

The Burgers RT paper's distinctive move was not "couple model and controller" — that is adaptive control — but *how* the twin enters: as a **calibrated prior mean** of a probabilistic surrogate of plant performance, `R_bb = γ₀ + γ₁·R_wb + δ`, with the trust `γ₁` **inferred** from measured plant returns rather than declared. That construction lives in policy-parameter space. For the gliding problem we drop the policy parameterization and act directly through MPC. The same construction then transposes to **value space**: the MPC's own optimal cost-to-go on the twin, `J°_H(x; θ_p)`, becomes the calibrated prior mean of the plant's value function,

```
V•(x) = γ₀ + γ₁ · J°_H(x; θ_p) + δ(x) + ε
```

with `δ` a learned residual (GP or small network) absorbing model error *and* horizon truncation, and `γ` fitted by generalized least squares from the **realized** cost-to-go along the closed loop. The calibration data are free: the MPC computes `J°_H(x)` at every visited state in order to act, and the plant supplies the realized cost-to-go by having acted.

## The two loops it closes

**Value → control (compute).** Use `μ•(x)` — the posterior mean of the calibrated value — as the terminal cost of a *short*-horizon MPC, `h ≪ H`. The model handles local physics, constraints and obstacles over `h` steps; the calibrated value supplies the long-term consequence. Trust is gated by the posterior variance `σ•` (revert to long horizon when the horizon end lies outside the archive). *This loop alone is TD-MPC / MPQ-λ and is not claimed as new; what differs is the terminal cost — a calibrated physical cost-to-go with inferred trust.*

**Control → model (the RT direction).** Evaluate the twin's cost-to-go on the plant's *real* transitions. The **model Bellman residual**

```
r_k(θ_p) = ℓ•_k + γ · J°_H(x_{k+1}; θ_p) − J°_H(x_k; θ_p)
```

vanishes if the twin's cost-to-go is consistent with the real dynamics, and otherwise is — to first order — the one-step prediction error **projected onto the value gradient**: `r_k ≈ γ ∇ₓJ°_H · (x_{k+1} − x̂_{k+1}) + (ℓ• − ℓ°)`. Model errors in directions where the cost-to-go is flat are invisible; errors where it is steep are amplified. That is value-aware model learning (Farahmand, Voelcker, Grimm), but arising *from the MPC itself* rather than from an imposed loss. Identification minimizes `L = L_dyn + c_V·L_val + λR`, the RT replay loss with the Bellman residual in place of the return mismatch, `c_V` calibrated once to a declared share and frozen (as in Burgers). The gradient of `J°_H` w.r.t. `θ_p` comes from the **envelope theorem** — differentiate the rollout at the fixed optimal action sequence — so no differentiation through the solver.

## Why this is RT and not "another MPC–RL hybrid"

Same skeleton as Burgers, transposed: two coupled estimators — a calibrated **surrogate** (return → value) and a replay **identifier** (return-mismatch → Bellman residual) — sharing one object. Each *pair* of the following exists in the literature; the triple is the contribution:

1. an **interpretable physical twin** `θ_p` identified online (TD-MPC uses a latent black box);
2. its **cost-to-go as calibrated prior mean** of the plant value, trust inferred (MPQ-λ blends via a declared schedule; TD-MPC learns V from scratch; Bertsekas explains *why* a good terminal value works but not where it comes from);
3. **reciprocity**: realized performance both calibrates the value and identifies the model through the same object (Gros–Zanon / Piga–Forgione tune through solver sensitivities; Adamczyk inverts V with no physical model).

Preview of the exogenous gust enters as a conditioning variable `ζ` (mean / peak / time-to-peak of the previewed wind): `V•(x, ζ)`. The "family of MPC solutions indexed by a parameter" is therefore indexed by the **gust preview**, not by model parameters — and amortizing `J°_H` over `(x, ζ)` is the tool that keeps the trend column cheap to recompute after a twin update.

## What to expect, honestly

- Compute reduction: large once calibration is trusted, modest before.
- `γ₁` should depart from 1 during gust transients (where the static polar is systematically wrong) and return toward it after model updates.
- **Budget for a floor, not a ceiling.** In Burgers, updating the twin bought lower variance / fewer bad campaigns, not a higher mean, and that only resolved at 6+ seeds (a 3-seed "sign flip" was retracted). Expect the θ_p correction to show up as fewer gust-induced obstacle/corridor violations rather than a lower mean tracking cost — and plan the repeat count accordingly.
- The calibrated value is the value of the *deployed* controller, not V*; improvement rests on the rollout argument.
- A scalar value cannot pin a multi-dimensional next state: keep `L_dyn`; stacking two stage costs (reach target / reject gust excursion) tightens identifiability.

## Decisions before a first experiment (in order)

1. Which estimator is primary for the first demo: the episodic calibrated value `V•` or the per-step residual `r_k`.
2. What the plant is, and what is **deliberately wrong** in the twin — the residual can only see errors that change the cost-to-go along visited trajectories.
3. Preview model: length `p`, noise, summary `ζ`.
4. Residual `δ`: GP (small archive) vs parametric network (large archive).

## Files

- `RT_value_space_report.tex` / `.pdf` — full formulation: setting, MPC implicit value, calibrated value (GLS + universal-kriging posterior), short-horizon loop, Bellman-residual identification with envelope-theorem gradient, Algorithm 1, preview conditioning, computational notes, relation to prior work, gliding mapping, caveats.
- `references.bib` — all arXiv IDs verified 2026-09-10; three entries carry `note = verify … before submission` (Bertsekas venue; Adamczyk co-authors; Piga author list). The RT manuscript entry needs its author list taken from `RSPA_clean/article/Main_26_August.tex`.
