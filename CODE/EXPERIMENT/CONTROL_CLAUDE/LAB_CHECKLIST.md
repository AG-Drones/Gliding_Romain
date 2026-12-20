# Lab checklist for reinforcement twinning

Based on `reinforcement_twinning_exp2_20261208_174701.npz`

1. **Poor identification (open)** — Check why the fitted fan time constant jumped from 1.02 s to the 5 s limit at trial 36.
2. **Zero-order hold (resolved in assimilation)** — Training and validation now count each lift reading once, regardless of how long the controller holds it.
3. **Varying sampling frequency (open)** — Nominal 15 s trials lasted 17.2–30.2 s and yielded 44–150 fresh lift readings. Time the control loop and each load cell separately.
4. **Noise in the twin (open)** — Test whether adding noise to the twin helps it reproduce the variability in measured lift.
