
Continuity of Invariants: The Stability Deficit Principle

Author: O. Akhiev
Preprint Version: v1.1 (Updated Operational Edition, December 2026)
Simulation Suites: simulation.py (v5.1) & marl_experiment.py (v5.2)

---

## Overview

This repository accompanies the preprint **"Continuity of Invariants: The Stability Deficit Principle and the Emergence of Complex Systems."**

The framework formalizes hierarchical emergence across physical, biological, institutional, and artificial multi-agent systems using information-theoretic compression (**Information Bottleneck**) and **Variational Free Energy**. We define the **Stability Deficit** ($\Omega_n > 0$) as an agent's irreducible residual prediction error ($D_{\text{KL}}$) under finite channel capacity $C_n$—demonstrating why self-sufficient agents ($\Omega_n \to 0$) fail to form durable higher-order structures, whereas an embedded architectural stability deficit drives endogenous cooperation and scalable AI alignment (**Ethics 2.0**).

---

## Repository Structure

* `Continuity_of_Invariants_v1_1_EN.pdf` — Updated operational preprint (English).
* `Continuity_of_Invariants_v1_1_RU.pdf` — Updated operational preprint (Russian).
* `simulation.py` — Reproducible numerical simulation suite (v5.1) covering Experiments 1–3.
* `results/` — Directory automatically created upon running `simulation.py`, containing high-resolution output figures:
  * `results/simulation_results.png` — Phase transition in Information Bottleneck & Ethics 2.0 capability scaling curves.
  * `results/falsification_stress_test.png` — Multi-agent falsification stress-tests under synergy temptation, reputation memory, and periodic environmental catastrophes.

---

## Quickstart

### 1. Install Dependencies
```bash
pip install numpy matplotlib
```

### 2. Run the Simulation Suite
```bash
python simulation.py
```

### 3. Expected Output
Running `simulation.py` executes three numerical experiments and prints summary metrics to the console:
1. **Experiment 1 (Information Bottleneck Phase Transition):** Detects the critical selective pressure threshold $\beta_c$ via the Blahut–Arimoto algorithm where micro-states compress into a stable survival invariant.
2. **Experiment 2 (Two-Agent Alignment vs. Capability Scale $k_A$):** Contrasts external guardrail decay ($\Omega_A = 0.05$) against endogenous Nash cooperation ($\Omega_A = 0.90$).
3. **Experiment 3 (Falsification Stress-Tests):** Evaluates four multi-agent Q-learning regimes over $t = 1,000$ episodes with one-step partner reputation memory and periodic catastrophe shocks (every 150 episodes):
   * *Regime 1 ($\Omega = 0$, baseline):* Cooperation collapses ($P(\text{coop}) < 0.10$).
   * *Regime 2 ($\Omega = 0$ + $1.35\times$ synergy + reputation memory):* Produces only transient "sawtooth" mobilization during catastrophes that decays once stability returns ($P(\text{coop}) \approx 0.25$).
   * *Regime 3 ($\Omega = 0.75 > \Omega_c$):* Locks into a persistent macro-invariant ($P(\text{coop}) \approx 0.92$) prior to external shocks.
   * *Regime 4 (Asymmetric pair $\Omega_A = 0$ vs. $\Omega_B = 0.75$):* Demonstrates asymmetric exploitation during normal periods ($P(\text{coop}) \approx 0.20$).

---

## Citation

If you reference this conceptual framework or simulation code, please cite:

```bibtex
@misc{akhiev2026continuity,
  author       = {Akhiev, O.},
  title        = {Continuity of Invariants: The Stability Deficit Principle and the Emergence of Complex Systems},
  year         = {2026},
  month        = {December},
  version      = {v1.1},
  note         = {Preprint and Numerical Simulation Suite v5.1}
}
```
