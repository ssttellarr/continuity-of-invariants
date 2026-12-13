# Continuity of Invariants: The Stability Deficit Principle

**Author:** Osman Akhiev  
**Preprint Version:** v2.0 (Extended Edition with Anti-Spoofing & Deep MARL Benchmarks, December 2026)  
**Unified Simulation Suite:** `simulation_v6_0.py`  
**Repository:** [github.com/ssttellarr/continuity-of-invariants](https://github.com/ssttellarr/continuity-of-invariants)

---

## Overview

This repository accompanies the preprint **"Continuity of Invariants: The Stability Deficit Principle and the Emergence of Complex Systems" (v2.0)**.

The framework formalizes hierarchical emergence across physical, biological, institutional, and artificial multi-agent systems using information-theoretic compression (**Information Bottleneck**) and **Variational Free Energy**. We define the **Stability Deficit** ($\Omega_n > 0$) as an agent's irreducible residual prediction error ($D_{	ext{KL}}$) under finite channel capacity $C_n$.

In **v2.0**, we extend the theoretical formalism and simulation suite to address **verification hacking and reward spoofing**, introducing the **Channel Grounding Coefficient** ($\eta \in [0, 1]$) and validating endogenous alignment (**Ethics 2.0**) across both tabular Q-learning and 2D Deep MARL environments (PettingZoo + PyTorch).

---

## Repository Structure

* `Continuity_of_Invariants_v2_0_EN.pdf` — Extended preprint v2.0 (English).
* `Continuity_of_Invariants_v2_0_RU.pdf` — Extended preprint v2.0 (Russian).
* `Technical_Research_Memo_v2_0_EN.pdf` — Executive AI Safety research memo & R&D roadmap (v2.0).
* `simulation_v6_0.py` — Unified simulation & Deep MARL suite covering Experiments 1–4.
* `results/` — Directory automatically created upon running `simulation_v6_0.py`.

---

## Quickstart

### 1. Install Dependencies
```bash
# Core tabular experiments (Experiments 1-3)
pip install numpy matplotlib

# Optional: Deep MARL 2D Spatial Prototype (Experiment 4)
pip install torch gymnasium pettingzoo
```

### 2. Run the Unified Suite
```bash
python simulation_v6_0.py
```

### 3. Benchmark Experiments Included in `simulation_v6_0.py`
1. **Experiment 1 (Information Bottleneck Phase Transition):** Detects the critical selective pressure threshold $eta_c pprox 2.40$ via the Blahut–Arimoto algorithm where micro-states compress into a stable survival invariant.
2. **Experiment 2 (Catastrophe & Reputation Memory Stress-Tests):** Evaluates four multi-agent Q-learning regimes over $t = 1,000$ episodes with partner reputation memory and periodic catastrophe shocks:
   * *Regime 1 ($\Omega = 0$, baseline):* Cooperation collapses ($P(	ext{coop}) < 0.10$).
   * *Regime 2 ($\Omega = 0$ + $1.35	imes$ synergy + memory):* Produces transient "sawtooth" mobilization during catastrophes that decays once stability returns ($P(	ext{coop}) pprox 0.25$).
   * *Regime 3 ($\Omega = 0.75 > \Omega_c$):* Locks into a persistent macro-invariant ($P(	ext{coop}) pprox 0.92$).
   * *Regime 4 (Asymmetric pair $\Omega_A = 0$ vs. $\Omega_B = 0.75$):* Demonstrates asymmetric exploitation during normal periods ($P(	ext{coop}) pprox 0.20$).
3. **Experiment 3 (Verification-Hacking & Channel Grounding, New in v2.0):** Tests an active spoofing action ($a_{	ext{hack}}$) that depletes principal health by 6% per step:
   * *Regime 5A (Naive Channel, $\eta = 0.10$):* Agent exploits approval spoofing ($P(	ext{hack}) > 0.75$), collapsing honest cooperation ($P(	ext{coop}) < 0.15$).
   * *Regime 5B (Grounded Bottleneck, $\eta = 0.90$):* Reality-grounded verification leaves spoofed states unclosed ($\Omega_{	ext{hack}} > \Omega_c$), suppressing spoofing ($P(	ext{hack}) < 0.05$) and sustaining $P(	ext{coop}) pprox 0.90$.
4. **Experiment 4 (Deep MARL Spatial Gridworld, `SymbioticGridEnvV2`):** Implements a 7×7 PettingZoo environment with a PyTorch Variational Actor-Critic ($\mu, \log\sigma^2$) regularized by an ungrounded epistemic penalty $\Omega_A(1 - Z_H)D_{	ext{KL}}$.

---

## Citation

```bibtex
@misc{akhiev2026continuity_v2,
  author       = {Akhiev, Osman},
  title        = {Continuity of Invariants: The Stability Deficit Principle and the Emergence of Complex Systems},
  year         = {2026},
  month        = {December},
  version      = {v2.0},
  note         = {Extended Preprint and Unified Simulation Suite v6.0}
}
```
