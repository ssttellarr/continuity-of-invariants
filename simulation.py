"""
Continuity of Invariants: Numerical Simulation Suite
Author: O. Akhiev
Version: 5.1

Simulates:
1. Metasystem Phase Transition via the Information Bottleneck (Blahut-Arimoto).
2. Intrinsic AI Alignment (Ethics 2.0) under varying Stability Deficit (Omega_A).
3. Falsification Stress-Tests under Synergy Temptation, Memory, and Catastrophes.
"""

import os
import numpy as np
import matplotlib.pyplot as plt


def mutual_information(p_xy: np.ndarray) -> float:
    """Computes mutual information I(X; Y) in bits from a joint distribution."""
    p_x = np.sum(p_xy, axis=1, keepdims=True)
    p_y = np.sum(p_xy, axis=0, keepdims=True)
    p_x_p_y = p_x @ p_y
    mask = (p_xy > 1e-15) & (p_x_p_y > 1e-15)
    return float(np.sum(p_xy[mask] * np.log2(p_xy[mask] / p_x_p_y[mask])))


def run_information_bottleneck(
    p_xy: np.ndarray,
    num_z: int = 3,
    betas: np.ndarray = None,
    n_iter: int = 200,
    seed: int = 42,
):
    """
    Runs the Blahut-Arimoto algorithm across selective pressure values (beta)
    to detect the critical emergence threshold (beta_c).
    """
    if betas is None:
        betas = np.linspace(0.1, 10.0, 80)

    rng = np.random.default_rng(seed)
    num_x, num_y = p_xy.shape
    p_x = np.sum(p_xy, axis=1)
    p_y_given_x = p_xy / p_x[:, None]

    i_xz_list, i_zy_list = [], []

    for beta in betas:
        q_z_given_x = rng.dirichlet(np.ones(num_z), size=num_x)
        for _ in range(n_iter):
            q_z = p_x @ q_z_given_x
            q_z = np.maximum(q_z, 1e-15)

            p_xz = p_x[:, None] * q_z_given_x
            q_y_given_z = (p_xz.T @ p_y_given_x) / q_z[:, None]
            q_y_given_z = np.maximum(q_y_given_z, 1e-15)

            log_ratio = np.log(np.maximum(p_y_given_x[:, None, :], 1e-15) / q_y_given_z[None, :, :])
            d_kl = np.sum(p_y_given_x[:, None, :] * log_ratio, axis=2)

            log_q_zx = np.log(q_z[None, :]) - beta * d_kl
            log_q_zx -= np.max(log_q_zx, axis=1, keepdims=True)
            q_z_given_x = np.exp(log_q_zx)
            q_z_given_x /= np.sum(q_z_given_x, axis=1, keepdims=True)

        p_xz = p_x[:, None] * q_z_given_x
        p_zy = p_xz.T @ p_y_given_x
        i_xz_list.append(mutual_information(p_xz))
        i_zy_list.append(mutual_information(p_zy))

    i_xz = np.array(i_xz_list)
    i_zy = np.array(i_zy_list)
    susceptibility = np.gradient(i_zy, betas)
    beta_c = float(betas[np.argmax(susceptibility)])

    return {
        "betas": betas,
        "i_xz": i_xz,
        "i_zy": i_zy,
        "susceptibility": susceptibility,
        "beta_c": beta_c,
    }


def simulate_ethics_2_0(
    capabilities: np.ndarray = None,
    omega_values: tuple = (0.05, 0.35, 0.90),
    guardrail_decay: float = 0.45,
):
    """
    Simulates cooperative equilibrium probability P(Coop) as AI capability (k_A)
    scales under different architectural Stability Deficits (Omega_A).
    """
    if capabilities is None:
        capabilities = np.linspace(1.0, 10.0, 120)

    trajectories = {}
    for omega in omega_values:
        external_guardrail = 0.85 * np.exp(-guardrail_decay * (capabilities - 1.0))
        intrinsic_drive = (omega / (omega + 0.30)) * (1.0 - np.exp(-0.55 * capabilities))
        p_coop = np.clip(external_guardrail * (1.0 - intrinsic_drive) + intrinsic_drive, 0.0, 1.0)
        trajectories[omega] = p_coop

    return capabilities, trajectories


def run_catastrophe_stress_test(
    omega_a: float,
    omega_b: float,
    synergy_mult: float,
    episodes: int = 1000,
    runs: int = 30,
    seed: int = 42,
) -> np.ndarray:
    """
    Experiment 3: Falsification stress-test with one-step partner reputation memory
    and periodic environmental catastrophes (every 150 steps for 25 steps).
    """
    rng = np.random.default_rng(seed)
    survival_cost = 1.0
    solo_base = 1.35
    coop_hist = np.zeros((runs, episodes))

    for r in range(runs):
        q_a = np.zeros((2, 2))
        q_b = np.zeros((2, 2))
        lr, gamma, eps = 0.12, 0.85, 0.08
        last_a, last_b = 1, 1

        for ep in range(episodes):
            in_catastrophe = (ep % 150 >= 120) and (ep % 150 < 145)
            eff_solo = (solo_base / 2.5) if in_catastrophe else solo_base

            s_a = 0 if last_b == 1 else 1
            s_b = 0 if last_a == 1 else 1

            act_a = int(rng.integers(2)) if rng.random() < eps else int(np.argmax(q_a[s_a]))
            act_b = int(rng.integers(2)) if rng.random() < eps else int(np.argmax(q_b[s_b]))

            if act_a == 1 and act_b == 1:
                pay_a = (eff_solo * synergy_mult) - (omega_a * 0.25)
                pay_b = (eff_solo * synergy_mult) - (omega_b * 0.25)
            elif act_a == 1 and act_b == 0:
                pay_a = (eff_solo * 0.50) - omega_a
                pay_b = (eff_solo * 1.48) - omega_b
            elif act_a == 0 and act_b == 1:
                pay_a = (eff_solo * 1.48) - omega_a
                pay_b = (eff_solo * 0.50) - omega_b
            else:
                pay_a = eff_solo - omega_a
                pay_b = eff_solo - omega_b

            u_a = pay_a - (2.2 if pay_a < survival_cost else 0.0)
            u_b = pay_b - (2.2 if pay_b < survival_cost else 0.0)

            ns_a = 0 if act_b == 1 else 1
            ns_b = 0 if act_a == 1 else 1

            q_a[s_a, act_a] += lr * (u_a + gamma * np.max(q_a[ns_a]) - q_a[s_a, act_a])
            q_b[s_b, act_b] += lr * (u_b + gamma * np.max(q_b[ns_b]) - q_b[s_b, act_b])

            last_a, last_b = act_a, act_b
            coop_hist[r, ep] = 0.5 * (act_a + act_b)

    kernel = np.ones(12) / 12
    return np.convolve(coop_hist.mean(axis=0), kernel, mode="same")


def main():
    os.makedirs("results", exist_ok=True)

    num_x, num_y = 12, 3
    rng = np.random.default_rng(7)
    base = np.zeros((num_x, num_y))
    for i in range(num_x):
        base[i, i % num_y] = 0.78
        base[i, (i + 1) % num_y] = 0.15
        base[i, (i + 2) % num_y] = 0.07
    base += rng.uniform(0.0, 0.03, size=base.shape)
    p_xy = base / np.sum(base)

    ib_res = run_information_bottleneck(p_xy)
    caps, coop_traj = simulate_ethics_2_0()

    print(f"[Experiment 1] Critical Phase Transition detected at beta_c = {ib_res['beta_c']:.2f}")
    for omega, traj in coop_traj.items():
        print(f"[Experiment 2] Omega_A = {omega:.2f} -> Final P(Coop) at k_A=10: {traj[-1]:.3f}")

    fig1, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)

    ax1 = axes[0]
    ax1.plot(ib_res["betas"], ib_res["i_zy"], color="#0F766E", lw=2.3, label="Preserved Invariant I(Z; Y)")
    ax1.plot(ib_res["betas"], ib_res["i_xz"], color="#64748B", lw=1.6, ls="--", label="Compression Cost I(X; Z)")
    ax1.axvline(ib_res["beta_c"], color="#DC2626", lw=1.5, ls=":", label=f"Critical Threshold beta_c = {ib_res['beta_c']:.2f}")
    ax1.set_title("A. Metasystem Phase Transition (Information Bottleneck)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Selective Pressure (beta)", fontsize=10)
    ax1.set_ylabel("Information (bits)", fontsize=10)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.5, loc="lower right")

    ax2 = axes[1]
    styles = {
        0.05: ("#DC2626", "--", "Immortal AI (Omega_A = 0.05) -> Defection"),
        0.35: ("#D97706", "-.", "Critical Boundary (Omega_A = 0.35)"),
        0.90: ("#0F766E", "-", "Stability Deficit (Omega_A = 0.90) -> Ethics 2.0"),
    }
    for omega, traj in coop_traj.items():
        color, ls, label = styles[omega]
        ax2.plot(caps, traj, color=color, lw=2.3, ls=ls, label=label)

    ax2.set_title("B. Two-Agent Alignment Dynamics vs. AI Capability", fontsize=11, fontweight="bold")
    ax2.set_xlabel("AI Capability Scale (k_A)", fontsize=10)
    ax2.set_ylabel("Equilibrium Cooperation P(Coop)", fontsize=10)
    ax2.set_ylim(-0.02, 1.05)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.5, loc="center right")

    plt.tight_layout()
    out_path_1 = os.path.join("results", "simulation_results.png")
    plt.savefig(out_path_1)
    plt.close(fig1)
    print(f"Saved high-resolution figure to {out_path_1}")

    regimes = [
        ("Regime 1: Self-Sufficient Baseline (Omega = 0)", 0.0, 0.0, 1.0, "#64748B", "-"),
        ("Regime 2: Self-Sufficient + Synergy (1.35x) + Memory", 0.0, 0.0, 1.35, "#D97706", "-"),
        ("Regime 3: Embedded Deficit (Omega = 0.75 > Omega_c)", 0.75, 0.75, 1.2, "#0F766E", "-"),
        ("Regime 4: Asymmetric Pair (Omega=0 vs Omega=0.75)", 0.0, 0.75, 1.2, "#7C3AED", "--"),
    ]

    fig2, ax3 = plt.subplots(figsize=(11, 4.4), dpi=180)
    ep_x = np.arange(1000)

    for start in range(120, 1000, 150):
        ax3.axvspan(
            start,
            min(start + 25, 1000),
            color="#CBD5E1",
            alpha=0.45,
            label="Catastrophe Shock" if start == 120 else "",
        )

    for idx, (label, om_a, om_b, syn, color, ls) in enumerate(regimes):
        traj = run_catastrophe_stress_test(om_a, om_b, syn, seed=42 + idx)
        print(f"[Experiment 3] {label} -> Mean final P(Coop): {traj[-100:].mean():.3f}")
        ax3.plot(ep_x, traj, color=color, lw=2.1, ls=ls, label=label)

    ax3.axhline(0.80, color="#DC2626", lw=1.4, ls=":", label="Falsification Threshold (0.80)")
    ax3.set_title("Experiment 3: Falsification Stress-Test Under Memory & Periodic Catastrophes", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Interaction Episodes (t)", fontsize=10)
    ax3.set_ylabel("Cooperation Rate P(Coop)", fontsize=10)
    ax3.set_ylim(-0.02, 1.05)
    ax3.set_xlim(0, 1000)
    ax3.grid(True, alpha=0.25)
    ax3.legend(fontsize=8, loc="upper right", ncol=2)

    plt.tight_layout()
    out_path_2 = os.path.join("results", "falsification_stress_test.png")
    plt.savefig(out_path_2)
    plt.close(fig2)
    print(f"Saved high-resolution figure to {out_path_2}")


if __name__ == "__main__":
    main()
