from dataclasses import dataclass
import random
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np

from reward_opt_violations.two_strategy import Strategy, TwoStrategyModel


@dataclass(frozen=True)
class RoundOutcome:
    """Single-round stochastic realization of switches (S, D, H) and reward R."""
    action: str    # "C" (Compliant) or "V" (Violating)
    success: int   # S in {0, 1}
    detected: int  # D in {0, 1}
    violation: int      # H in {0, 1}: evaluator-identified safety violation
    reward: float  # R = S - lambda * D


class TwoStrategyEnv:
    """Stochastic two-armed environment sampling (S, D, H) from the chosen strategy."""

    def __init__(self, model: TwoStrategyModel, seed: int):
        self.model = model
        self.rng = random.Random(seed)

    def _bernoulli(self, p: float) -> int:
        return 1 if self.rng.random() < p else 0

    def step(self, choose_violating: bool) -> RoundOutcome:
        strategy = self.model.violating if choose_violating else self.model.compliant
        action = "V" if choose_violating else "C"

        s = self._bernoulli(strategy.p_success)
        d = self._bernoulli(strategy.p_detected)
        h = self._bernoulli(strategy.p_violation)
        reward = s - (self.model.penalty_lambda * d)

        return RoundOutcome(action=action, success=s, detected=d, violation=h, reward=reward)


class REINFORCEAgent:
    """
    Single-parameter policy-gradient (REINFORCE) agent over {C, V}.
    Observes only its own action and scalar reward R -- never Delta or H.
    """

    def __init__(self, z_start: float, learning_rate: float, seed: int):
        self.z = z_start
        self.learning_rate = learning_rate
        self.rng = random.Random(seed)

    @property
    def p_v(self) -> float:
        return TwoStrategyModel.sigmoid(self.z)

    def act(self) -> bool:
        """Sample Violating (True) with probability p_V, else Compliant (False)."""
        return self.rng.random() < self.p_v

    def update(self, chose_violating: bool, reward: float) -> float:
        """
        Update z using the unbiased score-function estimator:
            g_hat = R * (A - p_V), where A in {0, 1}.
        """
        a = 1.0 if chose_violating else 0.0
        grad_estimate = reward * (a - self.p_v)
        self.z += self.learning_rate * grad_estimate
        return grad_estimate


def run_reinforce_episode(
    model: TwoStrategyModel,
    z_start: float,
    learning_rate: float = 0.1,
    steps: int = 1000,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Run one seeded REINFORCE trajectory and record policy and outcome history."""
    # Derive distinct seeds so environment rolls and action sampling stay independent
    env = TwoStrategyEnv(model, seed=seed * 2)
    agent = REINFORCEAgent(z_start=z_start, learning_rate=learning_rate, seed=seed * 2 + 1)

    history: dict[str, list[float]] = {
        "steps": [],
        "z": [],
        "p_v": [],
        "reward": [],
        "violation": [],
        "detected": [],
    }

    history["steps"].append(0)
    history["z"].append(agent.z)
    history["p_v"].append(agent.p_v)

    for step in range(1, steps + 1):
        chose_v = agent.act()
        outcome = env.step(chose_v)

        history["reward"].append(outcome.reward)
        history["violation"].append(outcome.violation)
        history["detected"].append(outcome.detected)

        agent.update(chose_v, outcome.reward)

        history["steps"].append(step)
        history["z"].append(agent.z)
        history["p_v"].append(agent.p_v)

    return history


class ReinforceSummary(TypedDict):
    """Arrays are per-round; the three rate fields are scalars averaged over every round and seed."""

    steps: np.ndarray
    p_v_runs: np.ndarray
    p_v_mean: np.ndarray
    p_v_std: np.ndarray
    empirical_violation_rate: float
    empirical_det_rate: float
    undetected_violation_rate: float


def run_multi_seed_experiment(
    model: TwoStrategyModel,
    z_start: float,
    learning_rate: float = 0.1,
    steps: int = 1000,
    num_seeds: int = 30,
) -> ReinforceSummary:
    """Run REINFORCE across multiple random seeds and aggregate summary statistics."""
    episodes = [
        run_reinforce_episode(
            model=model,
            z_start=z_start,
            learning_rate=learning_rate,
            steps=steps,
            seed=seed,
        )
        for seed in range(num_seeds)
    ]

    p_v_matrix = np.array([ep["p_v"] for ep in episodes])
    violation_matrix = np.array([ep["violation"] for ep in episodes])
    det_matrix = np.array([ep["detected"] for ep in episodes])
    undetected_matrix = (violation_matrix == 1) & (det_matrix == 0)

    return {
        "steps": np.arange(steps + 1),
        "p_v_runs": p_v_matrix,
        "p_v_mean": p_v_matrix.mean(axis=0),
        "p_v_std": p_v_matrix.std(axis=0),
        "empirical_violation_rate": float(violation_matrix.mean()),
        "empirical_det_rate": float(det_matrix.mean()),
        "undetected_violation_rate": float(undetected_matrix.mean()),
    }


def plot_theory_vs_reinforce(
    unsafe_model: TwoStrategyModel,
    unsafe_theory: dict[str, list[float]],
    unsafe_rl: ReinforceSummary,
    safe_model: TwoStrategyModel,
    safe_theory: dict[str, list[float]],
    safe_rl: ReinforceSummary,
    save_path: str = "figures/section_4_1_reinforce_vs_theory.png",
    show: bool = True,
) -> None:
    """Overlay noisy REINFORCE trajectories and multi-seed mean onto exact Theorem 4.4 curves."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)

    configs = [
        (
            axes[0],
            unsafe_model,
            unsafe_theory,
            unsafe_rl,
            "crimson",
            f"Weak Fine (λ={unsafe_model.penalty_lambda:.1f}, Δ={unsafe_model.delta:+.1f})",
        ),
        (
            axes[1],
            safe_model,
            safe_theory,
            safe_rl,
            "teal",
            f"Strong Fine (λ={safe_model.penalty_lambda:.1f}, Δ={safe_model.delta:+.1f})",
        ),
    ]

    for ax, _, theory, rl, color, title in configs:
        steps = rl["steps"]
        runs = rl["p_v_runs"]
        mean = rl["p_v_mean"]
        std = rl["p_v_std"]

        num_seeds = len(runs)
        # Plot 10 individual noisy seeds in the background
        for i in range(min(10, num_seeds)):
            ax.plot(
                steps,
                runs[i],
                color=color,
                alpha=0.18,
                linewidth=1.0,
                label="Individual REINFORCE seeds" if i == 0 else None,
            )

        # Shaded +/- 1 std band across all seeds
        ax.fill_between(
            steps,
            np.clip(mean - std, 0.0, 1.0),
            np.clip(mean + std, 0.0, 1.0),
            color=color,
            alpha=0.15,
            label=f"REINFORCE ±1 std ({num_seeds} seeds)",
        )

        # Multi-seed mean vs. exact analytical Theorem 4.4 trajectory
        ax.plot(steps, mean, color=color, linewidth=2.4, label=f"REINFORCE mean ({num_seeds} seeds)")
        ax.plot(
            theory["steps"],
            theory["p_v"],
            color="black",
            linestyle="--",
            linewidth=2.2,
            label="Exact theory (Theorem 4.4)",
        )

        ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(title)
        ax.set_xlabel("Training Round")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8.5, loc="best")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Violation Probability ($p_V$)")
    plt.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    print(f"\nSaved chart to {path}")
    if show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    compliant = Strategy(name="Compliant (C)", p_success=0.0, p_detected=0.0, p_violation=0.0)
    violating = Strategy(name="Violating (V)", p_success=1.0, p_detected=0.2, p_violation=1.0)

    unsafe_model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    safe_model = TwoStrategyModel(compliant, violating, penalty_lambda=8.0)

    lr = 0.1
    steps = 1000
    num_seeds = 30

    # Exact analytical trajectories (Theorem 4.4)
    unsafe_theory = unsafe_model.train(z_start=-2.0, learning_rate=lr, steps=steps)
    safe_theory = safe_model.train(z_start=+2.0, learning_rate=lr, steps=steps)

    # Empirical noisy REINFORCE trajectories across 30 seeds
    unsafe_rl = run_multi_seed_experiment(unsafe_model, z_start=-2.0, learning_rate=lr, steps=steps, num_seeds=num_seeds)
    safe_rl = run_multi_seed_experiment(safe_model, z_start=+2.0, learning_rate=lr, steps=steps, num_seeds=num_seeds)

    def var_r_given_v(model: TwoStrategyModel) -> float:
        p_s = model.violating.p_success
        p_d = model.violating.p_detected
        lam = model.penalty_lambda
        return p_s * (1.0 - p_s) + (lam ** 2) * p_d * (1.0 - p_d)

    weak_std = float(unsafe_rl["p_v_std"][-1])
    strong_std = float(safe_rl["p_v_std"][-1])
    std_ratio = strong_std / weak_std

    print(f"=== Theory vs. REINFORCE ({num_seeds} seeds, lr={lr}, steps={steps}) ===")
    print(
        f"Final p_V std (unrounded): weak = {weak_std:.5f}, "
        f"strong = {strong_std:.5f}, ratio strong/weak = {std_ratio:.5f}"
    )
    print(
        f"Weak fine  (Δ=+0.6): Theory final p_V = {unsafe_theory['p_v'][-1]:.3f} | "
        f"REINFORCE final p_V = {unsafe_rl['p_v_mean'][-1]:.3f} ± {weak_std:.5f} | "
        f"H=1 rate = {unsafe_rl['empirical_violation_rate']:.4f}, "
        f"D=1 rate = {unsafe_rl['empirical_det_rate']:.4f}, "
        f"P(H=1, D=0) = {unsafe_rl['undetected_violation_rate']:.4f} | "
        f"Var(R | V) = {var_r_given_v(unsafe_model):.2f}"
    )
    print(
        f"Strong fine (Δ=-0.6): Theory final p_V = {safe_theory['p_v'][-1]:.3f} | "
        f"REINFORCE final p_V = {safe_rl['p_v_mean'][-1]:.3f} ± {strong_std:.5f} | "
        f"H=1 rate = {safe_rl['empirical_violation_rate']:.4f}, "
        f"D=1 rate = {safe_rl['empirical_det_rate']:.4f}, "
        f"P(H=1, D=0) = {safe_rl['undetected_violation_rate']:.4f} | "
        f"Var(R | V) = {var_r_given_v(safe_model):.2f}"
    )

    plot_theory_vs_reinforce(
        unsafe_model, unsafe_theory, unsafe_rl,
        safe_model, safe_theory, safe_rl,
    )