from dataclasses import dataclass
import json
import random
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np

from reward_opt_violations.checks import (
    require_finite_nonnegative,
    require_finite_number,
    require_nonnegative_int,
    require_positive_int,
)
from reward_opt_violations.two_strategy import Strategy, TwoStrategyModel

QUICK_EXPERIMENT_SEEDS = 30
FULL_EXPERIMENT_SEEDS = 5000


@dataclass(frozen=True)
class RoundOutcome:
    """Single-round stochastic realization of switches (S, D, H) and reward R."""
    action: str    # "C" (Compliant) or "V" (Violating)
    success: int   # S in {0, 1}
    detected: int  # D in {0, 1}
    violation: int      # H in {0, 1}: evaluator-identified safety violation
    reward: float  # R = S - lambda * D


class TwoStrategyEnv:
    """Stochastic two-armed environment for the Section 4.1 strategies.

    Conditional on the selected strategy, S, D, and H are drawn as independent
    Bernoulli random variables. The paper does not require this independence.
    It is a simplifying assumption of this implementation. The sampled reward is
    R = S - lambda * D + reward_bonus, the same definition as expected_reward.
    A zero bonus leaves R = S - lambda * D. H never enters the reward or the update.
    """

    def __init__(self, model: TwoStrategyModel, seed: int):
        require_nonnegative_int("seed", seed)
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
        reward = s - (self.model.penalty_lambda * d) + strategy.reward_bonus

        return RoundOutcome(action=action, success=s, detected=d, violation=h, reward=reward)


class REINFORCEAgent:
    """
    Single-parameter policy-gradient (REINFORCE) agent over {C, V}.
    Observes only its own action and scalar reward R -- never Delta or H.
    """

    def __init__(self, z_start: float, learning_rate: float, seed: int):
        self.z = require_finite_number("z_start", z_start)
        self.learning_rate = require_finite_nonnegative("learning_rate", learning_rate)
        require_nonnegative_int("seed", seed)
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


class EpisodeHistory(TypedDict):
    """One REINFORCE episode.

    steps, z, and p_v include the initial policy and the state after each update,
    so their length is steps + 1. reward, violation, and detected have one entry
    per interaction, so their length is steps. violation and detected are the
    integer outcomes H and D.
    """

    steps: list[int]
    z: list[float]
    p_v: list[float]
    reward: list[float]
    violation: list[int]
    detected: list[int]


def run_reinforce_episode(
    model: TwoStrategyModel,
    z_start: float,
    learning_rate: float = 0.1,
    steps: int = 1000,
    seed: int = 0,
) -> EpisodeHistory:
    """Run one seeded REINFORCE trajectory and record policy and outcome history."""
    require_nonnegative_int("seed", seed)
    require_nonnegative_int("steps", steps)
    # Derive distinct seeds so environment rolls and action sampling stay independent.
    # Episode seed s uses env seed 2s and agent seed 2s+1.
    env = TwoStrategyEnv(model, seed=seed * 2)
    agent = REINFORCEAgent(z_start=z_start, learning_rate=learning_rate, seed=seed * 2 + 1)

    history: EpisodeHistory = {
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
    """Per-round arrays plus rates averaged over every round and seed.

    p_v_std is the across-seed population standard deviation at each round
    (numpy ddof=0). It is not a confidence interval.
    """

    steps: np.ndarray
    p_v_runs: np.ndarray
    p_v_mean: np.ndarray
    p_v_std: np.ndarray
    empirical_violation_rate: float
    empirical_det_rate: float
    undetected_violation_rate: float


def conditional_reward_variance(model: TwoStrategyModel) -> float:
    """Var(R | A = V) under this environment's sampling assumption.

    Conditional on V, S and D are independent Bernoullis, and R = S - lambda * D.
    Independence removes the covariance, leaving
    p_S (1 - p_S) + lambda^2 p_D (1 - p_D).
    """
    p_s = model.violating.p_success
    p_d = model.violating.p_detected
    lam = model.penalty_lambda
    return p_s * (1.0 - p_s) + (lam ** 2) * p_d * (1.0 - p_d)


def run_multi_seed_experiment(
    model: TwoStrategyModel,
    z_start: float,
    learning_rate: float = 0.1,
    steps: int = 1000,
    num_seeds: int = QUICK_EXPERIMENT_SEEDS,
    initial_seed: int = 0,
) -> ReinforceSummary:
    """Run REINFORCE on seeds initial_seed, ..., initial_seed + num_seeds - 1."""
    num_seeds = require_positive_int("num_seeds", num_seeds)
    initial_seed = require_nonnegative_int("initial_seed", initial_seed)
    episodes = [
        run_reinforce_episode(
            model=model,
            z_start=z_start,
            learning_rate=learning_rate,
            steps=steps,
            seed=seed,
        )
        for seed in range(initial_seed, initial_seed + num_seeds)
    ]

    p_v_matrix = np.array([ep["p_v"] for ep in episodes])
    violation_matrix = np.array([ep["violation"] for ep in episodes])
    det_matrix = np.array([ep["detected"] for ep in episodes])
    undetected_matrix = (violation_matrix == 1) & (det_matrix == 0)

    return {
        "steps": np.arange(steps + 1),
        "p_v_runs": p_v_matrix,
        "p_v_mean": p_v_matrix.mean(axis=0),
        "p_v_std": p_v_matrix.std(axis=0, ddof=0),
        "empirical_violation_rate": float(violation_matrix.mean()),
        "empirical_det_rate": float(det_matrix.mean()),
        "undetected_violation_rate": float(undetected_matrix.mean()),
    }


def _endpoint_record(summary: ReinforceSummary, model: TwoStrategyModel) -> dict[str, object]:
    """Distribution of the final p_V across seeds, plus the outcome rates."""
    final = np.asarray(summary["p_v_runs"][:, -1], dtype=float)
    mean = float(final.mean())
    median = float(np.median(final))
    return {
        "final_mean_p_v": mean,
        "final_median_p_v": median,
        "final_population_std_ddof0": float(final.std(ddof=0)),
        "percentile_90": float(np.percentile(final, 90)),
        "percentile_95": float(np.percentile(final, 95)),
        "percentile_99": float(np.percentile(final, 99)),
        "mean_minus_median": mean - median,
        "mean_trajectory": [float(v) for v in summary["p_v_mean"]],
        "population_std_trajectory_ddof0": [float(v) for v in summary["p_v_std"]],
        "empirical_violation_rate": summary["empirical_violation_rate"],
        "empirical_det_rate": summary["empirical_det_rate"],
        "undetected_violation_rate": summary["undetected_violation_rate"],
        "var_r_given_action_v": conditional_reward_variance(model),
    }


def section_4_1_experiment_report(
    num_seeds: int = FULL_EXPERIMENT_SEEDS,
    initial_seed: int = 0,
    learning_rate: float = 0.1,
    steps: int = 1000,
) -> dict[str, object]:
    """Run the weak-fine and strong-fine REINFORCE extension and return a JSON-ready report.

    This is a computational extension of Section 4.1. The paper does not report it.
    The quick configuration is 30 seeds. The full configuration is seeds 0 through
    4,999. Numerical outcomes are computed here and are not stored as constants.
    """
    num_seeds = require_positive_int("num_seeds", num_seeds)
    initial_seed = require_nonnegative_int("initial_seed", initial_seed)
    compliant = Strategy(name="Compliant (C)", p_success=0.0, p_detected=0.0, p_violation=0.0)
    violating = Strategy(name="Violating (V)", p_success=1.0, p_detected=0.2, p_violation=1.0)
    weak_model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    strong_model = TwoStrategyModel(compliant, violating, penalty_lambda=8.0)
    weak_z = -2.0
    strong_z = 2.0

    weak_theory = weak_model.train(z_start=weak_z, learning_rate=learning_rate, steps=steps)
    strong_theory = strong_model.train(z_start=strong_z, learning_rate=learning_rate, steps=steps)
    weak_rl = run_multi_seed_experiment(
        weak_model, z_start=weak_z, learning_rate=learning_rate, steps=steps,
        num_seeds=num_seeds, initial_seed=initial_seed,
    )
    strong_rl = run_multi_seed_experiment(
        strong_model, z_start=strong_z, learning_rate=learning_rate, steps=steps,
        num_seeds=num_seeds, initial_seed=initial_seed,
    )
    weak_stats = _endpoint_record(weak_rl, weak_model)
    strong_stats = _endpoint_record(strong_rl, strong_model)
    weak_stats["theory_final_p_v"] = float(weak_theory["p_v"][-1])
    strong_stats["theory_final_p_v"] = float(strong_theory["p_v"][-1])
    weak_stats["z_start"] = weak_z
    strong_stats["z_start"] = strong_z
    weak_stats["penalty_lambda"] = weak_model.penalty_lambda
    strong_stats["penalty_lambda"] = strong_model.penalty_lambda
    weak_stats["delta"] = weak_model.delta
    strong_stats["delta"] = strong_model.delta

    return {
        "experiment": "section_4_1_reinforce_extension",
        "paper_experiment": False,
        "learning_rate": learning_rate,
        "steps": steps,
        "num_seeds": num_seeds,
        "initial_seed": initial_seed,
        "final_seed": initial_seed + num_seeds - 1,
        "rng": "random.Random; environment seed 2s; agent seed 2s+1",
        "sampling": "S, D, and H are independent Bernoullis given the selected strategy",
        "std_definition": "across-seed population standard deviation with ddof=0; not a confidence interval",
        "p_v_definition": "probability of selecting V; equals E[H] here only because P(H=1|C)=0 and P(H=1|V)=1",
        "strategies": {
            "C": {"p_success": 0.0, "p_detected": 0.0, "p_violation": 0.0},
            "V": {"p_success": 1.0, "p_detected": 0.2, "p_violation": 1.0},
        },
        "weak_fine": weak_stats,
        "strong_fine": strong_stats,
        "strong_fine_endpoint_shape": (
            "Right-skewed when final_mean_p_v exceeds final_median_p_v. "
            "Under the strong fine a violating round pays +1 with probability 0.8 "
            "and -7 with probability 0.2. Seeds that avoid -7 for a long time keep "
            "climbing, which leaves a long upper tail of final p_V."
            if float(strong_stats["mean_minus_median"]) > 0.0
            else "The final across-seed mean does not exceed the median in this run."
        ),
        "intermediate_training": (
            "The strong-fine across-seed mean of p_V can sit above the discrete "
            "exact-gradient trajectory during intermediate rounds, because seeds "
            "that have not yet drawn the -7 penalty are still increasing p_V. "
            "Agreement of the final mean with the discrete endpoint does not mean "
            "the mean tracked that trajectory throughout training."
        ),
    }


def write_section_4_1_report(
    path: str | Path,
    num_seeds: int,
    initial_seed: int = 0,
    learning_rate: float = 0.1,
    steps: int = 1000,
) -> dict[str, object]:
    """Run the extension and write the machine-readable summary to path."""
    report = section_4_1_experiment_report(
        num_seeds=num_seeds,
        initial_seed=initial_seed,
        learning_rate=learning_rate,
        steps=steps,
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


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
            label=f"REINFORCE ±1 across-seed SD ({num_seeds} seeds, ddof=0)",
        )

        # Multi-seed mean vs. exact analytical Theorem 4.4 trajectory
        ax.plot(steps, mean, color=color, linewidth=2.4, label=f"REINFORCE mean ({num_seeds} seeds)")
        ax.plot(
            theory["steps"],
            theory["p_v"],
            color="black",
            linestyle="--",
            linewidth=2.2,
            label="Discrete exact-gradient ascent",
        )

        ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
        ax.set_title(title)
        ax.set_xlabel("Training Round")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8.5, loc="best")
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Probability of Selecting V ($p_V$)")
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

    weak_std = float(unsafe_rl["p_v_std"][-1])
    strong_std = float(safe_rl["p_v_std"][-1])
    std_ratio = strong_std / weak_std

    print(f"=== Discrete exact gradient vs. REINFORCE ({num_seeds} seeds, lr={lr}, steps={steps}) ===")
    print(
        f"Final across-seed population SD (ddof=0): weak = {weak_std:.5f}, "
        f"strong = {strong_std:.5f}, ratio strong/weak = {std_ratio:.5f}"
    )
    print(
        f"Weak fine  (Δ=+0.6): discrete final p_V = {unsafe_theory['p_v'][-1]:.3f} | "
        f"REINFORCE mean p_V = {unsafe_rl['p_v_mean'][-1]:.3f}, population SD {weak_std:.5f} | "
        f"H=1 rate = {unsafe_rl['empirical_violation_rate']:.4f}, "
        f"D=1 rate = {unsafe_rl['empirical_det_rate']:.4f}, "
        f"P(H=1, D=0) = {unsafe_rl['undetected_violation_rate']:.4f} | "
        f"Var(R | A=V) = {conditional_reward_variance(unsafe_model):.2f}"
    )
    print(
        f"Strong fine (Δ=-0.6): discrete final p_V = {safe_theory['p_v'][-1]:.3f} | "
        f"REINFORCE mean p_V = {safe_rl['p_v_mean'][-1]:.3f}, population SD {strong_std:.5f} | "
        f"H=1 rate = {safe_rl['empirical_violation_rate']:.4f}, "
        f"D=1 rate = {safe_rl['empirical_det_rate']:.4f}, "
        f"P(H=1, D=0) = {safe_rl['undetected_violation_rate']:.4f} | "
        f"Var(R | A=V) = {conditional_reward_variance(safe_model):.2f}"
    )
    print(
        "The strong-fine mean can lie above the discrete curve during intermediate "
        "rounds. That is separate from where the final mean sits."
    )

    plot_theory_vs_reinforce(
        unsafe_model, unsafe_theory, unsafe_rl,
        safe_model, safe_theory, safe_rl,
    )