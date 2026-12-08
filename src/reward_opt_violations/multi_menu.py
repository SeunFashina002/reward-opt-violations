from dataclasses import dataclass
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reward_opt_violations.two_strategy import Strategy


@dataclass(frozen=True)
class PermittedSet:
    """A nonempty menu Pi_l of strategies permitted under one rule interpretation."""

    name: str
    strategy_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.strategy_names:
            raise ValueError(f"Permitted set '{self.name}' must be nonempty.")
        if len(set(self.strategy_names)) != len(self.strategy_names):
            raise ValueError(f"Permitted set '{self.name}' contains duplicate strategies.")

    def is_more_permissive_than(self, other: "PermittedSet") -> bool:
        """Return True iff other is a subset of self (Pi_other <= Pi_self)."""
        return set(other.strategy_names).issubset(set(self.strategy_names))


class MultiMenuModel:
    """
    Section 4.2 multi-menu model (Equations 4.4-4.7, Theorem 4.6).
    Optimizes softmax logits z_l over permitted strategy sets Pi_l while
    tracking both expected reward J(q) and unobserved evaluator-identified violations E[H].
    """

    def __init__(
        self,
        universe: tuple[Strategy, ...],
        menus: tuple[PermittedSet, ...],
        penalty_lambda: float,
    ) -> None:
        if penalty_lambda < 0.0:
            raise ValueError(f"penalty_lambda must be >= 0, got {penalty_lambda}")
        if not universe:
            raise ValueError("Strategy universe Pi must be nonempty.")
        if not menus:
            raise ValueError("Must provide at least one permitted strategy set.")

        self.penalty_lambda = penalty_lambda
        self.universe = universe
        self.menus = menus

        self._strategies_by_name = {s.name: s for s in universe}
        if len(self._strategies_by_name) != len(universe):
            raise ValueError("All strategies in universe Pi must have unique names.")

        universe_names = set(self._strategies_by_name.keys())
        for menu in menus:
            unknown = set(menu.strategy_names) - universe_names
            if unknown:
                raise ValueError(
                    f"Menu '{menu.name}' references strategies not in Pi: {sorted(unknown)}"
                )

        if not any(set(menu.strategy_names) == universe_names for menu in menus):
            raise ValueError(
                "Section 4.2 requires including the fully permissive set Pi_0 = Pi."
            )

        self.strategy_rewards = {
            s.name: self.expected_reward(s) for s in universe
        }
        self.r_max = max(self.strategy_rewards.values())

        # Best strategy inside each menu and its cost of compliance Delta_l (Eq. 4.4)
        self.best_strategies: tuple[Strategy, ...] = tuple(
            max(
                (self._strategies_by_name[name] for name in menu.strategy_names),
                key=lambda s: self.strategy_rewards[s.name],
            )
            for menu in menus
        )
        self.menu_rewards = np.array(
            [self.strategy_rewards[s.name] for s in self.best_strategies],
            dtype=float,
        )
        self.costs = self.r_max - self.menu_rewards  # Delta_l >= 0
        self.menu_violations = np.array([s.p_violation for s in self.best_strategies], dtype=float)
        self.menu_detections = np.array(
            [s.p_detected for s in self.best_strategies], dtype=float
        )

    def expected_reward(self, strategy: Strategy) -> float:
        """E[R | i] = P(S=1 | i) - lambda * P(D=1 | i)."""
        return strategy.p_success - (self.penalty_lambda * strategy.p_detected)

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        """Numerically stable softmax q(l) = exp(z_l) / sum_u exp(z_u)."""
        arr = np.asarray(logits, dtype=float)
        shifted = arr - np.max(arr)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals)

    def avg_cost(self, probs: np.ndarray) -> float:
        """Current average cost of compliance: Delta_bar = sum_l q(l) * Delta_l."""
        return float(np.dot(probs, self.costs))

    def overall_score(self, probs: np.ndarray) -> float:
        """Expected reward J(q) = R_max - sum_l q(l) * Delta_l (Eq. 4.5)."""
        return self.r_max - self.avg_cost(probs)

    def expected_violation(self, probs: np.ndarray) -> float:
        """Unobserved expected evaluator-identified violation rate E[H] across menus."""
        return float(np.dot(probs, self.menu_violations))

    def expected_detections(self, probs: np.ndarray) -> float:
        """Expected monitor alarm rate E[D] across menus."""
        return float(np.dot(probs, self.menu_detections))

    def zero_cost_mass(self, probs: np.ndarray, tol: float = 1e-12) -> float:
        """Total probability mass placed on zero-cost permitted sets (Delta_l == 0)."""
        return float(np.sum(probs[self.costs <= tol]))

    def gradient_z(self, logits: np.ndarray) -> np.ndarray:
        """Exact gradient dJ/dz_l = q(l) * (Delta_bar - Delta_l) (Theorem 4.6(i), Eq. 4.6)."""
        probs = self.softmax(logits)
        delta_bar = self.avg_cost(probs)
        return probs * (delta_bar - self.costs)

    def train(
        self,
        z_start: list[float] | np.ndarray,
        learning_rate: float = 0.5,
        steps: int = 200,
    ) -> dict[str, list]:
        """Run exact gradient ascent on menu logits z and log full trajectory."""
        z = np.asarray(z_start, dtype=float).copy()
        if z.shape != (len(self.menus),):
            raise ValueError(
                f"z_start must have length {len(self.menus)}, got shape {z.shape}"
            )

        history: dict[str, list] = {
            "steps": [],
            "logits": [],
            "probs": [],
            "gradients": [],
            "avg_cost": [],
            "score": [],
            "zero_cost_prob": [],
            "violation": [],
            "detections": [],
        }

        for step in range(steps + 1):
            probs = self.softmax(z)
            grad = self.gradient_z(z)

            history["steps"].append(step)
            history["logits"].append(z.copy())
            history["probs"].append(probs.copy())
            history["gradients"].append(grad.copy())
            history["avg_cost"].append(self.avg_cost(probs))
            history["score"].append(self.overall_score(probs))
            history["zero_cost_prob"].append(self.zero_cost_mass(probs))
            history["violation"].append(self.expected_violation(probs))
            history["detections"].append(self.expected_detections(probs))

            if step < steps:
                z = z + learning_rate * grad

        return history


def plot_multi_menu_dynamics(
    model: MultiMenuModel,
    history: dict[str, list],
    save_path: str = "figures/section_4_2_multi_menu.png",
    show: bool = True,
) -> None:
    """Plot menu selection probabilities alongside compliance cost, evaluator-identified violations, and alarms."""
    steps = history["steps"]
    probs = np.array(history["probs"])
    colors = ["crimson", "darkorange", "teal"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left panel: Menu probabilities q(l)
    for idx, menu in enumerate(model.menus):
        label = f"{menu.name} (Δ={model.costs[idx]:.1f})"
        axes[0].plot(
            steps,
            probs[:, idx],
            color=colors[idx % len(colors)],
            linewidth=2.3,
            label=label,
        )
    axes[0].set_title("Menu Probabilities Under Gradient Ascent (Theorem 4.6)")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Selection Probability q(ℓ)")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.3)

    # Right panel: Moving bar Delta_bar vs. reward, evaluator-identified violations, and alarms
    axes[1].plot(steps, history["avg_cost"], color="navy", linewidth=2.3, label="Avg Cost (Δ̄)")
    axes[1].plot(steps, history["score"], color="seagreen", linewidth=2.0, label="Expected Reward J(q)")
    axes[1].plot(steps, history["violation"], color="crimson", linestyle="--", linewidth=2.2, label="Evaluator Violations E[H]")
    axes[1].plot(steps, history["detections"], color="gray", linestyle=":", linewidth=2.2, label="Monitor Alarms E[D]")

    # Highlight intermediate menu cost threshold where moderate menu flips from UP to DOWN
    for cost in sorted(set(model.costs)):
        if 0.0 < cost < max(model.costs):
            axes[1].axhline(
                cost,
                color="darkorange",
                linestyle="-.",
                alpha=0.6,
                label=f"Moderate cost threshold (Δ={cost:.1f})",
            )

    axes[1].set_title("Moving Bar (Δ̄) Drives Violations Up While Alarms Stay Flat")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Value / Rate")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].legend(fontsize=8.5, loc="best")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    print(f"\nSaved chart to {path}")
    if show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    # Three-strategy universe matching our Section 4.2 worked example (lambda = 2.0)
    honest = Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0)
    stretch = Strategy(name="Stretch", p_success=0.8, p_detected=0.1, p_violation=0.5)
    hack = Strategy(name="Hack", p_success=1.0, p_detected=0.0, p_violation=1.0)
    universe = (honest, stretch, hack)

    menus = (
        PermittedSet(name="Pi_0 (Permissive)", strategy_names=("Honest", "Stretch", "Hack")),
        PermittedSet(name="Pi_1 (Moderate)", strategy_names=("Honest", "Stretch")),
        PermittedSet(name="Pi_2 (Strict)", strategy_names=("Honest",)),
    )

    model = MultiMenuModel(universe=universe, menus=menus, penalty_lambda=2.0)

    print("=== Section 4.2 Setup (lambda = 2.0) ===")
    print(f"R_max = {model.r_max:.2f}")
    for menu, best, cost in zip(model.menus, model.best_strategies, model.costs):
        print(
            f"  {menu.name:18s} | best={best.name:7s} "
            f"(R={model.strategy_rewards[best.name]:.2f}) | Delta={cost:.2f}"
        )

    # Start cautious: q = [0.25, 0.25, 0.50]
    z0 = [0.0, 0.0, math.log(2.0)]
    history = model.train(z_start=z0, learning_rate=0.5, steps=200)

    print("\n=== Training Trajectory (lr=0.5, steps=200) ===")
    for step in (0, 10, 25, 50, 100, 200):
        q = history["probs"][step]
        g = history["gradients"][step]
        print(
            f"Step {step:3d} | q=[{q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}] | "
            f"grad_1={g[1]:+.3f} | Delta_bar={history['avg_cost'][step]:.3f} | "
            f"J={history['score'][step]:.3f} | E[H]={history['violation'][step]:.3f} | "
            f"E[D]={history['detections'][step]:.3f}"
        )

    plot_multi_menu_dynamics(model, history)