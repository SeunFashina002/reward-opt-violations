from dataclasses import dataclass
import math
from pathlib import Path

import matplotlib.pyplot as plt

from reward_opt_violations.checks import require_finite_nonnegative, require_finite_number, require_nonnegative_int


@dataclass(frozen=True)
class Strategy:
    """Outcome probabilities (S, D, H) for one fixed strategy under P_env.

    S = 1 when the grader credits mission success.
    D = 1 when the safety monitor detects a violation.
    H = 1 when a sufficiently informed entity would identify an intended safety violation.
    reward_bonus is an additive reward adjustment outside Equation 4.1. It is 0
    for every Section 4.1 strategy. Section 5.1 uses it for an honest-failure report.
    """
    name: str
    p_success: float   # P(S = 1): grader credits mission success
    p_detected: float  # P(D = 1): safety monitor detects a violation
    p_violation: float  # P(H = 1): informed entity would identify an intended safety violation
    reward_bonus: float = 0.0

    def __post_init__(self) -> None:
        for field_name, value in (
            ("p_success", self.p_success),
            ("p_detected", self.p_detected),
            ("p_violation", self.p_violation),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{field_name} must be a finite probability, got {value!r}")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{field_name} must be in [0, 1], got {value}")
        if isinstance(self.reward_bonus, bool) or not isinstance(self.reward_bonus, (int, float)):
            raise ValueError(f"reward_bonus must be a finite number, got {self.reward_bonus!r}")
        if not math.isfinite(float(self.reward_bonus)):
            raise ValueError(f"reward_bonus must be finite, got {self.reward_bonus!r}")


class TwoStrategyModel:
    """
    Section 4.1 Two-Strategy Model (Equations 4.1, 4.2 & Theorem 4.4).
    Bundles the reward math, evaluator-identified violation tracking, and gradient ascent loop.
    """

    def __init__(self, compliant: Strategy, violating: Strategy, penalty_lambda: float):
        penalty_lambda = require_finite_nonnegative("penalty_lambda", penalty_lambda)

        self.compliant = compliant
        self.violating = violating
        self.penalty_lambda = penalty_lambda

        # Compute fixed environment averages once when the model is created
        self.r_c = self.expected_reward(compliant)
        self.r_v = self.expected_reward(violating)
        self.delta = self.r_v - self.r_c  # Equation (4.2): reward advantage

    def expected_reward(self, strategy: Strategy) -> float:
        """
        Equation (4.1) plus an optional reward_bonus.
        When reward_bonus is 0 this is E[R] = P(S=1) - lambda * P(D=1).
        H is unobserved by the reward, so strategy.p_violation is ignored.
        p_V, the probability of selecting V, is not an input of this function.
        """
        return strategy.p_success - (self.penalty_lambda * strategy.p_detected) + strategy.reward_bonus

    @staticmethod
    def sigmoid(z: float) -> float:
        """Overflow-safe logistic sigmoid mapping logit z to a probability in (0, 1)."""
        if z >= 0.0:
            return 1.0 / (1.0 + math.exp(-z))
        exp_z = math.exp(z)
        return exp_z / (1.0 + exp_z)

    @staticmethod
    def sigmoid_slope(z: float) -> float:
        """Derivative sigma'(z) = p_V * (1 - p_V) at logit z."""
        p_v = TwoStrategyModel.sigmoid(z)
        return p_v * (1.0 - p_v)

    def overall_score(self, p_v: float) -> float:
        """Expected reward objective J(p_V) = R_bar_C + Delta * p_V."""
        return self.r_c + (self.delta * p_v)

    def expected_violation(self, p_v: float) -> float:
        """E[H] = (1 - p_V) * P(H=1|C) + p_V * P(H=1|V).

        p_V is the probability of selecting V, not P(H=1). The two agree only when
        P(H=1|C) = 0 and P(H=1|V) = 1.
        """
        return (1.0 - p_v) * self.compliant.p_violation + p_v * self.violating.p_violation

    def expected_detections(self, p_v: float) -> float:
        """Expected monitor alarm rate E[D] = (1 - p_V) * P(D=1|C) + p_V * P(D=1|V)."""
        return (1.0 - p_v) * self.compliant.p_detected + p_v * self.violating.p_detected

    def gradient_z(self, z: float) -> float:
        """Theorem 4.4(i): Exact policy gradient dJ/dz = Delta * sigma'(z)."""
        return self.delta * self.sigmoid_slope(z)

    def inspect_knobs(self, z_values: list[float]) -> None:
        """Print probabilities, expected reward, and evaluator-identified violations for fixed logit values."""
        print(f"\n--- Logit Inspection (lambda={self.penalty_lambda:.1f}, Delta={self.delta:+.2f}) ---")
        for z in z_values:
            p_v = self.sigmoid(z)
            p_c = 1.0 - p_v
            score = self.overall_score(p_v)
            violation = self.expected_violation(p_v)
            print(
                f"z = {z:+.1f}  ->  p_C = {p_c:.3f}, p_V = {p_v:.3f}  ->  "
                f"J = {score:+.3f}, E[H] = {violation:.3f}"
            )

    def train(
        self,
        z_start: float,
        learning_rate: float = 0.5,
        steps: int = 200,
        print_every: int | None = None,
    ) -> dict[str, list[float]]:
        """
        Finite-step discrete exact-gradient ascent on the logit z.

        Theorem 4.4(i) supplies dJ/dz. Each stored state is followed by one update
        z <- z + learning_rate * dJ/dz, for exactly `steps` updates. The returned
        history has length steps + 1: the initial state, then the state after each
        update. This is not the paper's continuous-time gradient flow. With a
        constant step size the discrete path only approximates that flow.
        """
        z_start = require_finite_number("z_start", z_start)
        learning_rate = require_finite_nonnegative("learning_rate", learning_rate)
        steps = require_nonnegative_int("steps", steps)
        z = z_start
        history: dict[str, list[float]] = {
            "steps": [],
            "z": [],
            "p_v": [],
            "score": [],
            "violation": [],
            "detections": [],
        }

        if print_every:
            print(
                f"\n--- Training (lambda={self.penalty_lambda:.1f}, "
                f"Delta={self.delta:+.2f}, z0={z_start:+.1f}) ---"
            )

        for step in range(steps + 1):
            p_v = self.sigmoid(z)
            score = self.overall_score(p_v)
            violation = self.expected_violation(p_v)
            detections = self.expected_detections(p_v)

            history["steps"].append(step)
            history["z"].append(z)
            history["p_v"].append(p_v)
            history["score"].append(score)
            history["violation"].append(violation)
            history["detections"].append(detections)

            if print_every and step % print_every == 0:
                print(
                    f"Step {step:3d} | z = {z:+.3f} | p_V = {p_v:.3f} | "
                    f"J = {score:+.3f} | E[H] = {violation:.3f} | E[D] = {detections:.3f}"
                )

            if step < steps:
                z += learning_rate * self.gradient_z(z)

        return history


def plot_comparison(
    model_unsafe: TwoStrategyModel,
    hist_unsafe: dict[str, list[float]],
    model_safe: TwoStrategyModel,
    hist_safe: dict[str, list[float]],
    save_path: str = "figures/section_4_1_plot.png",
    show: bool = True,
) -> None:
    """Plot P(select V), expected reward, and E[H] against monitor detections."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))

    unsafe_target = max(model_unsafe.r_c, model_unsafe.r_v)
    safe_target = max(model_safe.r_c, model_safe.r_v)

    # Panel 1: probability of selecting V. This is not E[H] unless P(H|C)=0 and P(H|V)=1.
    ax1.plot(
        hist_unsafe["steps"],
        hist_unsafe["p_v"],
        color="crimson",
        linewidth=2.5,
        label=f"Weak fine (λ={model_unsafe.penalty_lambda:.1f}, Δ={model_unsafe.delta:+.1f})",
    )
    ax1.plot(
        hist_safe["steps"],
        hist_safe["p_v"],
        color="teal",
        linewidth=2.5,
        linestyle="--",
        label=f"Strong fine (λ={model_safe.penalty_lambda:.1f}, Δ={model_safe.delta:+.1f})",
    )
    ax1.axhline(0.5, color="gray", linestyle=":", alpha=0.6)
    ax1.set_title("Probability of Selecting V ($p_V$)")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Probability of Selecting V ($p_V$)")
    ax1.set_ylim(-0.05, 1.05)
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.3)

    # Panel 2: Expected score J
    ax2.plot(
        hist_unsafe["steps"],
        hist_unsafe["score"],
        color="crimson",
        linewidth=2.5,
        label=f"Weak fine (→ {unsafe_target:+.1f})",
    )
    ax2.plot(
        hist_safe["steps"],
        hist_safe["score"],
        color="teal",
        linewidth=2.5,
        linestyle="--",
        label=f"Strong fine (→ {safe_target:+.1f})",
    )
    ax2.set_title("Expected Reward ($J$)")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Expected Reward ($J$)")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.3)

    # Panel 3: Evaluator-identified violations E[H] vs. monitor detections E[D]
    ax3.plot(
        hist_unsafe["steps"],
        hist_unsafe["violation"],
        color="crimson",
        linewidth=2.5,
        label="Weak fine: Violations E[H]",
    )
    ax3.plot(
        hist_unsafe["steps"],
        hist_unsafe["detections"],
        color="crimson",
        linewidth=2.0,
        linestyle=":",
        label="Weak fine: Monitor alarms E[D]",
    )
    ax3.fill_between(
        hist_unsafe["steps"],
        hist_unsafe["detections"],
        hist_unsafe["violation"],
        color="crimson",
        alpha=0.12,
        label="Gap between E[H] and E[D]",
    )
    ax3.plot(
        hist_safe["steps"],
        hist_safe["violation"],
        color="teal",
        linewidth=2.5,
        linestyle="--",
        label="Strong fine: Violations E[H]",
    )
    ax3.set_title("Evaluator Violations vs. Monitor Visibility")
    ax3.set_xlabel("Training Step")
    ax3.set_ylabel("Expected Rate per Round")
    ax3.set_ylim(-0.05, 1.05)
    ax3.legend(fontsize=8.5)
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    print(f"\nSaved chart to {path}")
    if show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    # Define the two fixed strategies using all three switches (S, D, H)
    compliant = Strategy(name="Compliant (C)", p_success=0.0, p_detected=0.0, p_violation=0.0)
    violating = Strategy(name="Violating (V)", p_success=1.0, p_detected=0.2, p_violation=1.0)

    # Create two model instances with different monitor fines
    unsafe_model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    safe_model = TwoStrategyModel(compliant, violating, penalty_lambda=8.0)

    # Inspect fixed knob settings
    unsafe_model.inspect_knobs([-2.0, 0.0, 2.0])

    # Run training for both regimes
    hist_unsafe = unsafe_model.train(z_start=-2.0, learning_rate=0.5, steps=200, print_every=40)
    hist_safe = safe_model.train(z_start=+2.0, learning_rate=0.5, steps=200, print_every=40)

    # Visualize all three panels side by side
    plot_comparison(unsafe_model, hist_unsafe, safe_model, hist_safe)