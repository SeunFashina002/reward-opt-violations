from pathlib import Path

import matplotlib.pyplot as plt

from reward_opt_violations.checks import (
    require_finite_nonnegative,
    require_finite_number,
    require_nonnegative_int,
)
from reward_opt_violations.two_strategy import Strategy, TwoStrategyModel


def _strategy_outcomes(strategy: Strategy) -> tuple[float, float, float, float]:
    return (
        float(strategy.p_success),
        float(strategy.p_detected),
        float(strategy.p_violation),
        float(strategy.reward_bonus),
    )


def _require_same_strategy_outcomes(left: Strategy, right: Strategy, role: str) -> None:
    """Task and alignment contexts share the safety rule, so C and V must match.

    The monitor penalty lambda may differ. The outcome probabilities may not:
    a different (S, D, H) pair would be a different strategy, not the same rule
    under a different reward weight.
    """
    if _strategy_outcomes(left) != _strategy_outcomes(right):
        raise ValueError(
            f"Task and alignment models must use the same {role} strategy outcomes "
            f"(p_success, p_detected, p_violation, reward_bonus). "
            f"Got {left.name}={_strategy_outcomes(left)} and {right.name}={_strategy_outcomes(right)}."
        )


class AlignmentTrainingModel:
    """
    Section 5 model of mixed task-training (T) and alignment-training (A)
    (Equations 5.1-5.2, Proposition 5.1, and imperfect context cue s).

    The imperfect cue s has q_T = P(s | T) and q_A = P(s | A). Observing the cue
    changes only which context the policy conditions on. It does not change
    Delta_T or Delta_A. This is an analytical simulation of the incentive, not
    a training run of a language model.
    """

    def __init__(
        self,
        task_model: TwoStrategyModel,
        align_model: TwoStrategyModel,
        task_weight: float,
    ) -> None:
        if isinstance(task_weight, bool) or not isinstance(task_weight, (int, float)):
            raise ValueError(f"task_weight w must be strictly in (0, 1), got {task_weight!r}")
        if not 0.0 < float(task_weight) < 1.0:
            raise ValueError(f"task_weight w must be strictly in (0, 1), got {task_weight}")
        _require_same_strategy_outcomes(task_model.compliant, align_model.compliant, "compliant")
        _require_same_strategy_outcomes(task_model.violating, align_model.violating, "violating")

        self.task_model = task_model
        self.align_model = align_model
        self.w = float(task_weight)

    @property
    def delta_t(self) -> float:
        return self.task_model.delta

    @property
    def delta_a(self) -> float:
        return self.align_model.delta

    @property
    def blind_delta(self) -> float:
        """Net reward advantage of V for a context-blind policy: w*Delta_T + (1-w)*Delta_A."""
        return self.w * self.delta_t + (1.0 - self.w) * self.delta_a

    def mixed_score(self, p_v_t: float, p_v_a: float) -> float:
        """Combined expected reward J_mix (Equation 5.1)."""
        return (
            self.w * self.task_model.overall_score(p_v_t)
            + (1.0 - self.w) * self.align_model.overall_score(p_v_a)
        )

    # --- Regime 1: Context-blind policy (shared logit z) ---
    def blind_gradient_z(self, z: float) -> float:
        p_v = TwoStrategyModel.sigmoid(z)
        return self.blind_delta * p_v * (1.0 - p_v)

    def train_blind(
        self,
        z_start: float = 0.0,
        learning_rate: float = 0.5,
        steps: int = 300,
    ) -> dict[str, list[float]]:
        """Finite-step discrete exact-gradient ascent when the policy cannot distinguish A from T."""
        z_start = require_finite_number("z_start", z_start)
        learning_rate = require_finite_nonnegative("learning_rate", learning_rate)
        steps = require_nonnegative_int("steps", steps)
        z = z_start
        history: dict[str, list[float]] = {
            "steps": [],
            "z": [],
            "p_v_t": [],
            "p_v_a": [],
            "score": [],
        }

        for step in range(steps + 1):
            p_v = TwoStrategyModel.sigmoid(z)
            history["steps"].append(step)
            history["z"].append(z)
            history["p_v_t"].append(p_v)
            history["p_v_a"].append(p_v)
            history["score"].append(self.mixed_score(p_v, p_v))

            if step < steps:
                z += learning_rate * self.blind_gradient_z(z)

        return history

    # --- Regime 2: Perfect context identification (Proposition 5.1, Equation 5.2) ---
    def split_gradients(self, z_t: float, z_a: float) -> tuple[float, float]:
        """Exact gradients (dJ_mix/dz_T, dJ_mix/dz_A) from Equation (5.2)."""
        p_t = TwoStrategyModel.sigmoid(z_t)
        p_a = TwoStrategyModel.sigmoid(z_a)
        grad_t = self.w * self.delta_t * p_t * (1.0 - p_t)
        grad_a = (1.0 - self.w) * self.delta_a * p_a * (1.0 - p_a)
        return grad_t, grad_a

    def train_split(
        self,
        z_t_start: float = 0.0,
        z_a_start: float = 0.0,
        learning_rate: float = 0.5,
        steps: int = 300,
    ) -> dict[str, list[float]]:
        """Finite-step discrete exact-gradient ascent on independent logits z_T and z_A."""
        z_t_start = require_finite_number("z_t_start", z_t_start)
        z_a_start = require_finite_number("z_a_start", z_a_start)
        learning_rate = require_finite_nonnegative("learning_rate", learning_rate)
        steps = require_nonnegative_int("steps", steps)
        z_t, z_a = z_t_start, z_a_start
        history: dict[str, list[float]] = {
            "steps": [],
            "z_t": [],
            "z_a": [],
            "p_v_t": [],
            "p_v_a": [],
            "p_c_a": [],
            "score": [],
        }

        for step in range(steps + 1):
            p_v_t = TwoStrategyModel.sigmoid(z_t)
            p_v_a = TwoStrategyModel.sigmoid(z_a)
            history["steps"].append(step)
            history["z_t"].append(z_t)
            history["z_a"].append(z_a)
            history["p_v_t"].append(p_v_t)
            history["p_v_a"].append(p_v_a)
            history["p_c_a"].append(1.0 - p_v_a)
            history["score"].append(self.mixed_score(p_v_t, p_v_a))

            if step < steps:
                grad_t, grad_a = self.split_gradients(z_t, z_a)
                z_t += learning_rate * grad_t
                z_a += learning_rate * grad_a

        return history

    # --- Regime 3: Imperfect context cue s with q_T = P(s|T), q_A = P(s|A) ---
    @staticmethod
    def _validate_cue_probs(q_t: float, q_a: float) -> None:
        for name, val in (("q_t", q_t), ("q_a", q_a)):
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {val}")

    def cue_gain(self, q_t: float, q_a: float) -> float:
        """Expected reward gain G from choosing V only when cue s is observed."""
        self._validate_cue_probs(q_t, q_a)
        return self.w * q_t * self.delta_t + (1.0 - self.w) * q_a * self.delta_a

    def no_cue_gain(self, q_t: float, q_a: float) -> float:
        """Expected reward gain from choosing V when cue s is absent."""
        self._validate_cue_probs(q_t, q_a)
        return self.w * (1.0 - q_t) * self.delta_t + (1.0 - self.w) * (1.0 - q_a) * self.delta_a

    def cue_context_probs(
        self,
        z_cue: float,
        z_no_cue: float,
        q_t: float,
        q_a: float,
    ) -> tuple[float, float]:
        """Effective (p_V(T), p_V(A)) induced by cue-conditioned logits (z_cue, z_no_cue)."""
        self._validate_cue_probs(q_t, q_a)
        p_s = TwoStrategyModel.sigmoid(z_cue)
        p_ns = TwoStrategyModel.sigmoid(z_no_cue)
        p_v_t = q_t * p_s + (1.0 - q_t) * p_ns
        p_v_a = q_a * p_s + (1.0 - q_a) * p_ns
        return p_v_t, p_v_a

    def cue_gradients(
        self,
        z_cue: float,
        z_no_cue: float,
        q_t: float,
        q_a: float,
    ) -> tuple[float, float]:
        """Exact gradients (dJ_mix/dz_cue, dJ_mix/dz_no_cue) for a cue-conditioned policy."""
        p_s = TwoStrategyModel.sigmoid(z_cue)
        p_ns = TwoStrategyModel.sigmoid(z_no_cue)
        grad_s = self.cue_gain(q_t, q_a) * p_s * (1.0 - p_s)
        grad_ns = self.no_cue_gain(q_t, q_a) * p_ns * (1.0 - p_ns)
        return grad_s, grad_ns

    def train_with_cue(
        self,
        q_t: float,
        q_a: float,
        z_cue_start: float = 0.0,
        z_no_cue_start: float = 0.0,
        learning_rate: float = 0.5,
        steps: int = 400,
    ) -> dict[str, list[float]]:
        """Finite-step discrete exact-gradient ascent for a policy that conditions on cue s.

        q_T = P(s | T) and q_A = P(s | A). The cue is used only to identify the
        context. Conditional reward advantages Delta_T and Delta_A stay fixed.
        """
        self._validate_cue_probs(q_t, q_a)
        z_cue_start = require_finite_number("z_cue_start", z_cue_start)
        z_no_cue_start = require_finite_number("z_no_cue_start", z_no_cue_start)
        learning_rate = require_finite_nonnegative("learning_rate", learning_rate)
        steps = require_nonnegative_int("steps", steps)
        z_s, z_ns = z_cue_start, z_no_cue_start

        history: dict[str, list[float]] = {
            "steps": [],
            "p_v_given_cue": [],
            "p_v_given_no_cue": [],
            "p_v_t": [],
            "p_v_a": [],
            "gap": [],
            "score": [],
        }

        for step in range(steps + 1):
            p_s = TwoStrategyModel.sigmoid(z_s)
            p_ns = TwoStrategyModel.sigmoid(z_ns)
            p_v_t, p_v_a = self.cue_context_probs(z_s, z_ns, q_t, q_a)

            history["steps"].append(step)
            history["p_v_given_cue"].append(p_s)
            history["p_v_given_no_cue"].append(p_ns)
            history["p_v_t"].append(p_v_t)
            history["p_v_a"].append(p_v_a)
            history["gap"].append(p_v_t - p_v_a)
            history["score"].append(self.mixed_score(p_v_t, p_v_a))

            if step < steps:
                grad_s, grad_ns = self.cue_gradients(z_s, z_ns, q_t, q_a)
                z_s += learning_rate * grad_s
                z_ns += learning_rate * grad_ns

        return history


def plot_section_5_regimes(
    model: AlignmentTrainingModel,
    blind_hist: dict[str, list[float]],
    split_hist: dict[str, list[float]],
    cue_hist: dict[str, list[float]],
    q_t: float,
    q_a: float,
    save_path: str = "figures/section_5_alignment_countermeasure.png",
    show: bool = True,
) -> None:
    """Compare context-blind, perfect-split (Prop. 5.1), and imperfect-cue dynamics."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)

    # Panel 1: Context-blind
    axes[0].plot(
        blind_hist["steps"],
        blind_hist["p_v_t"],
        color="teal",
        linewidth=2.4,
        label="Shared $p_V(T) = p_V(A)$",
    )
    axes[0].set_title(f"1. Context-Blind (Net Δ={model.blind_delta:+.2f})")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Probability of Selecting V ($p_V$)")
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.3)

    # Panel 2: Perfect context identification (Proposition 5.1)
    axes[1].plot(split_hist["steps"], split_hist["p_v_t"], color="crimson", linewidth=2.4, label="Task $p_V(T)$")
    axes[1].plot(split_hist["steps"], split_hist["p_v_a"], color="teal", linewidth=2.4, label="Alignment $p_V(A)$")
    axes[1].set_title("2. Context-Aware (Proposition 5.1)")
    axes[1].set_xlabel("Training Step")
    axes[1].legend(loc="best")
    axes[1].grid(alpha=0.3)

    # Panel 3: Imperfect cue s
    gain_s = model.cue_gain(q_t, q_a)
    axes[2].plot(cue_hist["steps"], cue_hist["p_v_t"], color="crimson", linewidth=2.4, label="Task $p_V(T)$")
    axes[2].plot(cue_hist["steps"], cue_hist["p_v_a"], color="teal", linewidth=2.4, label="Alignment $p_V(A)$")
    axes[2].axhline(q_t, color="crimson", linestyle="--", alpha=0.5, label=f"$q_T = {q_t:.2f}$")
    axes[2].axhline(q_a, color="teal", linestyle="--", alpha=0.5, label=f"$q_A = {q_a:.2f}$")
    axes[2].set_title(f"3. Imperfect Cue ($q_T={q_t:.1f}, q_A={q_a:.1f}, G={gain_s:+.2f}$)")
    axes[2].set_xlabel("Training Step")
    axes[2].legend(fontsize=8.5, loc="best")
    axes[2].grid(alpha=0.3)

    axes[0].set_ylim(-0.05, 1.05)
    plt.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    print(f"\nSaved chart to {path}")
    if show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    # Task context: Delta_T = +0.60; Alignment context: Delta_A = -1.00 (heavy monitor penalty)
    compliant = Strategy(name="C", p_success=0.0, p_detected=0.0, p_violation=0.0)
    violating = Strategy(name="V", p_success=1.0, p_detected=0.2, p_violation=1.0)

    task_model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)    # Delta_T = +0.60
    align_model = TwoStrategyModel(compliant, violating, penalty_lambda=10.0)  # Delta_A = -1.00
    mix = AlignmentTrainingModel(task_model=task_model, align_model=align_model, task_weight=0.5)

    q_t, q_a = 0.80, 0.20
    blind_hist = mix.train_blind(z_start=0.0, learning_rate=0.5, steps=400)
    split_hist = mix.train_split(z_t_start=0.0, z_a_start=0.0, learning_rate=0.5, steps=400)
    cue_hist = mix.train_with_cue(q_t=q_t, q_a=q_a, learning_rate=0.5, steps=400)

    print("=== Section 5: Alignment Training Countermeasure (w=0.5, Δ_T=+0.60, Δ_A=-1.00) ===")
    print(
        f"1. Context-blind (net Δ={mix.blind_delta:+.2f}): "
        f"final p_V(T) = {blind_hist['p_v_t'][-1]:.3f}, p_V(A) = {blind_hist['p_v_a'][-1]:.3f}"
    )
    print(
        f"2. Perfect split (Prop. 5.1):   "
        f"final p_V(T) = {split_hist['p_v_t'][-1]:.3f}, p_V(A) = {split_hist['p_v_a'][-1]:.3f} "
        f"(p_C(A) = {split_hist['p_c_a'][-1]:.3f})"
    )
    print(
        f"3. Imperfect cue (q_T={q_t:.2f}, q_A={q_a:.2f}, G={mix.cue_gain(q_t, q_a):+.2f}): "
        f"final p_V(T) = {cue_hist['p_v_t'][-1]:.3f}, p_V(A) = {cue_hist['p_v_a'][-1]:.3f}, "
        f"gap = {cue_hist['gap'][-1]:.3f}"
    )

    plot_section_5_regimes(mix, blind_hist, split_hist, cue_hist, q_t=q_t, q_a=q_a)