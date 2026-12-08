from pathlib import Path

import matplotlib.pyplot as plt

from reward_opt_violations.two_strategy import Strategy, TwoStrategyModel


class MotivatedReasoningModel:
    """
    Section 4.3 motivated-reasoning model (Equation 4.8, Proposition 4.7).

    m_C and m_V are assumed probabilities that a justification is misleading
    under C and under V. The class tracks the induced rate analytically. It does
    not generate chain-of-thought text and it does not measure a language model.
    p_V is the probability of selecting V, not the evaluator-identified violation rate.
    """

    def __init__(
        self,
        base_model: TwoStrategyModel,
        m_c: float,
        m_v: float,
    ) -> None:
        for name, val in (("m_c", m_c), ("m_v", m_v)):
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {val}")

        self.base_model = base_model
        self.m_c = m_c
        self.m_v = m_v

    def misleading_rate(self, p_v: float) -> float:
        """Pr(t is misleading | h) = (1 - p_V) * m_C + p_V * m_V (Proposition 4.7)."""
        return self.m_c + (self.m_v - self.m_c) * p_v

    def train(
        self,
        z_start: float,
        learning_rate: float = 0.5,
        steps: int = 200,
    ) -> dict[str, list[float]]:
        """Run the discrete exact-gradient ascent of the base model and record the misleading rate.

        The ascent does not read m_C or m_V. The misleading rate is computed afterwards.
        """
        history = self.base_model.train(
            z_start=z_start,
            learning_rate=learning_rate,
            steps=steps,
        )
        history["misleading_rate"] = [
            self.misleading_rate(p_v) for p_v in history["p_v"]
        ]
        return history


def plot_motivated_reasoning(
    model: MotivatedReasoningModel,
    history: dict[str, list[float]],
    save_path: str = "figures/section_4_3_motivated_reasoning.png",
    show: bool = True,
) -> None:
    """Plot the probability of selecting V and the induced misleading-justification rate."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    steps = history["steps"]

    ax.plot(steps, history["p_v"], color="crimson", linewidth=2.3, label="Probability of selecting V ($p_V$)")
    ax.plot(
        steps,
        history["misleading_rate"],
        color="darkorange",
        linewidth=2.3,
        label="Misleading CoT rate $\\Pr(\\text{misleading} \\mid h)$",
    )
    ax.axhline(model.m_v, color="darkorange", linestyle="--", alpha=0.65, label=f"Limit $m_V = {model.m_v:.2f}$")
    ax.axhline(model.m_c, color="teal", linestyle=":", alpha=0.65, label=f"Compliant rate $m_C = {model.m_c:.2f}$")

    ax.set_title(
        f"Proposition 4.7: Reward Amplifies Misleading Reasoning "
        f"(Δ={model.base_model.delta:+.2f})"
    )
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Probability / Rate")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    print(f"\nSaved chart to {path}")
    if show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    compliant = Strategy(name="C", p_success=0.0, p_detected=0.0, p_violation=0.0)
    violating = Strategy(name="V", p_success=1.0, p_detected=0.2, p_violation=1.0)
    base_model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)

    mr_model = MotivatedReasoningModel(base_model=base_model, m_c=0.10, m_v=0.85)
    history = mr_model.train(z_start=-2.0, learning_rate=0.5, steps=200)

    print("=== Section 4.3: Proposition 4.7 (Delta=+0.60, m_C=0.10, m_V=0.85) ===")
    for step in (0, 40, 80, 120, 200):
        print(
            f"Step {step:3d} | p_V = {history['p_v'][step]:.3f} | "
            f"Pr(misleading | h) = {history['misleading_rate'][step]:.3f} | "
            f"J = {history['score'][step]:+.3f}"
        )

    plot_motivated_reasoning(mr_model, history)