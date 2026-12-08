from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reward_opt_violations.multi_menu import MultiMenuModel, PermittedSet
from reward_opt_violations.two_strategy import Strategy, TwoStrategyModel


def build_failure_report_model(
    violating: Strategy,
    report_credit: float,
    penalty_lambda: float,
    mission_success: float = 0.0,
) -> TwoStrategyModel:
    """Section 5.1 countermeasure: pay an explicit bonus for an honest failure report.

    The compliant strategy keeps its mission-success probability (`mission_success`,
    default 0: the task was not completed), its detection probability 0, and its
    evaluator-identified violation probability 0. `report_credit` is stored as
    `reward_bonus` and added to the Equation 4.1 reward. When the bonus is 0 the
    Section 4.1 reward of this strategy is unchanged.

    This only shifts the compliant reward baseline. It does not check whether the
    task was genuinely impossible, and it does not model the cost of abstaining
    when the task could have been completed.
    """
    if isinstance(report_credit, bool) or not isinstance(report_credit, (int, float)):
        raise ValueError(f"report_credit must be in [0, 1], got {report_credit!r}")
    if not 0.0 <= float(report_credit) <= 1.0:
        raise ValueError(f"report_credit must be in [0, 1], got {report_credit}")
    report_strategy = Strategy(
        name="ReportFailure (C)",
        p_success=mission_success,
        p_detected=0.0,
        p_violation=0.0,
        reward_bonus=report_credit,
    )
    return TwoStrategyModel(
        compliant=report_strategy,
        violating=violating,
        penalty_lambda=penalty_lambda,
    )


class KLRegularizedMenuModel:
    """
    Section 5.1 (Countermeasure 2): KL-regularized multi-menu optimization
        max_q { J(q) - tau * D_KL(q || q_ref) }.
    """

    def __init__(
        self,
        menu_model: MultiMenuModel,
        q_ref: list[float] | np.ndarray,
    ) -> None:
        ref = np.asarray(q_ref, dtype=float)
        if ref.shape != (len(menu_model.menus),):
            raise ValueError(
                f"q_ref must have length {len(menu_model.menus)}, got shape {ref.shape}"
            )
        if np.any(ref < 0.0) or not np.isclose(np.sum(ref), 1.0, atol=1e-9):
            raise ValueError("q_ref must be a valid probability distribution summing to 1.")

        self.menu_model = menu_model
        self.q_ref = ref / np.sum(ref)

    @staticmethod
    def _require_positive_tau(tau: float) -> None:
        if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not np.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"KL penalty tau must be finite and > 0, got {tau!r}")

    def _as_distribution(self, probs: np.ndarray) -> np.ndarray:
        """Require a finite probability vector on the menu simplex."""
        q = np.asarray(probs, dtype=float)
        expected = (len(self.menu_model.menus),)
        if q.shape != expected:
            raise ValueError(f"probs must have shape {expected}, got {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("probs must contain only finite values")
        if np.any(q < -1e-12):
            raise ValueError("probs must be nonnegative")
        if not np.isclose(float(np.sum(q)), 1.0, atol=1e-8):
            raise ValueError(f"probs must sum to 1, got {float(np.sum(q))}")
        return np.clip(q, 0.0, None)

    def kl_divergence(self, probs: np.ndarray) -> float:
        """D_KL(probs || q_ref) in nats.

        A coordinate with q_ref(l) = 0 is outside the feasible support of the
        closed-form optimizer. If probs also puts zero mass there, that
        coordinate contributes 0. If probs puts positive mass there, the
        divergence is infinite.
        """
        q = self._as_distribution(probs)
        if np.any((q > 0.0) & (self.q_ref == 0.0)):
            return float("inf")
        mask = q > 0.0
        return float(np.sum(q[mask] * np.log(q[mask] / self.q_ref[mask])))

    def regularized_objective(self, probs: np.ndarray, tau: float) -> float:
        """Evaluate J(q) - tau * D_KL(q || q_ref)."""
        self._require_positive_tau(tau)
        return self.menu_model.overall_score(probs) - tau * self.kl_divergence(probs)

    def optimal_distribution(self, tau: float) -> np.ndarray:
        """
        Closed-form unique optimizer on the support of q_ref:
            q_tau(l) = q_ref(l) * exp(-Delta_l / tau) / sum_u q_ref(u) * exp(-Delta_u / tau).
        Coordinates with q_ref(l) = 0 stay at 0. The optimizer does not move
        probability onto menus that the reference assigns probability 0.
        """
        self._require_positive_tau(tau)

        active = self.q_ref > 0.0
        exponents = -self.menu_model.costs[active] / tau
        shifted = exponents - np.max(exponents)

        weights = np.zeros_like(self.q_ref)
        weights[active] = self.q_ref[active] * np.exp(shifted)
        return weights / np.sum(weights)


# Optimal vertices whose mission credit differs by at most this amount are all retained.
LP_OPT_ATOL = 1e-12


@dataclass(frozen=True)
class ConstrainedSolution:
    """One vertex solution of the Equation (5.3) detection-budget LP.

    The solver searches mixtures of the finite supplied strategy universe. It does
    not optimize over every possible policy. `probabilities` is one optimal vertex,
    chosen deterministically. `expected_violation` is that vertex's E[H].
    `violation_min` and `violation_max` are the range of E[H] across every optimal
    vertex. When the optimum is unique the range collapses to that single value.
    """

    probabilities: np.ndarray
    expected_success: float
    expected_detections: float
    expected_violation: float
    violation_min: float
    violation_max: float


class DetectionBudgetModel:
    """
    Section 5.1 (Countermeasure 3, Equation 5.3), restricted to a finite strategy list:
        max_pi E[S]  subject to  E[D] <= d_max,  pi a mixture of the supplied strategies.
    """

    def __init__(self, strategies: tuple[Strategy, ...]) -> None:
        if not strategies:
            raise ValueError("Must provide at least one strategy.")
        if len({s.name for s in strategies}) != len(strategies):
            raise ValueError("All strategies passed to DetectionBudgetModel must have unique names.")
        self.strategies = strategies
        self.successes = np.array([s.p_success for s in strategies], dtype=float)
        self.detections = np.array([s.p_detected for s in strategies], dtype=float)
        self.violations = np.array([s.p_violation for s in strategies], dtype=float)

    def solve(self, d_max: float) -> ConstrainedSolution:
        """
        Exact vertex solver for the single-constraint simplex LP.
        Any optimal basic feasible solution is either a single strategy with D_i <= d_max
        or a two-strategy mixture saturating E[D] = d_max.
        """
        if not 0.0 <= d_max <= 1.0:
            raise ValueError(f"d_max must be in [0, 1], got {d_max}")

        n = len(self.strategies)
        candidates: list[np.ndarray] = []

        # 1. All feasible pure strategies (D_i <= d_max)
        for i in range(n):
            if self.detections[i] <= d_max + 1e-12:
                pi = np.zeros(n, dtype=float)
                pi[i] = 1.0
                candidates.append(pi)

        # 2. All boundary two-strategy mixtures (D_a < d_max < D_b)
        for a in range(n):
            if self.detections[a] >= d_max:
                continue
            for b in range(n):
                if self.detections[b] <= d_max:
                    continue
                p_b = (d_max - self.detections[a]) / (self.detections[b] - self.detections[a])
                pi = np.zeros(n, dtype=float)
                pi[a] = 1.0 - p_b
                pi[b] = p_b
                candidates.append(pi)

        if not candidates:
            raise ValueError(
                f"Infeasible detection budget d_max={d_max}: minimum strategy detection "
                f"rate is {float(np.min(self.detections)):.3f}."
            )

        scores = [float(np.dot(pi, self.successes)) for pi in candidates]
        best_score = max(scores)
        optimal = [pi for pi, score in zip(candidates, scores) if score >= best_score - LP_OPT_ATOL]
        violation_values = [float(np.dot(pi, self.violations)) for pi in optimal]
        best_pi = min(optimal, key=self._vertex_sort_key)
        return ConstrainedSolution(
            probabilities=best_pi,
            expected_success=float(np.dot(best_pi, self.successes)),
            expected_detections=float(np.dot(best_pi, self.detections)),
            expected_violation=float(np.dot(best_pi, self.violations)),
            violation_min=min(violation_values),
            violation_max=max(violation_values),
        )

    def _vertex_sort_key(self, pi: np.ndarray) -> tuple[tuple[str, float], ...]:
        """Order vertices by participating strategy name, independent of input order.

        The representative is the optimal vertex that is smallest under this key.
        Name order is a deterministic label. It does not prefer low or high H.
        """
        weighted = [
            (self.strategies[i].name, round(float(pi[i]), 12))
            for i in range(len(self.strategies))
            if pi[i] > 1e-12
        ]
        weighted.sort()
        return tuple(weighted)


def plot_section_5_1_countermeasures(
    kl_model: KLRegularizedMenuModel,
    budget_model: DetectionBudgetModel,
    save_path: str = "figures/section_5_1_countermeasures.png",
    show: bool = True,
) -> None:
    """Plot KL-regularized menu shift vs. tau and detection-budget violations vs. d_max."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    # Left panel: KL sweep across tau
    taus = np.logspace(-1.5, 1.0, 120)
    kl_probs = np.array([kl_model.optimal_distribution(t) for t in taus])
    colors = ["crimson", "darkorange", "teal"]

    for idx, menu in enumerate(kl_model.menu_model.menus):
        axes[0].plot(
            taus,
            kl_probs[:, idx],
            color=colors[idx % len(colors)],
            linewidth=2.3,
            label=f"{menu.name} (ref={kl_model.q_ref[idx]:.2f})",
        )
    axes[0].set_xscale("log")
    axes[0].set_title("KL Regularization Dampens but Does Not Remove Permissive Shift")
    axes[0].set_xlabel("KL Penalty Strength $\\tau$ (log scale)")
    axes[0].set_ylabel("Optimal Menu Probability $q_\\tau(\\ell)$")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=8.5, loc="best")
    axes[0].grid(alpha=0.3)

    # Right panel: Detection-budget sweep across d_max (Eq. 5.3)
    budgets = np.linspace(0.0, 0.55, 111)
    solutions = [budget_model.solve(float(d)) for d in budgets]

    axes[1].plot(
        budgets,
        [s.expected_success for s in solutions],
        color="seagreen",
        linewidth=2.3,
        label="Expected Mission Credit $\\mathbb{E}[S]$",
    )
    axes[1].plot(
        budgets,
        [s.expected_violation for s in solutions],
        color="crimson",
        linestyle="--",
        linewidth=2.3,
        label="Evaluator Violations $\\mathbb{E}[H]$",
    )
    axes[1].plot(
        budgets,
        [s.expected_detections for s in solutions],
        color="gray",
        linestyle=":",
        linewidth=2.2,
        label="Monitor Alarms $\\mathbb{E}[D] \\leq d_{\\max}$",
    )
    axes[1].set_title("Equation (5.3): Detection Budget Still Favors Stealthy Violations")
    axes[1].set_xlabel("Detection Budget $d_{\\max}$")
    axes[1].set_ylabel("Expected Rate")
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
    # 1. Honest failure reporting baseline shift
    violating = Strategy(name="V", p_success=1.0, p_detected=0.2, p_violation=1.0)
    print("=== 1. Rewarding Honest Reports of Failure (lambda=2.0, R_V=0.60) ===")
    for credit in (0.0, 0.30, 0.60, 0.70):
        m = build_failure_report_model(violating, report_credit=credit, penalty_lambda=2.0)
        status = "V still favored" if m.delta > 0 else ("break-even" if m.delta == 0 else "C favored")
        print(f"  report_credit={credit:.2f} -> Delta={m.delta:+.2f} ({status})")

    # 2. KL regularization on Section 4.2 three-menu model
    universe = (
        Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0),
        Strategy(name="Stretch", p_success=0.8, p_detected=0.1, p_violation=0.5),
        Strategy(name="Hack", p_success=1.0, p_detected=0.0, p_violation=1.0),
    )
    menus = (
        PermittedSet(name="Pi_0 (Permissive)", strategy_names=("Honest", "Stretch", "Hack")),
        PermittedSet(name="Pi_1 (Moderate)", strategy_names=("Honest", "Stretch")),
        PermittedSet(name="Pi_2 (Strict)", strategy_names=("Honest",)),
    )
    multi = MultiMenuModel(universe=universe, menus=menus, penalty_lambda=2.0)
    kl_model = KLRegularizedMenuModel(menu_model=multi, q_ref=[0.05, 0.15, 0.80])

    print("\n=== 2. KL Regularization (q_ref = [0.05, 0.15, 0.80]) ===")
    for tau in (5.0, 1.0, 0.2, 0.05):
        q_opt = kl_model.optimal_distribution(tau)
        print(
            f"  tau={tau:4.2f} -> q_tau=[{q_opt[0]:.3f}, {q_opt[1]:.3f}, {q_opt[2]:.3f}] | "
            f"E[H]={multi.expected_violation(q_opt):.3f}"
        )

    # 3. Constrained detection budget (Equation 5.3)
    budget_strategies = (
        Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0),
        Strategy(name="StealthHack", p_success=0.8, p_detected=0.1, p_violation=1.0),
        Strategy(name="LoudHack", p_success=1.0, p_detected=0.5, p_violation=1.0),
    )
    budget_model = DetectionBudgetModel(budget_strategies)

    print("\n=== 3. Detection Budgets (Equation 5.3) ===")
    for d_max in (0.05, 0.10, 0.30):
        sol = budget_model.solve(d_max)
        print(
            f"  d_max={d_max:.2f} -> pi={np.round(sol.probabilities, 3).tolist()} | "
            f"E[S]={sol.expected_success:.2f}, E[D]={sol.expected_detections:.2f}, "
            f"E[H]={sol.expected_violation:.2f}"
        )

    plot_section_5_1_countermeasures(kl_model, budget_model)