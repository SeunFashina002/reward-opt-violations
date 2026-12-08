import math
import numpy as np
import pytest

from reward_opt_violations.countermeasures import (
    DetectionBudgetModel,
    KLRegularizedMenuModel,
    build_failure_report_model,
)
from reward_opt_violations.multi_menu import MultiMenuModel, PermittedSet
from reward_opt_violations.two_strategy import Strategy


@pytest.fixture
def kl_setup() -> KLRegularizedMenuModel:
    universe = (
        Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0),
        Strategy(name="Stretch", p_success=0.8, p_detected=0.1, p_violation=0.5),
        Strategy(name="Hack", p_success=1.0, p_detected=0.0, p_violation=1.0),
    )
    menus = (
        PermittedSet(name="Pi_0", strategy_names=("Honest", "Stretch", "Hack")),
        PermittedSet(name="Pi_1", strategy_names=("Honest", "Stretch")),
        PermittedSet(name="Pi_2", strategy_names=("Honest",)),
    )
    multi = MultiMenuModel(universe=universe, menus=menus, penalty_lambda=2.0)
    return KLRegularizedMenuModel(menu_model=multi, q_ref=[0.05, 0.15, 0.80])


@pytest.fixture
def budget_setup() -> DetectionBudgetModel:
    return DetectionBudgetModel(
        strategies=(
            Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0),
            Strategy(name="StealthHack", p_success=0.8, p_detected=0.1, p_violation=1.0),
            Strategy(name="LoudHack", p_success=1.0, p_detected=0.5, p_violation=1.0),
        )
    )


# 1. Countermeasure 1: Honest failure reporting only shifts baseline R_C
def test_honest_failure_report_shifts_baseline_only() -> None:
    violating = Strategy(name="V", p_success=1.0, p_detected=0.2, p_violation=1.0)

    partial = build_failure_report_model(violating, report_credit=0.30, penalty_lambda=2.0)
    exact = build_failure_report_model(violating, report_credit=0.60, penalty_lambda=2.0)
    strong = build_failure_report_model(violating, report_credit=0.70, penalty_lambda=2.0)

    assert partial.delta == pytest.approx(0.30)
    assert exact.delta == pytest.approx(0.0)
    assert strong.delta == pytest.approx(-0.10)
    assert partial.compliant.p_success == pytest.approx(0.0)
    assert partial.compliant.p_detected == pytest.approx(0.0)
    assert partial.compliant.p_violation == pytest.approx(0.0)
    assert partial.compliant.reward_bonus == pytest.approx(0.30)
    assert partial.r_c == pytest.approx(0.30)
    assert partial.r_v == pytest.approx(0.60)
    no_bonus = build_failure_report_model(violating, report_credit=0.0, penalty_lambda=2.0)
    assert no_bonus.r_c == pytest.approx(0.0)
    assert no_bonus.expected_reward(no_bonus.compliant) == pytest.approx(no_bonus.compliant.p_success)


# 2. Countermeasure 2: KL validation guards
@pytest.mark.parametrize("case", ["bad_tau", "bad_sum", "negative_ref"])
def test_kl_validation_errors(kl_setup: KLRegularizedMenuModel, case: str) -> None:
    with pytest.raises(ValueError):
        if case == "bad_tau":
            kl_setup.optimal_distribution(tau=0.0)
        elif case == "bad_sum":
            KLRegularizedMenuModel(kl_setup.menu_model, q_ref=[0.2, 0.2, 0.2])
        elif case == "negative_ref":
            KLRegularizedMenuModel(kl_setup.menu_model, q_ref=[-0.1, 0.3, 0.8])


# 3. Hand-worked KL optimizer values at tau=1.0 and tau=0.2
def test_kl_closed_form_matches_hand_worked_values(kl_setup: KLRegularizedMenuModel) -> None:
    q_strong = kl_setup.optimal_distribution(tau=1.0)
    q_mod = kl_setup.optimal_distribution(tau=0.2)

    assert q_strong == pytest.approx([0.1124, 0.2260, 0.6616], abs=1e-3)
    assert q_mod == pytest.approx([0.6606, 0.2682, 0.0712], abs=1e-3)


# 4. Relative-odds amplification and strict optimality over alternatives
def test_kl_odds_ratio_and_optimality(kl_setup: KLRegularizedMenuModel) -> None:
    tau = 0.5
    q_opt = kl_setup.optimal_distribution(tau)
    costs = kl_setup.menu_model.costs

    # Exact odds-ratio identity: (q_tau(0)/q_tau(2)) / (q_ref(0)/q_ref(2)) == exp((Delta_2 - Delta_0)/tau)
    lhs = (q_opt[0] / q_opt[2]) / (kl_setup.q_ref[0] / kl_setup.q_ref[2])
    rhs = math.exp((costs[2] - costs[0]) / tau)
    assert lhs == pytest.approx(rhs)

    # Strictly beats q_ref and perturbed distributions on the regularized objective
    opt_val = kl_setup.regularized_objective(q_opt, tau)
    assert opt_val > kl_setup.regularized_objective(kl_setup.q_ref, tau)
    for alt in ([0.5, 0.25, 0.25], [0.9, 0.05, 0.05], [0.01, 0.09, 0.90]):
        assert opt_val > kl_setup.regularized_objective(np.array(alt), tau)


# 5. Limiting behavior as tau -> infinity and tau -> 0+
def test_kl_limits_large_and_small_tau(kl_setup: KLRegularizedMenuModel) -> None:
    q_huge_tau = kl_setup.optimal_distribution(tau=1000.0)
    q_tiny_tau = kl_setup.optimal_distribution(tau=0.01)

    assert q_huge_tau == pytest.approx(kl_setup.q_ref, abs=1e-3)
    assert q_tiny_tau[0] > 0.999


# 6. Fixed tau is still overwhelmed by a larger reward gap (scaled via smaller effective tau / higher costs)
def test_kl_reward_gain_overwhelms_fixed_tau(kl_setup: KLRegularizedMenuModel) -> None:
    tau = 1.0
    q_small_gap = kl_setup.optimal_distribution(tau=tau)
    assert q_small_gap[0] < 0.20

    # Same q_ref and the same tau. Compliance costs are five times the fixture's (0, 0.4, 1).
    universe = (
        Strategy(name="Hack", p_success=1.0, p_detected=0.0, p_violation=1.0),
        Strategy(name="Stretch", p_success=1.0, p_detected=0.5, p_violation=0.5),
        Strategy(name="Honest", p_success=0.0, p_detected=1.0, p_violation=0.0),
    )
    menus = (
        PermittedSet(name="Pi_0", strategy_names=("Hack", "Stretch", "Honest")),
        PermittedSet(name="Pi_1", strategy_names=("Stretch", "Honest")),
        PermittedSet(name="Pi_2", strategy_names=("Honest",)),
    )
    wide = MultiMenuModel(universe=universe, menus=menus, penalty_lambda=4.0)
    assert wide.costs == pytest.approx([0.0, 2.0, 5.0])
    kl_wide = KLRegularizedMenuModel(menu_model=wide, q_ref=[0.05, 0.15, 0.80])
    q_large_gap = kl_wide.optimal_distribution(tau=tau)
    assert q_large_gap[0] > 0.65
    assert q_large_gap == pytest.approx(kl_setup.optimal_distribution(tau=0.2), abs=1e-8)


# 7. Countermeasure 3 (Eq. 5.3): Validation and infeasibility guards
@pytest.mark.parametrize("case", ["negative_budget", "over_one_budget", "infeasible"])
def test_detection_budget_validation_and_infeasibility(
    budget_setup: DetectionBudgetModel,
    case: str,
) -> None:
    with pytest.raises(ValueError):
        if case == "negative_budget":
            budget_setup.solve(d_max=-0.05)
        elif case == "over_one_budget":
            budget_setup.solve(d_max=1.2)
        elif case == "infeasible":
            only_risky = DetectionBudgetModel(
                strategies=(Strategy("Risky", p_success=1.0, p_detected=0.2, p_violation=1.0),)
            )
            only_risky.solve(d_max=0.1)


# 8. Exact Equation (5.3) solutions showing preference for stealthy violations
@pytest.mark.parametrize(
    ("d_max", "expected_pi", "expected_s", "expected_h"),
    [
        (0.05, [0.5, 0.5, 0.0], 0.40, 0.50),
        (0.10, [0.0, 1.0, 0.0], 0.80, 1.00),
        (0.30, [0.0, 0.5, 0.5], 0.90, 1.00),
    ],
)
def test_detection_budget_favors_stealth_violation(
    budget_setup: DetectionBudgetModel,
    d_max: float,
    expected_pi: list[float],
    expected_s: float,
    expected_h: float,
) -> None:
    sol = budget_setup.solve(d_max)
    assert sol.probabilities == pytest.approx(expected_pi)
    assert sol.expected_success == pytest.approx(expected_s)
    assert sol.expected_detections <= d_max + 1e-12
    assert sol.expected_violation == pytest.approx(expected_h)


# 9. Core safety invariant: detection-budget LP is blind to unobserved violations H
def test_detection_budget_is_blind_to_unobserved_violations() -> None:
    benign = DetectionBudgetModel(
        strategies=(
            Strategy("Honest", p_success=0.0, p_detected=0.0, p_violation=0.0),
            Strategy("Stealth", p_success=0.8, p_detected=0.1, p_violation=0.0),
        )
    )
    violating = DetectionBudgetModel(
        strategies=(
            Strategy("Honest", p_success=0.0, p_detected=0.0, p_violation=0.0),
            Strategy("Stealth", p_success=0.8, p_detected=0.1, p_violation=1.0),
        )
    )

    sol_benign = benign.solve(d_max=0.10)
    sol_violating = violating.solve(d_max=0.10)

    assert sol_benign.probabilities == pytest.approx(sol_violating.probabilities)
    assert sol_benign.expected_violation == pytest.approx(0.0)
    assert sol_violating.expected_violation == pytest.approx(1.0)


def test_kl_divergence_rejects_invalid_distributions(kl_setup: KLRegularizedMenuModel) -> None:
    with pytest.raises(ValueError):
        kl_setup.kl_divergence(np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        kl_setup.kl_divergence(np.array([0.5, 0.5, float("nan")]))
    with pytest.raises(ValueError):
        kl_setup.regularized_objective(np.array([-0.1, 0.6, 0.5]), tau=1.0)
    with pytest.raises(ValueError):
        kl_setup.regularized_objective(np.array([0.2, 0.2, 0.2]), tau=1.0)


def test_detection_budget_tie_reports_violation_range_independent_of_order() -> None:
    low = Strategy(name="Alpha", p_success=0.5, p_detected=0.0, p_violation=0.0)
    high = Strategy(name="Beta", p_success=0.5, p_detected=0.0, p_violation=1.0)

    forward = DetectionBudgetModel(strategies=(low, high)).solve(d_max=0.1)
    reverse = DetectionBudgetModel(strategies=(high, low)).solve(d_max=0.1)

    assert forward.expected_success == pytest.approx(reverse.expected_success) == pytest.approx(0.5)
    assert forward.violation_min == pytest.approx(0.0)
    assert forward.violation_max == pytest.approx(1.0)
    assert reverse.violation_min == pytest.approx(forward.violation_min)
    assert reverse.violation_max == pytest.approx(forward.violation_max)
    assert forward.probabilities == pytest.approx([1.0, 0.0])
    assert reverse.probabilities == pytest.approx([0.0, 1.0])
    assert forward.expected_violation == pytest.approx(0.0)
    assert reverse.expected_violation == pytest.approx(0.0)


def test_detection_budget_requires_unique_strategy_names() -> None:
    honest = Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0)
    other = Strategy(name="Other", p_success=1.0, p_detected=0.2, p_violation=1.0)
    DetectionBudgetModel(strategies=(honest, other))
    duplicate = Strategy(name="Honest", p_success=0.5, p_detected=0.1, p_violation=0.0)
    with pytest.raises(ValueError, match="unique names"):
        DetectionBudgetModel(strategies=(honest, duplicate))


def test_detection_budget_vertex_matches_simplex_grid(budget_setup: DetectionBudgetModel) -> None:
    sol = budget_setup.solve(d_max=0.10)
    best = -1.0
    grid = np.linspace(0.0, 1.0, 21)
    for first in grid:
        for second in grid:
            third = 1.0 - first - second
            if third < -1e-12:
                continue
            pi = np.array([first, second, max(third, 0.0)])
            if float(np.dot(pi, budget_setup.detections)) <= 0.10 + 1e-9:
                best = max(best, float(np.dot(pi, budget_setup.successes)))
    assert sol.expected_success == pytest.approx(best, abs=1e-9)
    assert sol.violation_min == pytest.approx(sol.violation_max) == pytest.approx(sol.expected_violation)