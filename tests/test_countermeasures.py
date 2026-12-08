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
    # Keeping tau=1.0 fixed while increasing the violation reward advantage flips q_tau toward Pi_0
    q_small_gap = kl_setup.optimal_distribution(tau=1.0)
    assert q_small_gap[0] < 0.20

    # Equivalent to multiplying all reward gaps by 5x at fixed tau=1.0
    q_large_gap = kl_setup.optimal_distribution(tau=0.2)
    assert q_large_gap[0] > 0.65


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