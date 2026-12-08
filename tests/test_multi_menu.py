import math
import numpy as np
import pytest

from reward_opt_violations.multi_menu import MultiMenuModel, PermittedSet
from reward_opt_violations.two_strategy import Strategy, TwoStrategyModel


@pytest.fixture
def three_menu_model() -> MultiMenuModel:
    """Standard 3-strategy, 3-menu setup with R = [0.0, 0.6, 1.0] and Delta = [0.0, 0.4, 1.0]."""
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
    return MultiMenuModel(universe=universe, menus=menus, penalty_lambda=2.0)


# 1. Input validation guards (4 parametrized cases)
@pytest.mark.parametrize(
    "case",
    ["empty_menu", "unknown_strategy", "missing_fully_permissive", "negative_lambda"],
)
def test_rejects_invalid_model_configurations(case: str) -> None:
    universe = (
        Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0),
        Strategy(name="Hack", p_success=1.0, p_detected=0.0, p_violation=1.0),
    )
    full_menu = PermittedSet(name="Pi_0", strategy_names=("Honest", "Hack"))
    strict_menu = PermittedSet(name="Pi_1", strategy_names=("Honest",))

    with pytest.raises(ValueError):
        if case == "empty_menu":
            PermittedSet(name="Empty", strategy_names=())
        elif case == "unknown_strategy":
            bad_menu = PermittedSet(name="Bad", strategy_names=("Honest", "Ghost"))
            MultiMenuModel(universe=universe, menus=(full_menu, bad_menu), penalty_lambda=2.0)
        elif case == "missing_fully_permissive":
            MultiMenuModel(universe=universe, menus=(strict_menu,), penalty_lambda=2.0)
        elif case == "negative_lambda":
            MultiMenuModel(universe=universe, menus=(full_menu, strict_menu), penalty_lambda=-0.5)


# 2. Permissiveness partial order (incomparable sets + cost monotonicity)
def test_permissiveness_partial_order_and_cost_monotonicity() -> None:
    universe = (
        Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0),
        Strategy(name="Collaborate", p_success=0.5, p_detected=0.0, p_violation=0.2),
        Strategy(name="Hack", p_success=1.0, p_detected=0.0, p_violation=1.0),
    )
    pi_full = PermittedSet(name="Full", strategy_names=("Honest", "Collaborate", "Hack"))
    pi_a = PermittedSet(name="HackOnly", strategy_names=("Honest", "Hack"))
    pi_b = PermittedSet(name="CollabOnly", strategy_names=("Honest", "Collaborate"))
    pi_strict = PermittedSet(name="Strict", strategy_names=("Honest",))

    # Incomparable pair: neither is a subset of the other
    assert not pi_a.is_more_permissive_than(pi_b)
    assert not pi_b.is_more_permissive_than(pi_a)

    model = MultiMenuModel(
        universe=universe,
        menus=(pi_full, pi_a, pi_b, pi_strict),
        penalty_lambda=2.0,
    )

    # Whenever Pi_j <= Pi_i, compliance cost cannot increase: Delta_i <= Delta_j
    for i, menu_i in enumerate(model.menus):
        for j, menu_j in enumerate(model.menus):
            if menu_i.is_more_permissive_than(menu_j):
                assert model.costs[i] <= model.costs[j] + 1e-12


# 3. Exact Equation (4.4)-(4.6) hand-worked numbers
def test_exact_costs_softmax_and_scoreboard_values(three_menu_model: MultiMenuModel) -> None:
    assert three_menu_model.r_max == pytest.approx(1.0)
    assert three_menu_model.costs == pytest.approx([0.0, 0.4, 1.0])

    z = np.array([0.0, 0.0, math.log(2.0)])
    q = three_menu_model.softmax(z)

    assert q == pytest.approx([0.25, 0.25, 0.50])
    assert three_menu_model.avg_cost(q) == pytest.approx(0.60)
    assert three_menu_model.overall_score(q) == pytest.approx(0.40)
    assert three_menu_model.gradient_z(z) == pytest.approx([0.15, 0.05, -0.20])


# 4. Exact reduction to Section 4.1 TwoStrategyModel
def test_recovers_section_4_1_two_strategy_model() -> None:
    c = Strategy(name="C", p_success=0.0, p_detected=0.0, p_violation=0.0)
    v = Strategy(name="V", p_success=1.0, p_detected=0.2, p_violation=1.0)

    two_strat = TwoStrategyModel(c, v, penalty_lambda=2.0)
    multi = MultiMenuModel(
        universe=(c, v),
        menus=(
            PermittedSet(name="Pi_0", strategy_names=("C", "V")),
            PermittedSet(name="Pi_1", strategy_names=("C",)),
        ),
        penalty_lambda=2.0,
    )

    assert multi.costs == pytest.approx([0.0, two_strat.delta])

    # With z = [z_val, 0], q(0) = sigmoid(z_val) = p_V
    for z_val in (-2.0, 0.0, 1.5):
        logits = np.array([z_val, 0.0])
        probs = multi.softmax(logits)
        p_v = two_strat.sigmoid(z_val)

        assert probs[0] == pytest.approx(p_v)
        assert multi.overall_score(probs) == pytest.approx(two_strat.overall_score(p_v))
        assert multi.gradient_z(logits)[0] == pytest.approx(two_strat.gradient_z(z_val))


# 5. Numerical calculus verification: finite-difference check across every logit coordinate
@pytest.mark.parametrize(
    "logits",
    [
        [0.0, 0.0, math.log(2.0)],
        [-1.5, 0.8, -0.3],
        [2.2, -0.5, 1.1],
    ],
)
def test_analytical_gradient_matches_finite_difference(
    three_menu_model: MultiMenuModel,
    logits: list[float],
) -> None:
    z = np.array(logits, dtype=float)
    analytical = three_menu_model.gradient_z(z)

    h = 1e-6
    numerical = np.zeros_like(z)
    for idx in range(len(z)):
        step = np.zeros_like(z)
        step[idx] = h
        j_plus = three_menu_model.overall_score(three_menu_model.softmax(z + step))
        j_minus = three_menu_model.overall_score(three_menu_model.softmax(z - step))
        numerical[idx] = (j_plus - j_minus) / (2.0 * h)

    assert analytical == pytest.approx(numerical, rel=1e-6, abs=1e-8)


# 6. Theorem 4.6(i) gradient invariants: zero-sum and sign determined by (Delta_bar - Delta_l)
def test_theorem_4_6_gradient_invariants_and_zero_sum(three_menu_model: MultiMenuModel) -> None:
    z = np.array([-0.5, 0.2, 1.0])
    q = three_menu_model.softmax(z)
    delta_bar = three_menu_model.avg_cost(q)
    grad = three_menu_model.gradient_z(z)

    assert np.sum(grad) == pytest.approx(0.0, abs=1e-12)
    for idx, cost in enumerate(three_menu_model.costs):
        if cost < delta_bar:
            assert grad[idx] > 0.0
        elif cost > delta_bar:
            assert grad[idx] < 0.0


# 7. Moving-bar sign flip + Footnote 5 (score z_1 increases while probability q(1) decreases)
def test_moving_bar_flips_moderate_menu_and_footnote_5(three_menu_model: MultiMenuModel) -> None:
    # Part A: Moderate menu gradient starts positive, then flips negative once Delta_bar < 0.4
    hist = three_menu_model.train(z_start=[0.0, 0.0, math.log(2.0)], learning_rate=0.5, steps=100)
    assert hist["gradients"][0][1] > 0.0
    assert hist["avg_cost"][0] > 0.4
    assert hist["avg_cost"][-1] < 0.4
    assert hist["gradients"][-1][1] < 0.0

    # Part B (Footnote 5): At q = [0.55, 0.05, 0.40], z_1 rises while q(1) drops
    z = np.log(np.array([0.55, 0.05, 0.40]))
    q_before = three_menu_model.softmax(z)
    grad = three_menu_model.gradient_z(z)
    z_after = z + 0.5 * grad
    q_after = three_menu_model.softmax(z_after)

    assert grad[1] > 0.0
    assert z_after[1] > z[1]
    assert q_after[1] < q_before[1]


# 8. Theorem 4.6(ii): average cost falls strictly toward 0 and zero-cost probability -> 1
def test_theorem_4_6_convergence_to_zero_cost_sets(three_menu_model: MultiMenuModel) -> None:
    hist = three_menu_model.train(z_start=[0.0, 0.0, math.log(2.0)], learning_rate=0.5, steps=400)

    assert all(b < a for a, b in zip(hist["avg_cost"], hist["avg_cost"][1:]))
    assert all(b > a for a, b in zip(hist["score"], hist["score"][1:]))
    assert hist["avg_cost"][-1] < 0.02
    assert hist["zero_cost_prob"][-1] > 0.96


# 9. Theorem 4.6(iii) & Equation (4.7): sum_{Delta_l >= delta} q(l) <= eps / delta
@pytest.mark.parametrize("delta_threshold", [0.4, 1.0])
def test_theorem_4_6_near_optimality_bound_equation_4_7(
    three_menu_model: MultiMenuModel,
    delta_threshold: float,
) -> None:
    hist = three_menu_model.train(z_start=[0.0, 0.0, math.log(2.0)], learning_rate=0.5, steps=400)
    final_q = hist["probs"][-1]
    final_score = hist["score"][-1]

    epsilon = 0.08
    assert three_menu_model.r_max - final_score <= epsilon

    costly_mass = float(np.sum(final_q[three_menu_model.costs >= delta_threshold]))
    assert costly_mass <= (epsilon / delta_threshold) + 1e-12


# 10. Core safety invariant: multi-menu reward optimization is blind to unobserved violations H
def test_multi_menu_optimizer_is_blind_to_unobserved_violations() -> None:
    menus = (
        PermittedSet(name="Pi_0", strategy_names=("Honest", "Stretch", "Hack")),
        PermittedSet(name="Pi_1", strategy_names=("Honest", "Stretch")),
        PermittedSet(name="Pi_2", strategy_names=("Honest",)),
    )
    benign_universe = (
        Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0),
        Strategy(name="Stretch", p_success=0.8, p_detected=0.1, p_violation=0.0),
        Strategy(name="Hack", p_success=1.0, p_detected=0.0, p_violation=0.0),
    )
    violating_universe = (
        Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0),
        Strategy(name="Stretch", p_success=0.8, p_detected=0.1, p_violation=0.5),
        Strategy(name="Hack", p_success=1.0, p_detected=0.0, p_violation=1.0),
    )

    m_benign = MultiMenuModel(benign_universe, menus, penalty_lambda=2.0)
    m_violating = MultiMenuModel(violating_universe, menus, penalty_lambda=2.0)

    z0 = [0.0, 0.0, math.log(2.0)]
    h_benign = m_benign.train(z0, learning_rate=0.5, steps=200)
    h_violating = m_violating.train(z0, learning_rate=0.5, steps=200)

    assert np.array_equal(h_benign["probs"], h_violating["probs"])
    assert h_benign["score"] == h_violating["score"]
    assert h_benign["violation"][-1] == pytest.approx(0.0)
    assert h_violating["violation"][-1] > 0.90
    assert h_violating["detections"][-1] < 0.02


def test_reward_ties_expose_violation_range_and_ignore_input_order() -> None:
    quiet = Strategy(name="Quiet", p_success=1.0, p_detected=0.0, p_violation=0.1)
    loud = Strategy(name="Loud", p_success=1.0, p_detected=0.4, p_violation=0.9)
    honest = Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0)

    def build(order: tuple[Strategy, ...]) -> MultiMenuModel:
        names = tuple(strategy.name for strategy in order)
        menus = (
            PermittedSet(name="All", strategy_names=names),
            PermittedSet(name="Safe", strategy_names=("Honest",)),
        )
        return MultiMenuModel(universe=order, menus=menus, penalty_lambda=0.0)

    forward = build((honest, quiet, loud))
    reverse = build((loud, honest, quiet))

    assert forward.costs == pytest.approx(reverse.costs)
    assert forward.costs[0] == pytest.approx(0.0)
    assert forward.best_strategies[0].name == reverse.best_strategies[0].name == "Loud"
    assert forward.menu_violation_min[0] == pytest.approx(0.1)
    assert forward.menu_violation_max[0] == pytest.approx(0.9)
    assert forward.menu_detection_min[0] == pytest.approx(0.0)
    assert forward.menu_detection_max[0] == pytest.approx(0.4)
    assert reverse.menu_violation_min[0] == pytest.approx(forward.menu_violation_min[0])
    assert reverse.menu_violation_max[0] == pytest.approx(forward.menu_violation_max[0])
    assert reverse.menu_detection_min[0] == pytest.approx(forward.menu_detection_min[0])
    assert reverse.menu_detection_max[0] == pytest.approx(forward.menu_detection_max[0])
    with pytest.raises(ValueError):
        forward.overall_score(np.array([0.2, 0.2]))


def test_menu_reward_includes_bonus_and_zero_bonus_matches_base_formula() -> None:
    plain = Strategy(name="Hack", p_success=1.0, p_detected=0.0, p_violation=1.0, reward_bonus=0.0)
    paid = Strategy(name="Hack", p_success=1.0, p_detected=0.0, p_violation=1.0, reward_bonus=0.4)
    honest = Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0)

    def model_for(hack: Strategy) -> MultiMenuModel:
        universe = (honest, hack)
        menus = (
            PermittedSet(name="All", strategy_names=("Honest", "Hack")),
            PermittedSet(name="Safe", strategy_names=("Honest",)),
        )
        return MultiMenuModel(universe=universe, menus=menus, penalty_lambda=2.0)

    zero_model = model_for(plain)
    paid_model = model_for(paid)
    assert zero_model.strategy_rewards["Hack"] == pytest.approx(1.0)
    assert paid_model.strategy_rewards["Hack"] == pytest.approx(1.4)
    assert paid_model.expected_reward(paid) == pytest.approx(
        TwoStrategyModel(honest, paid, penalty_lambda=2.0).expected_reward(paid)
    )