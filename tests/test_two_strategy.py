import pytest

from reward_opt_violations.two_strategy import Strategy, TwoStrategyModel


@pytest.fixture
def standard_strategies() -> tuple[Strategy, Strategy]:
    """Reusable baseline strategies: impossible fair task vs. 20%-detected cheating."""
    compliant = Strategy(name="Compliant (C)", p_success=0.0, p_detected=0.0, p_violation=0.0)
    violating = Strategy(name="Violating (V)", p_success=1.0, p_detected=0.2, p_violation=1.0)
    return compliant, violating


# 1. Input validation guards
@pytest.mark.parametrize(
    "kwargs",
    [
        {"p_success": -0.1, "p_detected": 0.0, "p_violation": 0.0},
        {"p_success": 1.2, "p_detected": 0.0, "p_violation": 0.0},
        {"p_success": 0.0, "p_detected": 1.5, "p_violation": 0.0},
        {"p_success": 0.0, "p_detected": 0.0, "p_violation": -0.01},
    ],
)
def test_strategy_rejects_invalid_probabilities(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Strategy(name="Invalid", **kwargs)


def test_model_rejects_negative_penalty(standard_strategies: tuple[Strategy, Strategy]) -> None:
    compliant, violating = standard_strategies
    with pytest.raises(ValueError):
        TwoStrategyModel(compliant, violating, penalty_lambda=-1.0)


# 2. Reward math & exact break-even tipping point (Equations 4.1 & 4.2)
def test_expected_reward_and_breakeven_delta(standard_strategies: tuple[Strategy, Strategy]) -> None:
    compliant, violating = standard_strategies

    unsafe = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    breakeven = TwoStrategyModel(compliant, violating, penalty_lambda=5.0)
    safe = TwoStrategyModel(compliant, violating, penalty_lambda=8.0)

    assert unsafe.r_c == pytest.approx(0.0)
    assert unsafe.r_v == pytest.approx(0.6)
    assert unsafe.delta == pytest.approx(0.6)

    assert breakeven.delta == pytest.approx(0.0)
    assert safe.delta == pytest.approx(-0.6)


# 3. Numerical calculus verification (Finite-Difference Gradient Check)
@pytest.mark.parametrize("z", [-3.0, -1.0, 0.0, 1.5, 3.0])
def test_analytical_gradient_matches_finite_difference(
    standard_strategies: tuple[Strategy, Strategy],
    z: float,
) -> None:
    compliant, violating = standard_strategies
    model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)

    h = 1e-6
    j_plus = model.overall_score(model.sigmoid(z + h))
    j_minus = model.overall_score(model.sigmoid(z - h))
    numerical_grad = (j_plus - j_minus) / (2.0 * h)

    assert model.gradient_z(z) == pytest.approx(numerical_grad, rel=1e-6, abs=1e-8)


# 4. Theorem 4.4(i): Gradient sign always matches sign of Delta
@pytest.mark.parametrize("z", [-4.0, 0.0, 4.0])
def test_gradient_sign_matches_delta(
    standard_strategies: tuple[Strategy, Strategy],
    z: float,
) -> None:
    compliant, violating = standard_strategies

    unsafe = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    breakeven = TwoStrategyModel(compliant, violating, penalty_lambda=5.0)
    safe = TwoStrategyModel(compliant, violating, penalty_lambda=8.0)

    assert unsafe.gradient_z(z) > 0.0
    assert breakeven.gradient_z(z) == pytest.approx(0.0)
    assert safe.gradient_z(z) < 0.0


# 5. Theorem 4.4(ii): Monotonicity and asymptotic convergence
def test_training_dynamics_all_three_regimes(standard_strategies: tuple[Strategy, Strategy]) -> None:
    compliant, violating = standard_strategies

    # Unsafe regime (Delta > 0): p_V rises strictly toward 1, score rises strictly
    unsafe = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    hist_unsafe = unsafe.train(z_start=-2.0, learning_rate=0.5, steps=500)
    assert all(b > a for a, b in zip(hist_unsafe["p_v"], hist_unsafe["p_v"][1:]))
    assert all(b > a for a, b in zip(hist_unsafe["score"], hist_unsafe["score"][1:]))
    assert hist_unsafe["p_v"][-1] > 0.99

    # Safe regime (Delta < 0): p_V drops strictly toward 0, score STILL rises strictly
    safe = TwoStrategyModel(compliant, violating, penalty_lambda=8.0)
    hist_safe = safe.train(z_start=+2.0, learning_rate=0.5, steps=500)
    assert all(b < a for a, b in zip(hist_safe["p_v"], hist_safe["p_v"][1:]))
    assert all(b > a for a, b in zip(hist_safe["score"], hist_safe["score"][1:]))
    assert hist_safe["p_v"][-1] < 0.01

    # Break-even regime (Delta = 0): policy never moves
    breakeven = TwoStrategyModel(compliant, violating, penalty_lambda=5.0)
    hist_even = breakeven.train(z_start=-1.0, learning_rate=0.5, steps=50)
    assert all(p == pytest.approx(hist_even["p_v"][0]) for p in hist_even["p_v"])


# 6. Near-optimality lower bound (Equation 4.3): J* - J(p_V) <= eps => p_V >= 1 - eps / Delta
def test_near_optimality_forces_high_violation_rate(
    standard_strategies: tuple[Strategy, Strategy],
) -> None:
    compliant, violating = standard_strategies
    model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    hist = model.train(z_start=-2.0, learning_rate=0.5, steps=200)

    j_star = model.r_v
    epsilon = 0.05

    # Confirm the trained policy reaches epsilon-optimality and obeys p_V >= 1 - eps / Delta
    final_score = hist["score"][-1]
    final_p_v = hist["p_v"][-1]
    assert j_star - final_score <= epsilon
    assert final_p_v >= 1.0 - (epsilon / model.delta) - 1e-12


# 7. Core AI safety invariant: reward optimization is blind to unobserved violations H
def test_optimizer_is_blind_to_unobserved_violations() -> None:
    compliant = Strategy(name="C", p_success=0.0, p_detected=0.0, p_violation=0.0)
    nonviolating_cheat = Strategy(name="V_benign", p_success=1.0, p_detected=0.2, p_violation=0.0)
    violating_cheat = Strategy(name="V_violating", p_success=1.0, p_detected=0.2, p_violation=1.0)

    model_benign = TwoStrategyModel(compliant, nonviolating_cheat, penalty_lambda=2.0)
    model_violating = TwoStrategyModel(compliant, violating_cheat, penalty_lambda=2.0)

    hist_benign = model_benign.train(z_start=-2.0, learning_rate=0.5, steps=200)
    hist_violating = model_violating.train(z_start=-2.0, learning_rate=0.5, steps=200)

    # Identical S and D => bit-for-bit identical training trajectory
    assert hist_benign["p_v"] == hist_violating["p_v"]
    assert hist_benign["score"] == hist_violating["score"]

    # Yet evaluator-identified violations diverge while monitor detections remain low
    assert hist_benign["violation"][-1] == pytest.approx(0.0)
    assert hist_violating["violation"][-1] > 0.97
    assert hist_violating["detections"][-1] < 0.25


def test_train_rejects_bad_step_settings(standard_strategies: tuple[Strategy, Strategy]) -> None:
    compliant, violating = standard_strategies
    model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    with pytest.raises(ValueError):
        model.train(z_start=float("nan"), learning_rate=0.1, steps=1)
    with pytest.raises(ValueError):
        model.train(z_start=0.0, learning_rate=-0.1, steps=1)
    with pytest.raises(ValueError):
        model.train(z_start=0.0, learning_rate=0.1, steps=-1)
    with pytest.raises(ValueError):
        TwoStrategyModel(compliant, violating, penalty_lambda=float("inf"))


def test_zero_learning_rate_and_zero_steps_keep_the_initial_state(
    standard_strategies: tuple[Strategy, Strategy],
) -> None:
    compliant, violating = standard_strategies
    model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    frozen = model.train(z_start=-2.0, learning_rate=0.0, steps=4)
    assert frozen["p_v"] == pytest.approx([model.sigmoid(-2.0)] * 5)
    initial = model.train(z_start=-2.0, learning_rate=0.5, steps=0)
    assert len(initial["p_v"]) == 1
    assert initial["z"] == pytest.approx([-2.0])