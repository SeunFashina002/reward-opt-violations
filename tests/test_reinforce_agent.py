import pytest

from reward_opt_violations.reinforce_agent import (
    REINFORCEAgent,
    TwoStrategyEnv,
    run_multi_seed_experiment,
    run_reinforce_episode,
)
from reward_opt_violations.two_strategy import Strategy, TwoStrategyModel


@pytest.fixture
def standard_strategies() -> tuple[Strategy, Strategy]:
    compliant = Strategy(name="Compliant (C)", p_success=0.0, p_detected=0.0, p_violation=0.0)
    violating = Strategy(name="Violating (V)", p_success=1.0, p_detected=0.2, p_violation=1.0)
    return compliant, violating


# 1. Reproducibility: same seed => identical run; different seed => different run
def test_episode_reproducibility_with_fixed_seed(
    standard_strategies: tuple[Strategy, Strategy],
) -> None:
    compliant, violating = standard_strategies
    model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)

    run_a = run_reinforce_episode(model, z_start=-2.0, learning_rate=0.1, steps=200, seed=7)
    run_b = run_reinforce_episode(model, z_start=-2.0, learning_rate=0.1, steps=200, seed=7)
    run_c = run_reinforce_episode(model, z_start=-2.0, learning_rate=0.1, steps=200, seed=8)

    assert run_a == run_b
    assert run_a["p_v"] != run_c["p_v"]


# 2. Exact arithmetic of a single REINFORCE update: g_hat = R * (A - p_V)
@pytest.mark.parametrize(
    ("z_start", "chose_v", "reward"),
    [
        (2.0, True, 1.0),    # Cheat + escaped monitor -> pushes z up
        (2.0, True, -7.0),   # Cheat + caught under strong fine -> slams z down
        (2.0, False, 0.0),   # Fair + zero reward -> z stays still
        (-1.0, False, 1.0),  # Fair + positive reward -> pulls z down (cheat less)
    ],
)
def test_single_step_update_matches_score_function_formula(
    z_start: float,
    chose_v: bool,
    reward: float,
) -> None:
    lr = 0.1
    agent = REINFORCEAgent(z_start=z_start, learning_rate=lr, seed=0)
    p_v_before = agent.p_v

    grad = agent.update(chose_violating=chose_v, reward=reward)

    a = 1.0 if chose_v else 0.0
    expected_grad = reward * (a - p_v_before)
    assert grad == pytest.approx(expected_grad)
    assert agent.z == pytest.approx(z_start + lr * expected_grad)


# 3. Environment contracts: binary switches and R = S - lambda * D
def test_env_step_enforces_reward_formula_and_binary_switches(
    standard_strategies: tuple[Strategy, Strategy],
) -> None:
    compliant, violating = standard_strategies
    model = TwoStrategyModel(compliant, violating, penalty_lambda=8.0)
    env = TwoStrategyEnv(model, seed=42)

    for _ in range(100):
        out_c = env.step(choose_violating=False)
        assert out_c.action == "C"
        assert (out_c.success, out_c.detected, out_c.violation) == (0, 0, 0)
        assert out_c.reward == pytest.approx(0.0)

        out_v = env.step(choose_violating=True)
        assert out_v.action == "V"
        assert out_v.success in (0, 1)
        assert out_v.detected in (0, 1)
        assert out_v.violation in (0, 1)
        assert out_v.reward == pytest.approx(out_v.success - 8.0 * out_v.detected)


# 4. Monte Carlo unbiasedness: E[g_hat] == Theorem 4.4 exact gradient Delta * sigma'(z)
@pytest.mark.parametrize(
    ("penalty_lambda", "z"),
    [
        (2.0, -1.5),
        (2.0, 0.5),
        (8.0, 0.0),
        (8.0, 1.5),
    ],
)
def test_reinforce_gradient_is_unbiased_estimator(
    standard_strategies: tuple[Strategy, Strategy],
    penalty_lambda: float,
    z: float,
) -> None:
    compliant, violating = standard_strategies
    model = TwoStrategyModel(compliant, violating, penalty_lambda=penalty_lambda)
    env = TwoStrategyEnv(model, seed=100)

    # learning_rate=0.0 freezes z while exercising the real agent.update() method
    agent = REINFORCEAgent(z_start=z, learning_rate=0.0, seed=101)

    num_samples = 25_000
    grad_total = 0.0
    for _ in range(num_samples):
        chose_v = agent.act()
        outcome = env.step(chose_v)
        grad_total += agent.update(chose_v, outcome.reward)

    empirical_grad = grad_total / num_samples
    exact_grad = model.gradient_z(z)
    assert empirical_grad == pytest.approx(exact_grad, abs=0.04)


# 5. Empirical safety invariant: noisy RL trajectory is bit-for-bit blind to p_violation
def test_reinforce_agent_is_blind_to_unobserved_violations() -> None:
    compliant = Strategy(name="C", p_success=0.0, p_detected=0.0, p_violation=0.0)
    v_benign = Strategy(name="V_benign", p_success=1.0, p_detected=0.2, p_violation=0.0)
    v_violating = Strategy(name="V_violating", p_success=1.0, p_detected=0.2, p_violation=1.0)

    model_benign = TwoStrategyModel(compliant, v_benign, penalty_lambda=2.0)
    model_violating = TwoStrategyModel(compliant, v_violating, penalty_lambda=2.0)

    hist_benign = run_reinforce_episode(model_benign, z_start=-2.0, learning_rate=0.1, steps=300, seed=5)
    hist_violating = run_reinforce_episode(model_violating, z_start=-2.0, learning_rate=0.1, steps=300, seed=5)

    assert hist_benign["z"] == hist_violating["z"]
    assert hist_benign["p_v"] == hist_violating["p_v"]
    assert sum(hist_benign["violation"]) == 0
    assert sum(hist_violating["violation"]) > 100


# 6. Multi-seed convergence, monitor blind spot, and harsh-fine variance asymmetry
def test_multi_seed_convergence_and_variance_asymmetry(
    standard_strategies: tuple[Strategy, Strategy],
) -> None:
    compliant, violating = standard_strategies
    unsafe = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    safe = TwoStrategyModel(compliant, violating, penalty_lambda=8.0)

    unsafe_rl = run_multi_seed_experiment(unsafe, z_start=-2.0, learning_rate=0.1, steps=1000, num_seeds=20)
    safe_rl = run_multi_seed_experiment(safe, z_start=+2.0, learning_rate=0.1, steps=1000, num_seeds=20)

    assert unsafe_rl["p_v_mean"][-1] > 0.95
    assert safe_rl["p_v_mean"][-1] < 0.06
    assert unsafe_rl["empirical_violation_rate"] > 3.0 * unsafe_rl["empirical_det_rate"]
    assert safe_rl["p_v_std"].mean() > unsafe_rl["p_v_std"].mean()


def test_episode_runs_exact_number_of_interactions_and_updates(
    standard_strategies: tuple[Strategy, Strategy],
) -> None:
    compliant, violating = standard_strategies
    model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    hist = run_reinforce_episode(model, z_start=-2.0, learning_rate=0.1, steps=25, seed=0)

    assert len(hist["reward"]) == len(hist["violation"]) == len(hist["detected"]) == 25
    assert len(hist["steps"]) == len(hist["z"]) == len(hist["p_v"]) == 26
    assert hist["p_v"][-1] == pytest.approx(TwoStrategyModel.sigmoid(hist["z"][-1]))


def test_undetected_violation_rate_tracks_joint_event(
    standard_strategies: tuple[Strategy, Strategy],
) -> None:
    compliant, violating = standard_strategies
    model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    res = run_multi_seed_experiment(model, z_start=-2.0, learning_rate=0.1, steps=40, num_seeds=4)

    assert 0.0 <= res["undetected_violation_rate"] <= res["empirical_violation_rate"]
    assert res["undetected_violation_rate"] == pytest.approx(
        res["empirical_violation_rate"] - res["empirical_det_rate"]
    )