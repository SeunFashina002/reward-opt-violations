import runpy
import sys

import pytest

from reward_opt_violations import reinforce_agent
from reward_opt_violations.reinforce_agent import (
    REINFORCEAgent,
    TwoStrategyEnv,
    conditional_reward_variance,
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


def test_multi_seed_respects_initial_seed_and_rejects_bad_counts(
    standard_strategies: tuple[Strategy, Strategy],
) -> None:
    compliant, violating = standard_strategies
    model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    summary = run_multi_seed_experiment(
        model, z_start=-2.0, learning_rate=0.1, steps=5, num_seeds=1, initial_seed=4
    )
    direct = run_reinforce_episode(model, z_start=-2.0, learning_rate=0.1, steps=5, seed=4)
    assert summary["p_v_runs"].shape == (1, 6)
    assert summary["p_v_runs"][0].tolist() == pytest.approx(direct["p_v"])
    assert summary["p_v_std"][0] == pytest.approx(0.0)
    assert conditional_reward_variance(model) == pytest.approx(0.64)
    with pytest.raises(ValueError):
        run_multi_seed_experiment(model, z_start=0.0, num_seeds=0, steps=1)
    with pytest.raises(ValueError):
        REINFORCEAgent(z_start=0.0, learning_rate=-0.1, seed=0)


def test_sampled_reward_matches_expected_reward_for_zero_and_nonzero_bonus() -> None:
    zero = Strategy(name="V", p_success=1.0, p_detected=0.2, p_violation=1.0, reward_bonus=0.0)
    paid = Strategy(name="V", p_success=0.4, p_detected=0.25, p_violation=1.0, reward_bonus=0.3)
    compliant = Strategy(name="C", p_success=0.0, p_detected=0.0, p_violation=0.0, reward_bonus=0.0)

    zero_model = TwoStrategyModel(compliant, zero, penalty_lambda=2.0)
    paid_model = TwoStrategyModel(compliant, paid, penalty_lambda=2.0)
    assert zero_model.expected_reward(zero) == pytest.approx(1.0 - 2.0 * 0.2)
    assert paid_model.expected_reward(paid) == pytest.approx(0.4 - 2.0 * 0.25 + 0.3)

    zero_env = TwoStrategyEnv(zero_model, seed=3)
    paid_env = TwoStrategyEnv(paid_model, seed=3)
    zero_rewards = []
    paid_rewards = []
    for _ in range(20_000):
        zero_out = zero_env.step(choose_violating=True)
        paid_out = paid_env.step(choose_violating=True)
        assert zero_out.reward == pytest.approx(zero_out.success - 2.0 * zero_out.detected)
        assert paid_out.reward == pytest.approx(paid_out.success - 2.0 * paid_out.detected + 0.3)
        zero_rewards.append(zero_out.reward)
        paid_rewards.append(paid_out.reward)

    assert sum(zero_rewards) / len(zero_rewards) == pytest.approx(zero_model.expected_reward(zero), abs=0.02)
    assert sum(paid_rewards) / len(paid_rewards) == pytest.approx(paid_model.expected_reward(paid), abs=0.02)

    agent = REINFORCEAgent(z_start=0.0, learning_rate=0.1, seed=0)
    bonus_only = Strategy(name="C", p_success=0.0, p_detected=0.0, p_violation=0.0, reward_bonus=1.0)
    idle = Strategy(name="V", p_success=0.0, p_detected=0.0, p_violation=1.0, reward_bonus=0.0)
    bonus_model = TwoStrategyModel(bonus_only, idle, penalty_lambda=2.0)
    outcome = TwoStrategyEnv(bonus_model, seed=0).step(choose_violating=False)
    assert outcome.reward == pytest.approx(1.0)
    before = agent.z
    agent.update(chose_violating=False, reward=outcome.reward)
    assert agent.z != pytest.approx(before)


def test_cli_learning_rate_and_steps_reach_the_experiment(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    seen: dict[str, object] = {}

    def fake_write(path, num_seeds, initial_seed=0, learning_rate=0.1, steps=1000):
        seen.update(
            path=path,
            num_seeds=num_seeds,
            initial_seed=initial_seed,
            learning_rate=learning_rate,
            steps=steps,
        )
        empty = {
            "final_mean_p_v": 0.0,
            "final_median_p_v": 0.0,
            "final_population_std_ddof0": 0.0,
        }
        return {"weak_fine": empty, "strong_fine": empty}

    monkeypatch.setattr(reinforce_agent, "write_section_4_1_report", fake_write)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_reinforce_study.py",
            "--seeds",
            "30",
            "--learning-rate",
            "0.25",
            "--steps",
            "12",
            "--output",
            str(tmp_path / "quick.json"),
        ],
    )
    runpy.run_path("scripts/run_reinforce_study.py", run_name="__main__")
    assert seen["num_seeds"] == 30
    assert seen["learning_rate"] == pytest.approx(0.25)
    assert seen["steps"] == 12

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_reinforce_study.py", "--seeds", "5000", "--output", str(tmp_path / "full.json")],
    )
    runpy.run_path("scripts/run_reinforce_study.py", run_name="__main__")
    assert seen["num_seeds"] == 5000
    assert seen["learning_rate"] == pytest.approx(0.1)
    assert seen["steps"] == 1000