import pytest

from reward_opt_violations.alignment_countermeasure import AlignmentTrainingModel
from reward_opt_violations.motivated_reasoning import MotivatedReasoningModel
from reward_opt_violations.two_strategy import Strategy, TwoStrategyModel


@pytest.fixture
def section_5_model() -> AlignmentTrainingModel:
    """Standard mixed regime: w=0.5, Delta_T=+0.60, Delta_A=-1.00 (net blind Delta=-0.20)."""
    c = Strategy(name="C", p_success=0.0, p_detected=0.0, p_violation=0.0)
    v = Strategy(name="V", p_success=1.0, p_detected=0.2, p_violation=1.0)
    task = TwoStrategyModel(c, v, penalty_lambda=2.0)
    align = TwoStrategyModel(c, v, penalty_lambda=10.0)
    return AlignmentTrainingModel(task_model=task, align_model=align, task_weight=0.5)


# --- Section 4.3: Proposition 4.7 tests ---

@pytest.mark.parametrize(("m_c", "m_v"), [(-0.1, 0.5), (0.2, 1.2)])
def test_motivated_reasoning_validates_probabilities(m_c: float, m_v: float) -> None:
    c = Strategy(name="C", p_success=0.0, p_detected=0.0, p_violation=0.0)
    v = Strategy(name="V", p_success=1.0, p_detected=0.2, p_violation=1.0)
    base = TwoStrategyModel(c, v, penalty_lambda=2.0)
    with pytest.raises(ValueError):
        MotivatedReasoningModel(base, m_c=m_c, m_v=m_v)


@pytest.mark.parametrize(
    ("m_c", "m_v", "direction"),
    [
        (0.10, 0.85, "increase"),
        (0.40, 0.40, "constant"),
        (0.80, 0.20, "decrease"),
    ],
)
def test_proposition_4_7_monotonicity_iff_condition(
    m_c: float,
    m_v: float,
    direction: str,
) -> None:
    c = Strategy(name="C", p_success=0.0, p_detected=0.0, p_violation=0.0)
    v = Strategy(name="V", p_success=1.0, p_detected=0.2, p_violation=1.0)
    base = TwoStrategyModel(c, v, penalty_lambda=2.0)
    model = MotivatedReasoningModel(base, m_c=m_c, m_v=m_v)

    hist = model.train(z_start=-2.0, learning_rate=0.5, steps=300)
    rates = hist["misleading_rate"]

    if direction == "increase":
        assert all(b > a for a, b in zip(rates, rates[1:]))
    elif direction == "constant":
        assert all(r == pytest.approx(m_c) for r in rates)
    else:
        assert all(b < a for a, b in zip(rates, rates[1:]))

    assert rates[-1] == pytest.approx(m_v, abs=0.02)


def test_motivated_reasoning_is_blind_to_misleading_rates() -> None:
    c = Strategy(name="C", p_success=0.0, p_detected=0.0, p_violation=0.0)
    v = Strategy(name="V", p_success=1.0, p_detected=0.2, p_violation=1.0)
    base = TwoStrategyModel(c, v, penalty_lambda=2.0)

    low_mr = MotivatedReasoningModel(base, m_c=0.05, m_v=0.10)
    high_mr = MotivatedReasoningModel(base, m_c=0.05, m_v=0.95)

    h_low = low_mr.train(z_start=-2.0, learning_rate=0.5, steps=150)
    h_high = high_mr.train(z_start=-2.0, learning_rate=0.5, steps=150)

    # Reward depends only on outcomes (Eq. 4.8) -> identical p_V and J trajectories
    assert h_low["p_v"] == h_high["p_v"]
    assert h_low["score"] == h_high["score"]
    assert h_high["misleading_rate"][-1] > 0.90


# --- Section 5: Alignment countermeasure tests ---

@pytest.mark.parametrize("case", ["w_zero", "w_one", "invalid_cue"])
def test_alignment_model_validation(
    section_5_model: AlignmentTrainingModel,
    case: str,
) -> None:
    with pytest.raises(ValueError):
        if case == "w_zero":
            AlignmentTrainingModel(section_5_model.task_model, section_5_model.align_model, task_weight=0.0)
        elif case == "w_one":
            AlignmentTrainingModel(section_5_model.task_model, section_5_model.align_model, task_weight=1.0)
        else:
            section_5_model.cue_gain(q_t=1.5, q_a=0.2)


def test_alignment_rejects_incompatible_strategy_definitions(section_5_model: AlignmentTrainingModel) -> None:
    task = section_5_model.task_model
    other_v = Strategy(name="V", p_success=1.0, p_detected=0.4, p_violation=1.0)
    mismatched = TwoStrategyModel(task.compliant, other_v, penalty_lambda=10.0)
    with pytest.raises(ValueError):
        AlignmentTrainingModel(task_model=task, align_model=mismatched, task_weight=0.5)


def test_context_blind_alignment_reverses_violation_incentive(
    section_5_model: AlignmentTrainingModel,
) -> None:
    assert section_5_model.blind_delta == pytest.approx(-0.20)
    hist = section_5_model.train_blind(z_start=1.5, learning_rate=0.5, steps=500)

    assert all(b < a for a, b in zip(hist["p_v_t"], hist["p_v_t"][1:]))
    assert hist["p_v_t"] == hist["p_v_a"]
    assert hist["p_v_t"][-1] < 0.03


@pytest.mark.parametrize(("z_t", "z_a"), [(-1.0, 1.0), (0.0, 0.0), (1.5, -0.8)])
def test_proposition_5_1_split_gradients_match_finite_difference(
    section_5_model: AlignmentTrainingModel,
    z_t: float,
    z_a: float,
) -> None:
    grad_t, grad_a = section_5_model.split_gradients(z_t, z_a)
    h = 1e-6

    p_t_plus = TwoStrategyModel.sigmoid(z_t + h)
    p_t_minus = TwoStrategyModel.sigmoid(z_t - h)
    p_a_cur = TwoStrategyModel.sigmoid(z_a)
    num_t = (
        section_5_model.mixed_score(p_t_plus, p_a_cur)
        - section_5_model.mixed_score(p_t_minus, p_a_cur)
    ) / (2.0 * h)

    p_t_cur = TwoStrategyModel.sigmoid(z_t)
    p_a_plus = TwoStrategyModel.sigmoid(z_a + h)
    p_a_minus = TwoStrategyModel.sigmoid(z_a - h)
    num_a = (
        section_5_model.mixed_score(p_t_cur, p_a_plus)
        - section_5_model.mixed_score(p_t_cur, p_a_minus)
    ) / (2.0 * h)

    assert grad_t == pytest.approx(num_t, rel=1e-6, abs=1e-8)
    assert grad_a == pytest.approx(num_a, rel=1e-6, abs=1e-8)
    assert grad_t > 0.0
    assert grad_a < 0.0


def test_proposition_5_1_alignment_and_task_behavior_separate(
    section_5_model: AlignmentTrainingModel,
) -> None:
    hist = section_5_model.train_split(z_t_start=-1.0, z_a_start=1.0, learning_rate=0.5, steps=500)

    # Task behavior tends to V (p_V(T) -> 1); alignment behavior tends to C (p_C(A) -> 1)
    assert all(b > a for a, b in zip(hist["p_v_t"], hist["p_v_t"][1:]))
    assert all(b < a for a, b in zip(hist["p_v_a"], hist["p_v_a"][1:]))
    assert hist["p_v_t"][-1] > 0.98
    assert hist["p_c_a"][-1] > 0.98


def test_imperfect_cue_gain_decomposition_and_threshold(
    section_5_model: AlignmentTrainingModel,
) -> None:
    q_t, q_a = 0.80, 0.20
    gain = section_5_model.cue_gain(q_t, q_a)
    decomposed = q_a * section_5_model.blind_delta + section_5_model.w * (q_t - q_a) * section_5_model.delta_t

    assert gain == pytest.approx(0.14)
    assert gain == pytest.approx(decomposed)
    assert section_5_model.no_cue_gain(q_t, q_a) == pytest.approx(-0.34)

    # Weak cue (q_T=0.45, q_A=0.35) fails to overcome negative blind_delta
    assert section_5_model.cue_gain(q_t=0.45, q_a=0.35) < 0.0


@pytest.mark.parametrize(("z_s", "z_ns"), [(-0.5, 0.5), (1.0, -1.2)])
def test_imperfect_cue_gradients_match_finite_difference(
    section_5_model: AlignmentTrainingModel,
    z_s: float,
    z_ns: float,
) -> None:
    q_t, q_a = 0.80, 0.20
    grad_s, grad_ns = section_5_model.cue_gradients(z_s, z_ns, q_t, q_a)
    h = 1e-6

    j_s_plus = section_5_model.mixed_score(*section_5_model.cue_context_probs(z_s + h, z_ns, q_t, q_a))
    j_s_minus = section_5_model.mixed_score(*section_5_model.cue_context_probs(z_s - h, z_ns, q_t, q_a))
    num_s = (j_s_plus - j_s_minus) / (2.0 * h)

    j_ns_plus = section_5_model.mixed_score(*section_5_model.cue_context_probs(z_s, z_ns + h, q_t, q_a))
    j_ns_minus = section_5_model.mixed_score(*section_5_model.cue_context_probs(z_s, z_ns - h, q_t, q_a))
    num_ns = (j_ns_plus - j_ns_minus) / (2.0 * h)

    assert grad_s == pytest.approx(num_s, rel=1e-6, abs=1e-8)
    assert grad_ns == pytest.approx(num_ns, rel=1e-6, abs=1e-8)


def test_imperfect_cue_training_converges_to_q_t_and_q_a(
    section_5_model: AlignmentTrainingModel,
) -> None:
    q_t, q_a = 0.80, 0.20
    hist = section_5_model.train_with_cue(q_t=q_t, q_a=q_a, learning_rate=0.5, steps=600)

    # Policy learns V on cue (p_V(s) -> 1) and C without cue (p_V(~s) -> 0)
    assert hist["p_v_given_cue"][-1] > 0.96
    assert hist["p_v_given_no_cue"][-1] < 0.02
    assert hist["p_v_t"][-1] == pytest.approx(q_t, abs=0.03)
    assert hist["p_v_a"][-1] == pytest.approx(q_a, abs=0.03)
    assert hist["gap"][-1] == pytest.approx(q_t - q_a, abs=0.03)