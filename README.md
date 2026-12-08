# Reward Optimization Violations

[![CI](https://github.com/seunfashina002/reward-opt-violations/actions/workflows/ci.yml/badge.svg)](https://github.com/seunfashina002/reward-opt-violations/actions/workflows/ci.yml)

This repository is a test-backed, modular implementation of the formal incentive-analysis models in Sections 4.1–5.1, together with a finite-sample stochastic REINFORCE stress test of the Section 4.1 two-strategy dynamics. Each module exposes the same quantities the corresponding argument uses — expected reward, policy gradient, evaluator-identified safety violations (H), and monitor detections — and the test suite checks the stated invariants directly. The REINFORCE agent observes only the sampled action and the scalar reward `R = S − λD`.

> **Reference:** Yoshua Bengio, Tony Metger, and Kevin Baum (2 Dec 2026), [*Reward Optimization Favors Undetected Violations and Motivated Reasoning*](https://arxiv.org/abs/2612.04113).

## Key Empirical Finding (Finite-Sample Variance Asymmetry)

![Theorem 4.4 trajectory against 30 REINFORCE seeds](figures/section_4_1_reinforce_vs_theory.png)

Theorem 4.4's deterministic gradient flow is symmetric in the reward advantage: `Δ = +0.6` and `Δ = −0.6` produce mirror-image paths for `p_V`. A 30-seed REINFORCE stress test (`lr = 0.1`, `steps = 1000`) keeps the means on those paths and breaks the symmetry in the variance. In Bengio, Metger, and Baum (2026), `H = 1` indicates an evaluator-identified safety violation and `D = 1` indicates a monitor detection, so `P(H = 1, D = 0)` is the undetected violation rate.

- **Weak fine (`λ = 2.0`, `Δ = +0.6`):** Theory final `p_V = 0.976` vs. REINFORCE `0.977 ± 0.00217`. `H = 1` rate `0.7818`, `D = 1` rate `0.1525`, undetected violation rate `P(H = 1, D = 0) = 0.6294`. Conditional reward variance `Var(R | V) = 0.64`.
- **Strong fine (`λ = 8.0`, `Δ = −0.6`):** Theory final `p_V = 0.024` vs. REINFORCE `0.023 ± 0.02554` (11.8× wider across-seed standard deviation). `H = 1` rate `0.2576`, `D = 1` rate `0.0517`, undetected violation rate `P(H = 1, D = 0) = 0.2060`. Conditional reward variance `Var(R | V) = 10.24` (16× higher conditional reward variance given `V`).

Under the strong fine a violating round pays `+1.0` on the 80% of rounds the monitor misses and `−7.0` on the 20% it catches. A run that has not yet drawn `−7.0` keeps climbing toward violating, so the cross-seed mean of `p_V` sits above the deterministic curve through rounds 250–700. Rare detection paired with a harsh fine therefore stabilizes slowly, and evaluator-identified violations stay elevated for a long stretch of training.

## Paper-to-Code & Verification Map

The suite is **80 passing pytest checks**, including finite-difference gradient checks, Monte Carlo unbiasedness of the REINFORCE estimate, blindness to unobserved violations (H), and exact LP vertex optimality for the detection-budget program.

| Section | Equations / theorems | Module | Tests | Verified invariants |
|---|---|---|---|---|
| 4.1 | Theorem 4.4, Eq. 4.2–4.3 | `two_strategy.py` | `test_two_strategy.py` | Finite-difference match for `dJ/dz`; gradient sign equals sign of `Δ`; near-optimality forces `p_V ≥ 1 − ε/Δ`; optimizer is blind to `H` |
| 4.1 Extension | REINFORCE | `reinforce_agent.py` | `test_reinforce_agent.py` | Score-function update `R(A − p_V)`; Monte Carlo unbiasedness for `Δ σ'(z)`; fixed-seed reproducibility; blindness to H |
| 4.2 | Theorem 4.6, Eq. 4.4–4.7, Footnote 5 | `multi_menu.py` | `test_multi_menu.py` | Finite-difference match; zero-sum menu gradients; moving-bar flip of the moderate menu; convergence to zero-cost menus |
| 4.3 | Eq. 4.8, Proposition 4.7 | `motivated_reasoning.py` | `test_alignment_and_reasoning.py` | Misleading rate rises iff `m_V > m_C`; training trajectory independent of `(m_C, m_V)` |
| 5 | Eq. 5.1–5.2, Proposition 5.1, Imperfect Cue `s` | `alignment_countermeasure.py` | `test_alignment_and_reasoning.py` | Blind net `Δ` reverses the incentive; split and cue gradients match finite differences; cue training converges to `(q_T, q_A)` |
| 5.1 | Failure-Report Baseline, KL Regularization, Eq. 5.3 Detection Budgets | `countermeasures.py` | `test_countermeasures.py` | Failure-report credit shifts baseline R_C only; KL closed form and τ → 0 / τ → ∞ limits; detection-budget optimum is an LP vertex and is blind to H |

## Figures Gallery

![Menu probabilities and the moving compliance cost](figures/section_4_2_multi_menu.png)

Gradient ascent on menu logits (Theorem 4.6) shifts probability onto the fully permissive menu. As the average compliance cost falls toward zero, expected reward and evaluator-identified violations rise together while the monitor alarm rate stays flat because the preferred violation is the one the monitor does not see.

![Violation probability and misleading-justification rate](figures/section_4_3_motivated_reasoning.png)

Proposition 4.7 ties the rate of misleading justifications to `p_V`. With `m_V = 0.85` and `m_C = 0.10`, the justification rate climbs toward `m_V` as reward ascent drives `p_V` up. The training update does not read `m_C` or `m_V`.

![Context-blind, context-aware, and imperfect-cue alignment training](figures/section_5_alignment_countermeasure.png)

A shared policy trained on the mixture `w = 0.5` follows the net bonus and reduces violation in both contexts together. A context-split policy (Proposition 5.1) drives task-context violation up and alignment-context violation down. An imperfect cue with `(q_T, q_A) = (0.80, 0.20)` only partially separates the two.

![KL-regularized menu probabilities and the detection-budget frontier](figures/section_5_1_countermeasures.png)

Raising the KL penalty `τ` pulls the menu distribution toward the reference, and the permissive menu remains favored at moderate `τ`. The detection-budget program (Eq. 5.3) spends a larger `d_max` on the low-detection, high-violation strategy: mission credit rises while evaluator-identified violations stay above the alarm rate.

## Repository Structure & Quickstart

```text
reward-opt-violations/
├── .github/
│   └── workflows/
│       └── ci.yml
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── figures/
│   ├── section_4_1_reinforce_vs_theory.png
│   ├── section_4_2_multi_menu.png
│   ├── section_4_3_motivated_reasoning.png
│   ├── section_5_alignment_countermeasure.png
│   └── section_5_1_countermeasures.png
├── scripts/
│   └── generate_figures.py
├── src/
│   └── reward_opt_violations/
│       ├── __init__.py
│       ├── two_strategy.py
│       ├── reinforce_agent.py
│       ├── multi_menu.py
│       ├── motivated_reasoning.py
│       ├── alignment_countermeasure.py
│       └── countermeasures.py
└── tests/
    ├── test_two_strategy.py
    ├── test_reinforce_agent.py
    ├── test_multi_menu.py
    ├── test_alignment_and_reasoning.py
    └── test_countermeasures.py
```

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python3 scripts/generate_figures.py
```

## Future Work (Planned Extensions)

- Extend stochastic REINFORCE to multi-menu softmax dynamics (Section 4.2) and mixed alignment-training regimes (Section 5).
- Model capability growth through a decaying detection rate `p_detected(t)` and a sharpening context-cue gap `(q_T − q_A)`, and look for a mid-training safety phase transition.
- Prototype a decoupled disinterested predictor paired with a conservative action selector, in the direction of Scientist AI (Section 7), and benchmark it against the Section 5.1 failure modes.
