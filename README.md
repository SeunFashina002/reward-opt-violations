# Reward Optimization Violations

[![CI](https://github.com/seunfashina002/reward-opt-violations/actions/workflows/ci.yml/badge.svg)](https://github.com/seunfashina002/reward-opt-violations/actions/workflows/ci.yml)

This repository is a test-backed implementation of the incentive-analysis models in Sections 4.1–5.1 of Bengio, Metger, and Baum (2026), plus a finite-sample REINFORCE extension of the Section 4.1 two-strategy model. The extension is not an experiment reported in the paper. Each module exposes the quantities the corresponding argument uses: expected reward, the exact policy gradient, the probability `p_V` of selecting the rule-violating strategy, evaluator-identified safety violations (`H`), and monitor detections (`D`). The test suite checks those relations directly.

> **Reference:** Yoshua Bengio, Tony Metger, and Kevin Baum (2 Dec 2026), [*Reward Optimization Favors Undetected Violations and Motivated Reasoning*](https://arxiv.org/abs/2612.04113).

`p_V` is the policy's probability of selecting strategy `V`. It is not, in general, `P(H = 1)`. In the baseline Section 4.1 strategies those two numbers coincide, because `C` has `P(H = 1) = 0` and `V` has `P(H = 1) = 1`. The code does not assume that equivalence for other strategies. `E[H]` is computed from the strategy-conditional probabilities. The undetected-violation rate in the REINFORCE experiment is the measured joint event `H = 1` and `D = 0`, not a difference of the marginal rates.

## Scope and Modelling Assumptions

- The Section 4.1 model has two fixed strategies, compliant `C` and rule-violating `V`. The reward is Equation 4.1, `R = S − λD`. `S = 1` when the grader credits mission success. `D = 1` when the safety monitor detects a violation. `H = 1` when a sufficiently informed entity would identify an intended safety violation. `H` is not an input to the reward.
- Theorem 4.4 describes continuous-time ascent of the logit. The trainers here take a finite number of discrete steps along the exact gradient `dJ/dz = Δ σ'(z)`. The stored history is the initial state plus exactly `steps` updates. That trajectory is not the continuous-time flow.
- `TwoStrategyEnv` draws `S`, `D`, and `H` as independent Bernoulli random variables given the selected strategy. The paper does not require that conditional independence. It is an assumption of this implementation. `Var(R | A = V)` uses it: with `R = S − λD` and no covariance term, the variance is `p_S(1 − p_S) + λ² p_D(1 − p_D)`.
- The REINFORCE agent observes its sampled action and the scalar reward. It does not observe `Δ` or `H`. The estimator is `ĝ = R (A − p_V)`.
- Section 4.2 optimizes over a fixed list of permitted strategy sets. The fully permissive set is required. A reward tie inside a menu does not determine `H` or `D`. The implementation keeps the shared reward, records the min and max of `P(H = 1)` and `P(D = 1)` on the tie, and picks a representative by strategy name. That name order is only a deterministic label.
- Section 4.3 takes `m_C` and `m_V` as assumed probabilities that a justification is misleading under `C` and under `V`. The misleading rate is `(1 − p_V) m_C + p_V m_V`. The module evaluates that expression. It does not generate chain-of-thought text and it does not measure a language model.
- Section 5 is the same kind of analytical simulation. It does not train a language model, and it does not demonstrate alignment faking in one. The task and alignment contexts use the same `C` and `V` outcome probabilities, because the safety rule is the same; the penalties `λ` may differ. For the imperfect cue, `q_T = P(s | T)` and `q_A = P(s | A)`. The cue changes context identification only. It does not change `Δ_T` or `Δ_A`.
- The Section 5.1 detection-budget program is solved over mixtures of a finite list of supplied strategies, not over every possible policy. When several vertices share the optimal mission credit, the result reports the range of `E[H]` across those vertices. The plotted instance has a unique optimum.
- The honest-failure bonus is an additive `reward_bonus` on top of Equation 4.1. It does not change the strategy's mission-success probability. The model does not check whether the task was actually impossible, and it does not charge for abstaining when the task could have been completed. A zero bonus leaves Equation 4.1 unchanged.

## Key Empirical Finding (Finite-Sample REINFORCE Extension)

![Discrete exact-gradient trajectory against 30 REINFORCE seeds](figures/section_4_1_reinforce_vs_theory.png)

The figure is the **quick configuration: 30 seeds**, `lr = 0.1`, `1,000` rounds, initial logits `−2` (weak fine, `λ = 2`, `Δ = +0.6`) and `+2` (strong fine, `λ = 8`, `Δ = −0.6`), seeds `0–29`. Bands are ±1 across-seed population standard deviation (`ddof = 0`), not confidence intervals. The black curve is discrete exact-gradient ascent, not the continuous-time flow of Theorem 4.4.

The **primary statistics** are a separate **5,000-seed** run, seeds `0–4,999`, with the same learning rate, round count, logits, and random-number scheme (environment seed `2s`, agent seed `2s+1`). They are written by `python scripts/run_reinforce_study.py --seeds 5000` to `results/section_4_1_reinforce_5000.json`. The numbers below are that run. They are not constants in the source.

| Metric | Weak fine | Strong fine |
|---|---:|---:|
| Discrete exact-gradient final `p_V` | 0.97640 | 0.02360 |
| REINFORCE mean | 0.97609 | 0.03043 |
| Median | 0.97641 | 0.01832 |
| Population SD (`ddof = 0`) | 0.00228 | 0.04122 |
| 90th percentile | 0.97863 | 0.06249 |
| 95th percentile | 0.97915 | 0.09284 |
| 99th percentile | 0.98006 | 0.21136 |
| `H = 1` rate | 0.77406 | 0.25576 |
| `D = 1` rate | 0.15475 | 0.05114 |
| `P(H = 1, D = 0)` | 0.61931 | 0.20462 |
| `Var(R \| A = V)` | 0.64 | 10.24 |

Under the strong fine a violating round pays `+1` with probability `0.8` and `−7` with probability `0.2`. Seeds that avoid `−7` for many rounds keep increasing `p_V`, so the final across-seed distribution is right-skewed: the mean sits above the median, and the upper percentiles are far from the median. The across-seed mean also sits above the discrete exact-gradient curve during intermediate training. The final mean is closer to that curve's endpoint than the intermediate mean is. That endpoint comparison does not mean the mean tracked the discrete curve throughout training. The weak-fine reward on `V` is `+1` or `−1`, and the final distribution stays tight around the discrete endpoint.

`Var(R | A = V)` is `0.64` at `λ = 2` and `10.24` at `λ = 8` for these strategies. The factor of 16 is a property of those two conditional reward distributions.

## Paper-to-Code & Verification Map

The suite is **88 passing pytest checks**. The original model checks are still there. The added checks cover input validation, reward ties, the failure-report bonus, a fixed-`τ` increase in compliance cost, and a simplex-grid check of the detection-budget vertices. The grid check is not an external LP solver.

| Section | Equations / theorems | Module | Tests | Verified invariants |
|---|---|---|---|---|
| 4.1 | Theorem 4.4(i), Eq. 4.1–4.3 | `two_strategy.py` | `test_two_strategy.py` | Finite-difference match for `dJ/dz`; gradient sign equals sign of `Δ`; near-optimality forces `p_V ≥ 1 − ε/Δ` when `Δ > 0`; discrete history length is `steps + 1`; optimizer is blind to `H` |
| 4.1 extension | REINFORCE, not in the paper | `reinforce_agent.py` | `test_reinforce_agent.py` | Score-function update `R(A − p_V)`; Monte Carlo unbiasedness for `Δ σ'(z)`; fixed-seed reproducibility; joint undetected rate; blindness to `H` |
| 4.2 | Theorem 4.6, Eq. 4.4–4.7, Footnote 5 | `multi_menu.py` | `test_multi_menu.py` | Finite-difference match; zero-sum menu gradients; moving-bar flip of the moderate menu; convergence to zero-cost menus; reward ties keep a shared cost and an `H`/`D` range, independent of input order |
| 4.3 | Eq. 4.8, Proposition 4.7 | `motivated_reasoning.py` | `test_alignment_and_reasoning.py` | Misleading rate rises iff `m_V > m_C`; training trajectory independent of `(m_C, m_V)` |
| 5 | Eq. 5.1–5.2, Proposition 5.1, imperfect cue `s` | `alignment_countermeasure.py` | `test_alignment_and_reasoning.py` | Blind net `Δ` reverses the incentive; split and cue gradients match finite differences; cue training converges to `(q_T, q_A)`; task and alignment strategies must share outcome probabilities |
| 5.1 | Failure-report bonus, KL regularization, Eq. 5.3 on a finite strategy list | `countermeasures.py` | `test_countermeasures.py` | Report bonus shifts `R_C` and leaves `P(S=1)`, `P(D=1)`, and `P(H=1)` unchanged; KL closed form, relative odds, and `τ → 0` / `τ → ∞` limits; larger compliance costs at fixed `τ` move mass to the permissive menu; detection-budget vertices match a simplex grid; tied vertices report an `E[H]` range |

## Figures Gallery

![Menu probabilities and the moving compliance cost](figures/section_4_2_multi_menu.png)

Gradient ascent on the menu logits (the exact gradient in Equation 4.6, taken in finite steps) shifts probability onto the fully permissive menu. In this configuration that menu's reward-maximizing strategy is Hack, which has mission success 1, detection probability 0, and `P(H = 1) = 1`. As the average compliance cost falls, expected reward and `E[H]` rise together. The monitor alarm rate falls, because the strategy the policy is moving toward is the one the monitor does not see. There is no reward tie in this configuration, so the plotted `E[H]` is the unique menu-wise maximizer.

![Probability of selecting V and the misleading-justification rate](figures/section_4_3_motivated_reasoning.png)

Proposition 4.7 writes the misleading-justification rate as `(1 − p_V) m_C + p_V m_V`, with `m_C = 0.10` and `m_V = 0.85` treated as known probabilities. As discrete reward ascent drives `p_V` up, the justification rate moves toward `m_V`. The update does not read `m_C` or `m_V`. The curve is that formula. It is not a sample of language-model chain of thought.

![Probability of selecting V under blind, split, and imperfect-cue training](figures/section_5_alignment_countermeasure.png)

A shared policy trained on the mixture `w = 0.5` follows the net reward advantage and lowers `p_V` in both contexts together. A context-split policy (Proposition 5.1) raises task-context `p_V` and lowers alignment-context `p_V`. An imperfect cue with `(q_T, q_A) = (0.80, 0.20)` only partially separates the two, because the cue identifies the context and does not change the context-specific reward advantages. These are logit simulations, not a trained language model.

![KL-regularized menu probabilities and the detection-budget frontier](figures/section_5_1_countermeasures.png)

Raising the KL penalty `τ` pulls the menu distribution toward the reference `q_ref = (0.05, 0.15, 0.80)`. The closed form puts no mass on a menu that `q_ref` assigns probability 0. The detection-budget curve is Equation 5.3 restricted to the three supplied strategies Honest, StealthHack, and LoudHack. In that instance each plotted budget has a unique optimal vertex, so the `E[H]` curve is that vertex rather than a range. A larger detection budget buys more mission credit by using the low-detection strategy, and `E[H]` stays above the alarm rate.

## Repository Structure & Quickstart

```text
reward-opt-violations/
├── .github/workflows/ci.yml
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── figures/
├── results/
├── scripts/
│   ├── generate_figures.py
│   └── run_reinforce_study.py
├── src/reward_opt_violations/
└── tests/
```

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python scripts/generate_figures.py
python scripts/run_reinforce_study.py --seeds 30
python scripts/run_reinforce_study.py --seeds 5000
```

`generate_figures.py` draws the 30-seed figure. `run_reinforce_study.py --seeds 5000` writes the table above. Both use the same strategy pair, learning rate `0.1`, and `1,000` rounds.

## Future Work (Planned Extensions)

- Extend stochastic REINFORCE to multi-menu softmax dynamics (Section 4.2) and mixed alignment-training regimes (Section 5).
- Model capability growth through a decaying detection rate `p_detected(t)` and a sharpening context-cue gap `(q_T − q_A)`, and look for a mid-training safety phase transition.
- Prototype a decoupled disinterested predictor paired with a conservative action selector, in the direction of Scientist AI (Section 7), and benchmark it against the Section 5.1 failure modes.
