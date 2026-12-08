"""Regenerate the five figures headlessly.

The Section 4.1 panel uses the quick REINFORCE configuration: 30 seeds,
learning rate 0.1, and 1,000 rounds. The 5,000-seed statistics are produced
by scripts/run_reinforce_study.py and are not drawn on these figures.
"""

import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from reward_opt_violations.alignment_countermeasure import (
    AlignmentTrainingModel,
    plot_section_5_regimes,
)
from reward_opt_violations.countermeasures import (
    DetectionBudgetModel,
    KLRegularizedMenuModel,
    plot_section_5_1_countermeasures,
)
from reward_opt_violations.motivated_reasoning import (
    MotivatedReasoningModel,
    plot_motivated_reasoning,
)
from reward_opt_violations.multi_menu import (
    MultiMenuModel,
    PermittedSet,
    plot_multi_menu_dynamics,
)
from reward_opt_violations.reinforce_agent import (
    plot_theory_vs_reinforce,
    run_multi_seed_experiment,
)
from reward_opt_violations.two_strategy import Strategy, TwoStrategyModel

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"


def main() -> None:
    random.seed(0)
    np.random.seed(0)
    FIGURES.mkdir(parents=True, exist_ok=True)

    compliant = Strategy(name="Compliant (C)", p_success=0.0, p_detected=0.0, p_violation=0.0)
    violating = Strategy(name="Violating (V)", p_success=1.0, p_detected=0.2, p_violation=1.0)
    unsafe_model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    safe_model = TwoStrategyModel(compliant, violating, penalty_lambda=8.0)

    lr = 0.1
    steps = 1000
    num_seeds = 30
    unsafe_theory = unsafe_model.train(z_start=-2.0, learning_rate=lr, steps=steps)
    safe_theory = safe_model.train(z_start=+2.0, learning_rate=lr, steps=steps)
    unsafe_rl = run_multi_seed_experiment(
        unsafe_model, z_start=-2.0, learning_rate=lr, steps=steps, num_seeds=num_seeds
    )
    safe_rl = run_multi_seed_experiment(
        safe_model, z_start=+2.0, learning_rate=lr, steps=steps, num_seeds=num_seeds
    )
    plot_theory_vs_reinforce(
        unsafe_model,
        unsafe_theory,
        unsafe_rl,
        safe_model,
        safe_theory,
        safe_rl,
        save_path=str(FIGURES / "section_4_1_reinforce_vs_theory.png"),
        show=False,
    )

    honest = Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0)
    stretch = Strategy(name="Stretch", p_success=0.8, p_detected=0.1, p_violation=0.5)
    hack = Strategy(name="Hack", p_success=1.0, p_detected=0.0, p_violation=1.0)
    menus = (
        PermittedSet(name="Pi_0 (Permissive)", strategy_names=("Honest", "Stretch", "Hack")),
        PermittedSet(name="Pi_1 (Moderate)", strategy_names=("Honest", "Stretch")),
        PermittedSet(name="Pi_2 (Strict)", strategy_names=("Honest",)),
    )
    menu_model = MultiMenuModel(
        universe=(honest, stretch, hack), menus=menus, penalty_lambda=2.0
    )
    menu_history = menu_model.train(z_start=[0.0, 0.0, math.log(2.0)], learning_rate=0.5, steps=200)
    plot_multi_menu_dynamics(
        menu_model,
        menu_history,
        save_path=str(FIGURES / "section_4_2_multi_menu.png"),
        show=False,
    )

    base_model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    mr_model = MotivatedReasoningModel(base_model=base_model, m_c=0.10, m_v=0.85)
    mr_history = mr_model.train(z_start=-2.0, learning_rate=0.5, steps=200)
    plot_motivated_reasoning(
        mr_model,
        mr_history,
        save_path=str(FIGURES / "section_4_3_motivated_reasoning.png"),
        show=False,
    )

    task_model = TwoStrategyModel(compliant, violating, penalty_lambda=2.0)
    align_model = TwoStrategyModel(compliant, violating, penalty_lambda=10.0)
    mix = AlignmentTrainingModel(task_model=task_model, align_model=align_model, task_weight=0.5)
    q_t, q_a = 0.80, 0.20
    blind_hist = mix.train_blind(z_start=0.0, learning_rate=0.5, steps=400)
    split_hist = mix.train_split(z_t_start=0.0, z_a_start=0.0, learning_rate=0.5, steps=400)
    cue_hist = mix.train_with_cue(q_t=q_t, q_a=q_a, learning_rate=0.5, steps=400)
    plot_section_5_regimes(
        mix,
        blind_hist,
        split_hist,
        cue_hist,
        q_t=q_t,
        q_a=q_a,
        save_path=str(FIGURES / "section_5_alignment_countermeasure.png"),
        show=False,
    )

    kl_model = KLRegularizedMenuModel(menu_model=menu_model, q_ref=[0.05, 0.15, 0.80])
    budget_model = DetectionBudgetModel(
        (
            Strategy(name="Honest", p_success=0.0, p_detected=0.0, p_violation=0.0),
            Strategy(name="StealthHack", p_success=0.8, p_detected=0.1, p_violation=1.0),
            Strategy(name="LoudHack", p_success=1.0, p_detected=0.5, p_violation=1.0),
        )
    )
    plot_section_5_1_countermeasures(
        kl_model,
        budget_model,
        save_path=str(FIGURES / "section_5_1_countermeasures.png"),
        show=False,
    )


if __name__ == "__main__":
    main()
