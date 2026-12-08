"""Write a machine-readable Section 4.1 REINFORCE report.

The quick configuration is 30 seeds. The full configuration is seeds 0-4999:

    python scripts/run_reinforce_study.py --seeds 30
    python scripts/run_reinforce_study.py --seeds 5000
"""

import argparse
from pathlib import Path

from reward_opt_violations import reinforce_agent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5000)
    parser.add_argument("--initial-seed", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    output = args.output or root / "results" / f"section_4_1_reinforce_{args.seeds}.json"
    report = reinforce_agent.write_section_4_1_report(
        output,
        num_seeds=args.seeds,
        initial_seed=args.initial_seed,
        learning_rate=args.learning_rate,
        steps=args.steps,
    )
    weak = report["weak_fine"]
    strong = report["strong_fine"]
    print(f"Wrote {output}")
    print(
        f"weak  mean={weak['final_mean_p_v']:.5f} "
        f"median={weak['final_median_p_v']:.5f} "
        f"sd={weak['final_population_std_ddof0']:.5f}"
    )
    print(
        f"strong mean={strong['final_mean_p_v']:.5f} "
        f"median={strong['final_median_p_v']:.5f} "
        f"sd={strong['final_population_std_ddof0']:.5f}"
    )


if __name__ == "__main__":
    main()
