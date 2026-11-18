"""Join comparable deterministic L2 and stochastic energy scores."""

import argparse
import csv
from pathlib import Path


def load_rows(path, value_column):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"window_steps", "lead_day", value_column}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError(f"{path} does not contain {sorted(required)}")
    return {
        (int(row["window_steps"]), int(row["lead_day"])): float(
            row[value_column]
        )
        for row in rows
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deterministic", type=Path, required=True)
    parser.add_argument("--stochastic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    deterministic = load_rows(args.deterministic, "mean_l2")
    stochastic = load_rows(args.stochastic, "mean_energy_score")
    if deterministic.keys() != stochastic.keys():
        missing_det = sorted(stochastic.keys() - deterministic.keys())
        missing_stoch = sorted(deterministic.keys() - stochastic.keys())
        raise RuntimeError(
            "Score grids do not match. "
            f"Missing deterministic={missing_det[:5]}, "
            f"missing stochastic={missing_stoch[:5]}"
        )

    rows = []
    for window_steps, lead_day in sorted(deterministic):
        det = deterministic[(window_steps, lead_day)]
        stoch = stochastic[(window_steps, lead_day)]
        rows.append(
            {
                "window_steps": window_steps,
                "window_days": window_steps / 12,
                "lead_day": lead_day,
                "deterministic_mean_score": det,
                "stochastic_mean_energy_score": stoch,
                "stochastic_minus_deterministic": stoch - det,
                "stochastic_improvement_percent": (
                    100.0 * (det - stoch) / det if det != 0.0 else 0.0
                ),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} matched comparison rows to {args.output}")
    for row in rows:
        if row["lead_day"] == 30:
            print(
                f"Window {row['window_steps']}: day-30 stochastic "
                f"improvement={row['stochastic_improvement_percent']:.2f}%"
            )


if __name__ == "__main__":
    main()
