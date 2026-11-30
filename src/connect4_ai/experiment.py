"""Run the reproducible parameter and baseline comparison experiment."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from .agents import AlphaBetaAgent, QLearningAgent, RandomAgent, TacticalAgent
from .evaluation import evaluate
from .training import train_self_play


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=50_000)
    parser.add_argument("--eval-games", type=int, default=200)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    parser.add_argument("--decay-fractions", type=float, nargs="+", default=[0.25, 0.6, 1.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 21, 42])
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--alpha-beta-depth", type=int, default=2)
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--quick",
        action="store_true",
        help="smoke test: one configuration, 1,000 episodes, 20 evaluation games",
    )
    return parser


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(evaluation_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in evaluation_rows:
        groups.setdefault((str(row["run_id"]), str(row["opponent"])), []).append(row)
    summary: list[dict[str, object]] = []
    for (run_id, opponent), rows in sorted(groups.items()):
        counts = Counter(str(row["outcome"]) for row in rows)
        total = len(rows)
        first = rows[0]
        summary.append(
            {
                "run_id": run_id,
                "opponent": opponent,
                "alpha": first["alpha"],
                "decay_fraction": first["decay_fraction"],
                "seed": first["seed"],
                "games": total,
                "wins": counts["win"],
                "draws": counts["draw"],
                "losses": counts["loss"],
                "win_rate": counts["win"] / total,
                "draw_rate": counts["draw"] / total,
                "loss_rate": counts["loss"] / total,
                "average_moves": statistics.mean(float(row["moves"]) for row in rows),
            }
        )
    return summary


def _plot(run_dir: Path, checkpoint_rows: list[dict[str, object]], summary: list[dict[str, object]]) -> str:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return "Matplotlib not installed; CSV and JSON results were still created."

    figure, axis = plt.subplots(figsize=(9, 5))
    curves: dict[str, dict[int, list[float]]] = {}
    for row in checkpoint_rows:
        curve = curves.setdefault(str(row["opponent"]), {})
        curve.setdefault(int(row["episode"]), []).append(float(row["win_rate"]))
    for opponent, curve in curves.items():
        episodes = sorted(curve)
        axis.plot(episodes, [statistics.mean(curve[episode]) for episode in episodes],
                  marker="o", label=opponent)
    axis.set(title="Greedy evaluation during training", xlabel="Training episodes", ylabel="Mean win rate")
    axis.set_ylim(0, 1.02)
    axis.legend()
    figure.tight_layout()
    figure.savefig(run_dir / "learning_curves.png", dpi=160)
    plt.close(figure)

    labels = [f"{row['run_id']}\n{row['opponent']}" for row in summary]
    figure, axis = plt.subplots(figsize=(max(9, len(labels) * 0.55), 5))
    axis.bar(range(len(summary)), [float(row["win_rate"]) for row in summary])
    axis.set(title="Q-learning evaluation win rates", ylabel="Win rate", xticks=range(len(labels)))
    axis.set_xticklabels(labels, rotation=75, ha="right", fontsize=7)
    axis.set_ylim(0, 1)
    figure.tight_layout()
    figure.savefig(run_dir / "evaluation_win_rates.png", dpi=160)
    plt.close(figure)
    return "Created learning_curves.png and evaluation_win_rates.png."


def _run_configuration(task: tuple[Path, argparse.Namespace, float, float, int]):
    models_dir, args, alpha, decay, seed = task
    run_id = f"a{alpha:g}_d{decay:g}_s{seed}"
    parameters = {"run_id": run_id, "alpha": alpha, "decay_fraction": decay, "seed": seed}
    agent = QLearningAgent(alpha=alpha, gamma=args.gamma, epsilon=args.epsilon_start,
                           rng=random.Random(seed))
    checkpoints = tuple(sorted({0, args.episodes // 5, args.episodes // 2, args.episodes}))
    checkpoint_rows = []
    final_games = []
    evaluation_seconds = 0.0

    def record_checkpoint(episode: int) -> None:
        nonlocal evaluation_seconds
        started = time.perf_counter()
        opponents = {
            "random": RandomAgent(random.Random(seed + 1_000)),
            "tactical": TacticalAgent(random.Random(seed + 2_000)),
            f"alpha_beta_d{args.alpha_beta_depth}": AlphaBetaAgent(args.alpha_beta_depth),
        }
        for index, (name, opponent) in enumerate(opponents.items()):
            # Evaluation reads the table and has its own RNG, leaving training unchanged.
            subject = QLearningAgent(q=agent.q, rng=random.Random(seed + 10_000 + index))
            records = evaluate(subject, opponent, args.eval_games)
            counts = Counter(record.outcome for record in records)
            checkpoint_rows.append({
                **parameters, "episode": episode, "opponent": name, "games": len(records),
                "wins": counts["win"], "draws": counts["draw"], "losses": counts["loss"],
                "win_rate": counts["win"] / len(records),
            })
            if episode == args.episodes:
                final_games.extend({**parameters, "opponent": name, **record.as_dict()} for record in records)
        evaluation_seconds += time.perf_counter() - started

    started = time.perf_counter()
    metrics = train_self_play(
        agent, args.episodes, epsilon_start=args.epsilon_start, epsilon_end=args.epsilon_end,
        decay_fraction=decay, log_every=max(1, args.episodes // 100),
        checkpoints=checkpoints, on_checkpoint=record_checkpoint,
    )
    elapsed = time.perf_counter() - started - evaluation_seconds
    agent.save(models_dir / f"{run_id}.json", {"episodes": args.episodes, "seed": seed, "decay_fraction": decay})
    training_rows = [{**parameters, **metric.as_dict()} for metric in metrics]
    timing = {
        **parameters, "episodes": args.episodes, "training_seconds": elapsed,
        "q_entries": len(agent.q), "nonzero_q_entries": sum(value != 0.0 for value in agent.q.values()),
    }
    return run_id, training_rows, final_games, checkpoint_rows, timing


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.quick:
        args.episodes = 1_000
        args.eval_games = 20
        args.learning_rates = [0.1]
        args.decay_fractions = [0.6]
        args.seeds = [args.seeds[0]]
    if args.eval_games < 2 or args.eval_games % 2:
        raise SystemExit("--eval-games must be even and at least 2")
    if min(args.episodes, args.workers, args.alpha_beta_depth) < 1:
        raise SystemExit("--episodes, --workers, and --alpha-beta-depth must be positive")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_root / f"run_{stamp}"
    models_dir = run_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config["output_root"] = str(config["output_root"])
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    training_rows: list[dict[str, object]] = []
    evaluation_rows: list[dict[str, object]] = []
    timing_rows: list[dict[str, object]] = []
    combinations = list(itertools.product(args.learning_rates, args.decay_fractions, args.seeds))

    checkpoint_rows: list[dict[str, object]] = []
    tasks = [(models_dir, args, alpha, decay, seed) for alpha, decay, seed in combinations]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = map(_run_configuration, tasks) if args.workers == 1 else pool.map(_run_configuration, tasks)
        for index, (run_id, training, final, checkpoints, timing) in enumerate(results, start=1):
            print(f"[{index}/{len(tasks)}] Finished {run_id}", flush=True)
            training_rows.extend(training)
            evaluation_rows.extend(final)
            checkpoint_rows.extend(checkpoints)
            timing_rows.append(timing)

    summary = _summarize(evaluation_rows)
    _write_csv(run_dir / "training_metrics.csv", training_rows)
    _write_csv(run_dir / "evaluation_games.csv", evaluation_rows)
    _write_csv(run_dir / "evaluation_summary.csv", summary)
    _write_csv(run_dir / "training_timing.csv", timing_rows)
    _write_csv(run_dir / "checkpoint_summary.csv", checkpoint_rows)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_message = _plot(run_dir, checkpoint_rows, summary)
    print(f"Results saved to {run_dir}")
    print(plot_message)


if __name__ == "__main__":
    main()
