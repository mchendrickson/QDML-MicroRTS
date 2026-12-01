"""Compare selected policies against MicroRTS opponents and summarize results."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from game import Game, GameConfig
from recorder import GameRecorder
from neuroevolution_dns.convlstm_agent import ConvLSTMAgent


_OUTCOME_SCORES = {"win": 1.0, "draw": 0.0, "loss": -1.0}


def _save_gif(frames, path, step_speed):
    if not frames:
        return
    images = [Image.fromarray(frame) for frame in frames]
    duration = max(1, round(1000 / max(step_speed, 1)))
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0,
    )


def _summarize_matches(matches, metric_names):
    outcome_counts = {
        outcome: sum(match["outcome"] == outcome for match in matches)
        for outcome in ("win", "draw", "loss")
    }
    match_count = len(matches)
    summary = {
        "matches": match_count,
        "candidate_wins": outcome_counts["win"],
        "candidate_draws": outcome_counts["draw"],
        "candidate_losses": outcome_counts["loss"],
        "win_rate": outcome_counts["win"] / match_count,
        "draw_rate": outcome_counts["draw"] / match_count,
        "loss_rate": outcome_counts["loss"] / match_count,
        "mean_win_loss": float(np.mean([match["win_loss"] for match in matches])),
    }
    summary["mean_metrics"] = {
        name: float(np.mean([match["metrics"][name] for match in matches]))
        for name in metric_names
    }
    return summary


def compare_candidates(
    problem,
    population,
    candidate_indices,
    opponent_names,
    opponents,
    videos_dir=None,
    step_speed=30.0,
):
    """Evaluate selected policies against each opponent and return JSON-safe data."""
    candidate_indices = [int(index) for index in candidate_indices]
    opponent_names = list(opponent_names)
    opponents = list(opponents)
    if not candidate_indices:
        raise ValueError("at least one candidate is required")
    if len(opponent_names) != len(opponents) or not opponents:
        raise ValueError("opponent_names and opponents must contain the same nonzero count")
    if len(set(opponent_names)) != len(opponent_names):
        raise ValueError("opponent_names must be unique")
    if len(set(candidate_indices)) != len(candidate_indices):
        raise ValueError("candidate_indices must be unique")
    if any(index < 0 or index >= len(population) for index in candidate_indices):
        raise ValueError("candidate index is outside the population")

    videos_path = Path(videos_dir) if videos_dir is not None else None
    if videos_path is not None:
        videos_path.mkdir(parents=True, exist_ok=True)

    metrics = problem.diversity_evaluator.metrics
    metric_names = [metric.name for metric in metrics]
    if len(set(metric_names)) != len(metric_names):
        raise ValueError("diversity metric names must be unique")
    if population.evals.shape[1] - 1 != len(metric_names):
        raise ValueError("population descriptors do not match the configured metrics")

    results = []
    for candidate_index in candidate_indices:
        evaluation = population.evals[candidate_index].detach().cpu()
        descriptor_values = evaluation[1:].tolist()
        candidate = {
            "index": candidate_index,
            "fitness": float(evaluation[0].item()),
            "descriptors": {
                name: float(value)
                for name, value in zip(metric_names, descriptor_values)
            },
            "opponents": {},
        }

        for opponent_name, opponent in zip(opponent_names, opponents):
            policy = problem.parameterize_net(population.values[candidate_index])
            agent = ConvLSTMAgent(
                policy=policy,
                device=problem._get_evaluation_device(),
            )
            frames = []
            recorder = GameRecorder()
            game = Game(
                agent,
                opponent,
                problem.game.map_path,
                GameConfig(
                    render=False,
                    verbose=False,
                    max_steps=problem.game.config.max_steps,
                ),
            )
            winner = game.play(
                recorder=recorder,
                frame_callback=frames.append if videos_path is not None else None,
            )
            trajectory = recorder.trajectories(winner)[0]
            metric_scores = {
                metric.name: float(metric.score(trajectory))
                for metric in metrics
            }
            if winner == 0:
                outcome = "win"
            elif winner == 1:
                outcome = "loss"
            elif winner is None:
                outcome = "draw"
            else:
                raise ValueError(f"Unexpected game winner: {winner!r}")

            opponent_result = {
                "outcome": outcome,
                "win_loss": _OUTCOME_SCORES[outcome],
                "metrics": metric_scores,
            }
            candidate["opponents"][opponent_name] = opponent_result

            if videos_path is not None:
                video_name = f"candidate_{candidate_index}_{opponent_name}.gif"
                video_path = videos_path / video_name
                _save_gif(frames, video_path, step_speed)
                if frames:
                    opponent_result["video"] = str(video_path)

        candidate["summary"] = _summarize_matches(
            list(candidate["opponents"].values()),
            metric_names,
        )
        results.append(candidate)

    opponent_summaries = {
        opponent_name: _summarize_matches(
            [
                candidate["opponents"][opponent_name]
                for candidate in results
            ],
            metric_names,
        )
        for opponent_name in opponent_names
    }

    descriptors = population.evals[candidate_indices, 1:].detach().cpu()
    if len(candidate_indices) > 1:
        descriptor_distances = np.linalg.norm(
            descriptors[:, None, :].numpy()
            - descriptors[None, :, :].numpy(),
            axis=2,
        )
        mean_descriptor_distance = float(
            descriptor_distances[
                np.triu_indices(len(candidate_indices), k=1)
            ].mean()
        )
    else:
        descriptor_distances = np.zeros((1, 1), dtype=np.float32)
        mean_descriptor_distance = 0.0

    return {
        "schema_version": 2,
        "metadata": {
            "map_path": str(problem.game.map_path),
            "max_steps": int(problem.game.config.max_steps),
            "candidate_count": len(results),
            "opponent_names": opponent_names,
            "metric_names": metric_names,
        },
        "candidates": results,
        "opponents": opponent_summaries,
        "descriptor_distance_matrix": descriptor_distances.tolist(),
        "mean_descriptor_distance": mean_descriptor_distance,
    }


def save_comparison(path, comparison):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
