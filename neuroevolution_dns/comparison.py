"""Post-training candidate comparison against multiple MicroRTS opponents."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from game import Game, GameConfig
from recorder import GameRecorder
from neuroevolution_dns.convlstm_agent import ConvLSTMAgent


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


def compare_candidates(
    problem,
    population,
    candidate_indices,
    opponent_names,
    opponents,
    videos_dir=None,
    step_speed=30.0,
):
    """Evaluate selected policies against every opponent and return JSON-safe data."""
    videos_path = Path(videos_dir) if videos_dir is not None else None
    if videos_path is not None:
        videos_path.mkdir(parents=True, exist_ok=True)

    metrics = problem.diversity_evaluator.metrics
    results = []
    for candidate_index in candidate_indices:
        candidate = {
            "index": int(candidate_index),
            "fitness": float(population.evals[candidate_index, 0].item()),
            "opponents": {},
        }
        parameters = population.values[candidate_index]

        for opponent_name, opponent in zip(opponent_names, opponents):
            policy = problem.parameterize_net(parameters)
            agent = ConvLSTMAgent(policy=policy,
                                #   device=problem.policy_device
                                device=problem._get_evaluation_device()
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
            outcome = "win" if winner == 0 else "loss" if winner == 1 else "draw"
            opponent_result = {
                "outcome": outcome,
                "win_loss": float(metric_scores.get("WinLoss", 0.0)),
                "metrics": metric_scores,
            }
            candidate["opponents"][opponent_name] = opponent_result

            if videos_path is not None:
                video_name = f"candidate_{candidate_index}_{opponent_name}.gif"
                _save_gif(frames, videos_path / video_name, step_speed)
                opponent_result["video"] = str(videos_path / video_name)

        results.append(candidate)

    summary = {}
    for opponent_name in opponent_names:
        outcomes = [
            candidate["opponents"][opponent_name]["outcome"]
            for candidate in results
        ]
        summary[opponent_name] = {
            "candidate_wins": outcomes.count("win"),
            "candidate_draws": outcomes.count("draw"),
            "candidate_losses": outcomes.count("loss"),
            "defeated_by_least_candidates": outcomes.count("loss")
            == min(
                [
                    sum(
                        candidate["opponents"][name]["outcome"] == "loss"
                        for candidate in results
                    )
                    for name in opponent_names
                ]
            ),
        }

    descriptors = population.evals[candidate_indices, 1:].detach().cpu()
    if len(candidate_indices) > 1:
        descriptor_distances = np.asarray(
            np.linalg.norm(
                descriptors[:, None, :].numpy()
                - descriptors[None, :, :].numpy(),
                axis=2,
            )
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
        "candidates": results,
        "opponents": summary,
        "descriptor_distance_matrix": descriptor_distances.tolist(),
        "mean_descriptor_distance": mean_descriptor_distance,
    }


def save_comparison(path, comparison):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
