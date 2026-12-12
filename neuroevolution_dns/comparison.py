"""Compare selected policies against MicroRTS opponents and summarize results."""
from copy import deepcopy
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn.utils import vector_to_parameters

from game import Game, GameConfig
from recorder import GameRecorder
from neuroevolution_dns.convlstm_agent import ConvLSTMAgent
from neuroevolution_dns.convlstm_policy import ConvLSTMPolicy
from neuroevolution_dns.convlstm_problem import SELF_PLAY_OPPONENT
from neuroevolution_dns.ray_support import is_ray_memory_error


_OUTCOME_SCORES = {"win": 1.0, "draw": 0.0, "loss": -1.0}


def _sample_other_candidate(candidate_index, population_size):
    if population_size < 2:
        raise ValueError("self-play comparison requires at least two candidates")
    other_index = int(torch.randint(population_size - 1, ()).item())
    return other_index + (other_index >= candidate_index)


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


def _play_match(game, map_path, metrics, video_path, step_speed):
    frames = [] if video_path is not None else None
    recorder = GameRecorder()
    winner = game.play(
        recorder=recorder,
        frame_callback=frames.append if frames is not None else None,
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

    map_result = {
        "map_path": str(map_path),
        "outcome": outcome,
        "win_loss": _OUTCOME_SCORES[outcome],
        "metrics": metric_scores,
        "game_steps": int(trajectory.num_steps),
    }
    if video_path is not None:
        _save_gif(frames, video_path, step_speed)
        if frames:
            map_result["video"] = str(video_path)
    return map_result


class ComparisonEvaluationWorker:
    """Run comparison games with reusable environments per map and opponent."""

    def __init__(
        self,
        map_paths,
        max_steps,
        opponents,
        metrics,
        device,
        hidden_dim=16,
    ):
        torch.set_num_threads(1)
        self.map_paths = tuple(map_paths)
        self.opponents = tuple(opponents)
        self.metrics = deepcopy(metrics)
        self.device = torch.device(device)
        self.hidden_dim = int(hidden_dim)
        self.games = {
            (map_index, opponent_index): Game(
                None,
                None,
                map_path,
                GameConfig(render=False, verbose=False, max_steps=max_steps),
                reuse_env=True,
            )
            for map_index, map_path in enumerate(self.map_paths)
            for opponent_index in range(len(self.opponents))
        }

    def evaluate(
        self,
        candidate_values,
        partner_values,
        opponent_index,
        map_index,
        video_path,
        step_speed,
    ):
        game = self.games[(map_index, opponent_index)]
        candidate_policy = self._parameterize(candidate_values)
        game.p0 = ConvLSTMAgent(candidate_policy, device=self.device)
        opponent = self.opponents[opponent_index]
        if opponent is None:
            if partner_values is None:
                raise ValueError("self-play comparisons require partner parameters")
            partner_policy = self._parameterize(partner_values)
            game.p1 = ConvLSTMAgent(partner_policy, device=self.device)
        else:
            game.p1 = opponent
        return _play_match(
            game,
            self.map_paths[map_index],
            self.metrics,
            video_path,
            step_speed,
        )

    def _parameterize(self, values):
        policy = ConvLSTMPolicy(input_dim=29, hidden_dim=self.hidden_dim).to(self.device)
        vector_to_parameters(
            torch.as_tensor(values, dtype=torch.float32, device=self.device),
            policy.parameters(),
        )
        return policy


def _report_comparison_progress(completed, total, started, videos_enabled):
    remaining = total - completed
    elapsed = time.monotonic() - started
    estimated_remaining = (
        elapsed * remaining / completed
        if completed
        else 0.0
    )
    progress_interval = max(1, (total + 9) // 10)
    if completed != total and completed % progress_interval:
        return
    message = (
        f"comparison progress: {completed}/{total} games complete; "
        f"{remaining} games remaining; ETA {estimated_remaining:.0f}s"
    )
    if videos_enabled:
        message += f"; {remaining} GIF jobs remaining"
    if getattr(sys.stdout, "isatty", lambda: False)():
        ending = "\n" if completed == total else ""
        print(f"\r{message}\033[K", end=ending, flush=True)
    else:
        print(message, flush=True)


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
    game_steps = [
        int(match["game_steps"])
        for match in matches
        if match.get("game_steps") is not None
    ]
    summary["mean_game_steps"] = (
        float(np.mean(game_steps)) if game_steps else None
    )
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
    num_actors=0,
    num_gpus_per_actor=None,
    comparison_map_paths=None,
):
    """Evaluate selected policies and report progress as comparison games finish."""
    candidate_indices = [int(index) for index in candidate_indices]
    opponent_names = list(opponent_names)
    opponents = list(opponents)
    if num_actors is None or int(num_actors) < 0:
        raise ValueError("num_actors must be a non-negative integer")
    num_actors = int(num_actors)
    if num_gpus_per_actor is not None and (
        float(num_gpus_per_actor) <= 0 or num_actors == 0
    ):
        raise ValueError(
            "num_gpus_per_actor must be positive and requires num_actors > 0"
        )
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
    map_paths = list(
        getattr(problem, "map_paths", (problem.game.map_path,))
    )
    if not map_paths:
        raise ValueError("at least one map is required")
    if comparison_map_paths is not None:
        selected_map_paths = [str(path) for path in comparison_map_paths]
        if not selected_map_paths:
            raise ValueError("comparison_map_paths must contain at least one map")
        if len(set(selected_map_paths)) != len(selected_map_paths):
            raise ValueError("comparison_map_paths must not contain duplicates")
        unavailable_maps = [path for path in selected_map_paths if path not in map_paths]
        if unavailable_maps:
            raise ValueError(
                "comparison maps must be part of the configured training maps: "
                + ", ".join(unavailable_maps)
            )
        map_paths = selected_map_paths
    if len(set(metric_names)) != len(metric_names):
        raise ValueError("diversity metric names must be unique")
    if population.evals.shape[1] - 1 != len(metric_names):
        raise ValueError("population descriptors do not match the configured metrics")

    results_by_index = {}
    jobs = []
    parameter_indices = set(candidate_indices)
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
            "opponents": {
                name: {"maps": [None] * len(map_paths)}
                for name in opponent_names
            },
        }
        results_by_index[candidate_index] = candidate
        for opponent_index, (opponent_name, opponent) in enumerate(
            zip(opponent_names, opponents)
        ):
            partner_index = (
                _sample_other_candidate(candidate_index, len(population))
                if opponent is SELF_PLAY_OPPONENT
                else None
            )
            if partner_index is not None:
                parameter_indices.add(partner_index)
            for map_index, map_path in enumerate(map_paths):
                video_path = None
                if videos_path is not None:
                    video_name = (
                        f"candidate_{candidate_index}_{opponent_name}_"
                        f"{Path(map_path).stem}.gif"
                    )
                    video_path = str(videos_path / video_name)
                jobs.append(
                    {
                        "candidate_index": candidate_index,
                        "opponent_index": opponent_index,
                        "map_index": map_index,
                        "partner_index": partner_index,
                        "video_path": video_path,
                    }
                )

    population_values = {
        index: population.values[index].detach().cpu()
        for index in parameter_indices
    }
    started = time.monotonic()
    total_games = len(jobs)
    completed_games = 0
    print(
        f"starting comparison: 0/{total_games} games complete; "
        f"{total_games} games remaining; "
        f"GIF recording {'enabled' if videos_path is not None else 'disabled'}; "
        f"workers={num_actors or 1}"
        + (
            f"; {total_games} GIF jobs remaining"
            if videos_path is not None
            else ""
        ),
        flush=True,
    )

    def store_result(job, map_result):
        candidate = results_by_index[job["candidate_index"]]
        opponent_name = opponent_names[job["opponent_index"]]
        if job["partner_index"] is not None:
            map_result["self_play_opponent_index"] = job["partner_index"]
        candidate["opponents"][opponent_name]["maps"][job["map_index"]] = map_result

    completed_job_indices = set()
    active_actor_count = num_actors
    if num_actors:
        import ray

        while active_actor_count:
            owns_ray = not ray.is_initialized()
            workers = []
            retry_actor_count = None
            try:
                if owns_ray:
                    ray.init(include_dashboard=False, log_to_driver=False)
                available_cpus = int(ray.cluster_resources().get("CPU", 0))
                if active_actor_count > available_cpus:
                    raise ValueError(
                        f"requested {active_actor_count} comparison actors but Ray has "
                        f"{available_cpus} CPU resources"
                    )
                worker_options = {"num_cpus": 1}
                if num_gpus_per_actor is not None:
                    available_gpus = ray.cluster_resources().get("GPU", 0.0)
                    required_gpus = float(num_gpus_per_actor) * active_actor_count
                    if required_gpus > available_gpus:
                        raise ValueError(
                            f"requested {required_gpus:g} comparison GPU resources "
                            f"but Ray has {available_gpus:g}"
                        )
                    worker_options["num_gpus"] = float(num_gpus_per_actor)
                worker_config = {
                    "map_paths": map_paths,
                    "max_steps": problem.game.config.max_steps,
                    "opponents": [
                        None if opponent is SELF_PLAY_OPPONENT else opponent
                        for opponent in opponents
                    ],
                    "metrics": metrics,
                    "device": str(problem.device),
                    "hidden_dim": getattr(problem, "hidden_dim", 16),
                }
                remote_worker = ray.remote(ComparisonEvaluationWorker)
                workers = [
                    remote_worker.options(**worker_options).remote(**worker_config)
                    for _ in range(active_actor_count)
                ]
                workers_by_map = [[] for _ in map_paths]
                if active_actor_count >= len(map_paths):
                    for worker_index, worker in enumerate(workers):
                        workers_by_map[worker_index % len(map_paths)].append(worker)
                else:
                    for map_index in range(len(map_paths)):
                        workers_by_map[map_index].append(
                            workers[map_index % active_actor_count]
                        )

                parameter_refs = {
                    index: ray.put(values)
                    for index, values in population_values.items()
                }
                pending = {}
                dispatch_counts = [0] * len(map_paths)
                for job_index, job in enumerate(jobs):
                    if job_index in completed_job_indices:
                        continue
                    partner_ref = (
                        parameter_refs[job["partner_index"]]
                        if job["partner_index"] is not None
                        else None
                    )
                    map_index = job["map_index"]
                    map_workers = workers_by_map[map_index]
                    worker = map_workers[
                        dispatch_counts[map_index] % len(map_workers)
                    ]
                    dispatch_counts[map_index] += 1
                    result_ref = worker.evaluate.remote(
                        parameter_refs[job["candidate_index"]],
                        partner_ref,
                        job["opponent_index"],
                        map_index,
                        job["video_path"],
                        step_speed,
                    )
                    pending[result_ref] = (job_index, job)

                while pending:
                    ready, _ = ray.wait(list(pending), num_returns=1)
                    result_ref = ready[0]
                    job_index, job = pending.pop(result_ref)
                    store_result(job, ray.get(result_ref))
                    completed_job_indices.add(job_index)
                    completed_games += 1
                    _report_comparison_progress(
                        completed_games,
                        total_games,
                        started,
                        videos_path is not None,
                    )
            except ray.exceptions.RayError as error:
                if not is_ray_memory_error(error, ray):
                    raise
                if getattr(sys.stdout, "isatty", lambda: False)():
                    print(flush=True)
                retry_actor_count = (
                    active_actor_count // 2
                    if active_actor_count > 1
                    else 0
                )
                next_mode = (
                    f"{retry_actor_count} workers"
                    if retry_actor_count
                    else "serial execution"
                )
                print(
                    "Ray memory pressure during comparison; "
                    f"retrying unfinished games with {next_mode}",
                    flush=True,
                )
            finally:
                for worker in workers:
                    ray.kill(worker)
                if owns_ray and ray.is_initialized():
                    ray.shutdown()

            if retry_actor_count is None:
                break
            active_actor_count = retry_actor_count
            gc.collect()
            time.sleep(2)

    if not num_actors or active_actor_count == 0:
        for job_index, job in enumerate(jobs):
            if job_index in completed_job_indices:
                continue
            candidate_index = job["candidate_index"]
            partner_index = job["partner_index"]
            policy = deepcopy(
                problem.parameterize_net(population_values[candidate_index])
            )
            agent = ConvLSTMAgent(
                policy=policy,
                device=problem._get_evaluation_device(),
            )
            if partner_index is not None:
                partner_policy = deepcopy(
                    problem.parameterize_net(population_values[partner_index])
                )
                game_opponent = ConvLSTMAgent(
                    policy=partner_policy,
                    device=problem._get_evaluation_device(),
                )
            else:
                game_opponent = opponents[job["opponent_index"]]
            map_path = map_paths[job["map_index"]]
            game = Game(
                agent,
                game_opponent,
                map_path,
                GameConfig(
                    render=False,
                    verbose=False,
                    max_steps=problem.game.config.max_steps,
                ),
            )
            store_result(
                job,
                _play_match(
                    game,
                    map_path,
                    metrics,
                    job["video_path"],
                    step_speed,
                ),
            )
            completed_job_indices.add(job_index)
            completed_games += 1
            _report_comparison_progress(
                completed_games,
                total_games,
                started,
                videos_path is not None,
            )

    results = []
    for candidate in results_by_index.values():
        for opponent_name in opponent_names:
            map_results = candidate["opponents"][opponent_name]["maps"]
            if any(map_result is None for map_result in map_results):
                raise RuntimeError("comparison did not return every game result")
            opponent_result = _summarize_matches(map_results, metric_names)
            opponent_result["maps"] = map_results
            candidate["opponents"][opponent_name] = opponent_result
        candidate_matches = [
            match
            for opponent_result in candidate["opponents"].values()
            for match in opponent_result["maps"]
        ]
        candidate["summary"] = _summarize_matches(
            candidate_matches,
            metric_names,
        )
        results.append(candidate)
    opponent_summaries = {
        opponent_name: _summarize_matches(
            [match
             for candidate in results
             for match in candidate["opponents"][opponent_name]["maps"]],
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
        "schema_version": 3,
        "metadata": {
            "map_paths": [str(path) for path in map_paths],
            "map_count": len(map_paths),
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


def record_candidate_until_win(
    problem,
    population,
    candidate_index,
    opponent_name,
    opponent,
    map_paths,
    videos_dir,
    max_attempts,
    step_speed=30.0,
    progress_callback=None,
):
    """Record repeated matches until the candidate wins or the attempt limit."""
    candidate_index = int(candidate_index)
    max_attempts = int(max_attempts)
    map_paths = [str(path) for path in map_paths]
    if candidate_index < 0 or candidate_index >= len(population):
        raise ValueError("candidate index is outside the population")
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    if not map_paths or len(set(map_paths)) != len(map_paths):
        raise ValueError("map_paths must contain unique maps")
    configured_maps = getattr(problem, "map_paths", None)
    if configured_maps is None:
        configured_maps = (problem.game.map_path,)
    configured_maps = set(configured_maps)
    unavailable_maps = [path for path in map_paths if path not in configured_maps]
    if unavailable_maps:
        raise ValueError(
            "video maps must be part of the configured training maps: "
            + ", ".join(unavailable_maps)
        )

    output = Path(videos_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = problem.diversity_evaluator.metrics
    candidate_values = population.values[candidate_index].detach().cpu()
    attempts = []
    for attempt_index in range(max_attempts):
        map_path = map_paths[attempt_index % len(map_paths)]
        partner_index = (
            _sample_other_candidate(candidate_index, len(population))
            if opponent is SELF_PLAY_OPPONENT
            else None
        )
        policy = deepcopy(problem.parameterize_net(candidate_values))
        agent = ConvLSTMAgent(
            policy=policy,
            device=problem._get_evaluation_device(),
        )
        if partner_index is not None:
            partner_values = population.values[partner_index].detach().cpu()
            partner_policy = deepcopy(problem.parameterize_net(partner_values))
            game_opponent = ConvLSTMAgent(
                policy=partner_policy,
                device=problem._get_evaluation_device(),
            )
        else:
            game_opponent = opponent
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "attempt_started",
                    "candidate_index": candidate_index,
                    "opponent": opponent_name,
                    "map_path": map_path,
                    "attempt": attempt_index + 1,
                    "max_attempts": max_attempts,
                    "self_play_opponent_index": partner_index,
                }
            )
        game = Game(
            agent,
            game_opponent,
            map_path,
            GameConfig(
                render=False,
                verbose=False,
                max_steps=problem.game.config.max_steps,
            ),
        )
        video_path = output / f"attempt_{attempt_index + 1:04d}.gif"
        result = _play_match(
            game,
            map_path,
            metrics,
            str(video_path),
            step_speed,
        )
        result["attempt"] = attempt_index + 1
        if partner_index is not None:
            result["self_play_opponent_index"] = partner_index
        attempts.append(result)
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "attempt_finished",
                    "candidate_index": candidate_index,
                    "opponent": opponent_name,
                    "map_path": map_path,
                    "attempt": attempt_index + 1,
                    "max_attempts": max_attempts,
                    "result": result,
                }
            )
        if result["outcome"] == "win":
            break

    summary = _summarize_matches(attempts, [metric.name for metric in metrics])
    return {
        "candidate_index": candidate_index,
        "opponent": opponent_name,
        "win_found": any(result["outcome"] == "win" for result in attempts),
        "attempts": len(attempts),
        "max_attempts": max_attempts,
        "map_paths_attempted": [result["map_path"] for result in attempts],
        "summary": summary,
        "matches": attempts,
    }


def save_comparison(path, comparison):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
