"""Atomic checkpoints for evolved policies and resumable EvoTorch populations.

Examples:
    python -m neuroevolution_dns.train --generations 10 --checkpoint runs/conv_lstm.pt
    python -m neuroevolution_dns.train --resume --checkpoint runs/conv_lstm.pt
"""
from pathlib import Path
import random

import numpy as np
import torch


def _plain_tensor(values):
    return torch.from_numpy(values.detach().cpu().numpy().copy())


def _numpy_rng_state():
    name, keys, position, has_gaussian, cached_gaussian = np.random.get_state()
    return {
        "name": name,
        "keys": keys.tolist(),
        "position": position,
        "has_gaussian": has_gaussian,
        "cached_gaussian": cached_gaussian,
    }


def _atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def save_best(
    path,
    parameters,
    fitness,
    generation,
    map_path,
    max_steps,
    hidden_dim=16,
):
    """Save only one policy, for inference or visual playback."""
    _atomic_save(
        {
            "format_version": 1,
            "parameters": _plain_tensor(parameters),
            "fitness": float(fitness),
            "generation": int(generation),
            "map_path": map_path,
            "max_steps": int(max_steps),
            "hidden_dim": int(hidden_dim),
        },
        path,
    )


def save_training_checkpoint(
    path,
    searcher,
    generation,
    map_path,
    max_steps,
    crossover=False,
    opponents=None,
    training_config=None,
    map_paths=None,
    run_metadata=None,
):
    """Save the current best policy and search state to resume training."""
    population = searcher.population
    training_config = dict(training_config or {})
    hidden_dim = int(training_config.get("hidden_dim", 16))
    if hidden_dim < 1:
        raise ValueError("hidden_dim must be positive")
    training_config["hidden_dim"] = hidden_dim
    map_paths = list(map_paths) if map_paths is not None else [map_path]
    best_index = population.argbest()
    population_evals = _plain_tensor(population.evals)
    if population_evals.ndim == 1:
        best_fitness = population_evals[best_index]
    else:
        best_fitness = population_evals[best_index, 0]

    payload = {
        "format_version": 13,
        "algorithm": type(searcher).__name__,
        "parameters": _plain_tensor(population.values[best_index]),
        "fitness": float(best_fitness),
        "generation": int(generation),
        "map_path": map_path,
        "map_paths": map_paths,
        "max_steps": int(max_steps),
        "hidden_dim": hidden_dim,
        "crossover": bool(crossover),
        "opponents": list(opponents) if opponents is not None else None,
        "training_config": training_config,
        "run_metadata": dict(run_metadata or {}),
        "population_values": _plain_tensor(population.values),
        "population_evals": population_evals,
        "population_buckets": getattr(searcher, "population_buckets", None),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": _numpy_rng_state(),
        "torch_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_states": (
            torch.cuda.get_rng_state_all()
            if training_config.get("device") == "cuda" and torch.cuda.is_available()
            else None
        ),
    }
    _atomic_save(payload, path)


def save_generation_checkpoint(
    directory,
    searcher,
    generation,
    map_path,
    max_steps,
    crossover=False,
    opponents=None,
    training_config=None,
    map_paths=None,
    run_metadata=None,
):
    """Save one resumable generation snapshot without replacing the latest checkpoint."""
    path = Path(directory) / f"generation_{int(generation):04d}.pt"
    save_training_checkpoint(
        path,
        searcher,
        generation,
        map_path,
        max_steps,
        crossover=crossover,
        opponents=opponents,
        training_config=training_config,
        map_paths=map_paths,
        run_metadata=run_metadata,
    )
    return path


def save_quality_diverse_checkpoint(
    path,
    searcher,
    count,
    map_path,
    max_steps,
    map_paths=None,
    hidden_dim=16,
):
    """Save a quality-diverse subset of a DNS population for comparison."""
    population = searcher.population
    if count < 1 or count > len(population):
        raise ValueError("count must be between 1 and the population size")
    if int(hidden_dim) < 1:
        raise ValueError("hidden_dim must be positive")

    evaluations = population.evals.as_subclass(torch.Tensor)
    fitness = evaluations[:, 0]
    descriptors = evaluations[:, 1:]
    buckets = getattr(searcher, "population_buckets", None)
    novelty = searcher.compute_selection_scores(
        fitness,
        descriptors,
        buckets,
    )
    selected = searcher.select_population(
        novelty,
        buckets,
        count=count,
    )

    _atomic_save(
        {
            "format_version": 6,
            "algorithm": type(searcher).__name__,
            "opponent_mode": getattr(searcher, "opponent_mode", "persistent"),
            "generation": int(searcher.step_count),
            "map_path": map_path,
            "map_paths": list(map_paths) if map_paths is not None else [map_path],
            "max_steps": int(max_steps),
            "hidden_dim": int(hidden_dim),
            "parameters": _plain_tensor(population.values[selected]),
            "population_buckets": (
                [buckets[index] for index in selected.tolist()]
                if buckets is not None
                else None
            ),
            "fitness": _plain_tensor(fitness[selected]),
            "descriptors": _plain_tensor(descriptors[selected]),
            "novelty": _plain_tensor(novelty[selected]),
        },
        path,
    )


def load_best(path):
    """Load either a policy-only or resumable checkpoint."""
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("format_version") not in (
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13
    ):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return checkpoint
