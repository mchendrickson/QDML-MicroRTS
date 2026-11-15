"""Atomic checkpoints for evolved policies and resumable EvoTorch populations.

Examples:
    python -m neuroevolution_dns.train --generations 10 --checkpoint runs/conv_lstm.pt
    python -m neuroevolution_dns.train --resume --checkpoint runs/conv_lstm.pt
"""
from pathlib import Path

import torch


def _plain_tensor(values):
    return torch.from_numpy(values.detach().cpu().numpy().copy())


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


def save_best(path, parameters, fitness, generation, map_path, max_steps):
    """Save only one policy, for inference or visual playback."""
    _atomic_save(
        {
            "format_version": 1,
            "parameters": _plain_tensor(parameters),
            "fitness": float(fitness),
            "generation": int(generation),
            "map_path": map_path,
            "max_steps": int(max_steps),
        },
        path,
    )


def save_training_checkpoint(path, searcher, generation, map_path, max_steps):
    """Save the current best policy and enough GA state to resume training."""
    population = searcher.population
    best_index = population.argbest()
    population_evals = population.evals.flatten()

    _atomic_save(
        {
            "format_version": 2,
            "parameters": _plain_tensor(population.values[best_index]),
            "fitness": float(population_evals[best_index]),
            "generation": int(generation),
            "map_path": map_path,
            "max_steps": int(max_steps),
            "population_values": _plain_tensor(population.values),
            "population_evals": _plain_tensor(population_evals),
            "torch_rng_state": torch.get_rng_state(),
        },
        path,
    )


def load_best(path):
    """Load either a policy-only or resumable checkpoint."""
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("format_version") not in (1, 2):
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return checkpoint
