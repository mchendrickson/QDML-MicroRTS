"""Descriptor-space summaries shared by training and offline analysis."""

import math

import torch


def describe_metrics(metrics):
    """Return JSON-friendly names and score bounds for diversity metrics."""
    return [
        {
            "name": metric.name,
            "min": -1.0,
            "max": 1.0,
        }
        for metric in metrics
    ]


def descriptor_cells(descriptors, metric_metadata, bins):
    """Map descriptor vectors to uniformly spaced cells, including the upper edge."""
    if bins < 1:
        raise ValueError("bins must be positive")
    if descriptors.ndim != 2:
        raise ValueError("descriptors must have shape (candidates, metrics)")
    if descriptors.shape[1] != len(metric_metadata):
        raise ValueError("descriptor width must match metric metadata")
    if descriptors.shape[0] == 0:
        return []

    values = descriptors.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("descriptors must contain only finite values")

    lower = torch.tensor(
        [metric["min"] for metric in metric_metadata],
        dtype=torch.float64,
    )
    upper = torch.tensor(
        [metric["max"] for metric in metric_metadata],
        dtype=torch.float64,
    )
    if torch.any(upper <= lower):
        raise ValueError("each descriptor maximum must exceed its minimum")
    if torch.any(values < lower) or torch.any(values > upper):
        raise ValueError("descriptor value falls outside its declared range")

    scaled = (values - lower) / (upper - lower)
    indices = torch.floor(scaled * bins).to(torch.long).clamp_(max=bins - 1)
    return [tuple(row) for row in indices.tolist()]


def descriptor_coverage_summary(descriptors, metric_metadata, bins=3):
    cells = descriptor_cells(descriptors, metric_metadata, bins)
    total_cells = bins ** descriptors.shape[1]
    occupied_cells = len(set(cells))
    return {
        "bins_per_metric": bins,
        "occupied_cells": occupied_cells,
        "total_cells": total_cells,
        "percentage": (
            100.0 * occupied_cells / total_cells if total_cells else 0.0
        ),
    }


def mean_pairwise_descriptor_distance(descriptors):
    """Return the mean Euclidean distance over all unique candidate pairs."""
    if descriptors.ndim != 2:
        raise ValueError("descriptors must have shape (candidates, descriptor_dim)")
    if descriptors.shape[0] < 2:
        return 0.0
    return float(torch.pdist(descriptors).mean().item())


def theoretical_max_descriptor_distance(metric_metadata):
    """Return the diagonal length of the declared descriptor-space bounds."""
    widths = [
        float(metric["max"]) - float(metric["min"])
        for metric in metric_metadata
    ]
    if any(width <= 0.0 for width in widths):
        raise ValueError("each descriptor maximum must exceed its minimum")
    return math.sqrt(sum(width * width for width in widths))


def descriptor_metric_statistics(descriptors, metric_metadata):
    if descriptors.ndim != 2:
        raise ValueError("descriptors must have shape (candidates, metrics)")
    if descriptors.shape[0] == 0:
        raise ValueError("descriptors must contain at least one candidate")
    if descriptors.shape[1] != len(metric_metadata):
        raise ValueError("descriptor width must match metric metadata")

    values = descriptors.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("descriptors must contain only finite values")

    per_metric = []
    for index, metric in enumerate(metric_metadata):
        column = values[:, index]
        per_metric.append(
            {
                "name": metric["name"],
                "mean": float(column.mean().item()),
                "std": float(column.std(unbiased=False).item()),
                "min": float(column.min().item()),
                "max": float(column.max().item()),
            }
        )
    return per_metric


def descriptor_statistics(descriptors, metric_metadata):
    """Summarize descriptor ranges and average pairwise population distance."""
    mean_distance = mean_pairwise_descriptor_distance(descriptors)
    maximum_distance = theoretical_max_descriptor_distance(metric_metadata)
    return {
        "per_metric": descriptor_metric_statistics(descriptors, metric_metadata),
        "mean_pairwise_distance": mean_distance,
        "theoretical_max_pairwise_distance": maximum_distance,
        "mean_pairwise_distance_percent_of_maximum": (
            100.0 * mean_distance / maximum_distance
            if maximum_distance > 0.0
            else 0.0
        ),
    }


def descriptor_population_summary(
    fitness,
    descriptors,
    novelty,
    metric_metadata,
    bins=3,
):
    """Summarize descriptor spread, occupied cells, and the most novel candidate."""
    if fitness.ndim != 1 or descriptors.ndim != 2 or novelty.ndim != 1:
        raise ValueError("fitness, descriptors, and novelty must have compatible shapes")
    if len(fitness) != len(descriptors) or len(novelty) != len(descriptors):
        raise ValueError("fitness, descriptors, and novelty lengths must match")
    if len(metric_metadata) != descriptors.shape[1]:
        raise ValueError("descriptor width must match metric metadata")

    descriptor_values = descriptors.detach().to(device="cpu", dtype=torch.float64)
    per_metric = descriptor_metric_statistics(descriptors, metric_metadata)

    candidate_index = int(torch.argmax(novelty).item())
    candidate_novelty = float(novelty[candidate_index].item())
    candidate_values = descriptor_values[candidate_index]
    return {
        "coverage": descriptor_coverage_summary(
            descriptors,
            metric_metadata,
            bins,
        ),
        "per_metric": per_metric,
        "most_diverse_candidate": {
            "index": candidate_index,
            "fitness": float(fitness[candidate_index].item()),
            "novelty": (
                candidate_novelty if math.isfinite(candidate_novelty) else None
            ),
            "novelty_is_infinite": math.isinf(candidate_novelty),
            "descriptors": {
                metric["name"]: float(candidate_values[index].item())
                for index, metric in enumerate(metric_metadata)
            },
        },
    }


def map_elites_indices(fitness, descriptors, metric_metadata, bins=3):
    """Return the highest-fitness candidate index in each occupied descriptor cell."""
    if fitness.ndim != 1 or len(fitness) != len(descriptors):
        raise ValueError("fitness and descriptors must have matching candidate counts")
    cells = descriptor_cells(descriptors, metric_metadata, bins)
    elites = {}
    for index, cell in enumerate(cells):
        current = elites.get(cell)
        if current is None or fitness[index].item() > fitness[current].item():
            elites[cell] = index
    return list(elites.values())
