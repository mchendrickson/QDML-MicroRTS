"""Reconstruct descriptor coverage and archive-style selections from saved generations."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from itertools import combinations

import numpy as np
import torch

from neuroevolution_dns.checkpoint import load_best
from neuroevolution_dns.descriptor_analysis import (
    descriptor_cells,
    descriptor_coverage_summary,
    descriptor_statistics,
    map_elites_indices,
    theoretical_max_descriptor_distance,
)
from neuroevolution_dns.neuroevolution import DominatedNoveltySearch


def _outcome_rates(wins, draws, losses):
    matches = wins + draws + losses
    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "matches": matches,
        "win_rate": wins / matches if matches else None,
        "draw_rate": draws / matches if matches else None,
        "loss_rate": losses / matches if matches else None,
    }


def _summarize_generation_outcomes(record):
    raw_outcomes = record.get("opponent_outcomes") or {}
    by_opponent = {}
    total_wins = total_draws = total_losses = 0
    for opponent, outcome in raw_outcomes.items():
        rates = _outcome_rates(
            int(outcome.get("wins", 0)),
            int(outcome.get("draws", 0)),
            int(outcome.get("losses", 0)),
        )
        rates["evaluated_candidates"] = int(
            outcome.get("evaluated_candidates", 0)
        )
        rates["best_wdl"] = outcome.get("best_wdl")
        by_opponent[opponent] = rates
        total_wins += rates["wins"]
        total_draws += rates["draws"]
        total_losses += rates["losses"]
    return {
        "evaluation_scope": (
            "all candidate evaluations recorded for this generation, including "
            "parents and offspring where applicable"
        ),
        "by_opponent": by_opponent,
        "overall": _outcome_rates(total_wins, total_draws, total_losses),
    }


def _aggregate_generation_outcomes(per_generation):
    totals = {}
    for generation in per_generation:
        for opponent, outcome in generation[
            "training_evaluation_outcomes"
        ]["by_opponent"].items():
            total = totals.setdefault(
                opponent,
                {"wins": 0, "draws": 0, "losses": 0, "evaluated_candidates": 0},
            )
            for key in ("wins", "draws", "losses", "evaluated_candidates"):
                total[key] += outcome[key]
    by_opponent = {
        opponent: {
            **_outcome_rates(
                values["wins"],
                values["draws"],
                values["losses"],
            ),
            "evaluated_candidates": values["evaluated_candidates"],
        }
        for opponent, values in totals.items()
    }
    return {
        "evaluation_scope": (
            "sum of logged generation evaluation batches; repeated policies "
            "and policies absent from survivor checkpoints are included when "
            "they were evaluated"
        ),
        "by_opponent": by_opponent,
        "overall": _outcome_rates(
            sum(value["wins"] for value in totals.values()),
            sum(value["draws"] for value in totals.values()),
            sum(value["losses"] for value in totals.values()),
        ),
    }


def _merge_map_summaries(summaries):
    summaries = [
        summary
        for summary in summaries
        if summary and summary.get("outcomes", {}).get("matches", 0)
    ]
    wins = sum(item["outcomes"]["wins"] for item in summaries)
    draws = sum(item["outcomes"]["draws"] for item in summaries)
    losses = sum(item["outcomes"]["losses"] for item in summaries)
    fitness_rows = [
        item["fitness"]
        for item in summaries
        if item.get("fitness", {}).get("count", 0)
    ]
    fitness_count = sum(item["count"] for item in fitness_rows)
    fitness_mean = (
        sum(item["mean"] * item["count"] for item in fitness_rows) / fitness_count
        if fitness_count
        else None
    )
    descriptor_names = {
        name
        for item in summaries
        for name in (
            item.get("descriptor_statistics", {}).get("per_metric", {})
            if item.get("descriptor_statistics")
            else {}
        )
    }
    per_metric = {}
    for name in descriptor_names:
        rows = [
            (
                item["outcomes"]["matches"],
                item["descriptor_statistics"]["per_metric"][name],
            )
            for item in summaries
            if item.get("descriptor_statistics")
            and name in item["descriptor_statistics"].get("per_metric", {})
        ]
        metric_count = sum(row[0] for row in rows)
        mean = sum(value["mean"] * size for size, value in rows) / metric_count
        variance = sum(
            size * (value["std"] ** 2 + (value["mean"] - mean) ** 2)
            for size, value in rows
        ) / metric_count
        per_metric[name] = {
            "mean": mean,
            "std": float(np.sqrt(variance)),
            "min": min(value["min"] for _, value in rows),
            "max": max(value["max"] for _, value in rows),
        }
    pair_rows = [
        (
            item["outcomes"]["matches"]
            * (item["outcomes"]["matches"] - 1)
            / 2,
            item["descriptor_statistics"]["mean_pairwise_distance"],
        )
        for item in summaries
        if item.get("descriptor_statistics")
        and item["outcomes"]["matches"] > 1
    ]
    pair_count = sum(weight for weight, _ in pair_rows)
    mean_pairwise_distance = (
        sum(weight * distance for weight, distance in pair_rows) / pair_count
        if pair_count
        else None
    )
    return {
        "outcomes": _outcome_rates(wins, draws, losses),
        "fitness": {
            "count": fitness_count,
            "mean": fitness_mean,
            "best": max((item["best"] for item in fitness_rows), default=None),
            "worst": min((item["worst"] for item in fitness_rows), default=None),
        },
        "descriptor_statistics": (
            {
                "mean_pairwise_distance": mean_pairwise_distance,
                "per_metric": per_metric,
                "pairwise_distance_scope": (
                    "weighted mean of within-generation pairwise distances; "
                    "cross-generation pairs are not available in the log"
                ),
            }
            if per_metric
            else None
        ),
    }


def _summarize_comparison_map_rows(rows, metric_names):
    wins = sum(row["outcome"] == "win" for row in rows)
    draws = sum(row["outcome"] == "draw" for row in rows)
    losses = sum(row["outcome"] == "loss" for row in rows)
    descriptors = {
        name: [float(row["metrics"][name]) for row in rows if name in row.get("metrics", {})]
        for name in metric_names
    }
    per_metric = {
        name: {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
        for name, values in descriptors.items()
        if values
    }
    values = np.asarray(
        [[row["metrics"][name] for name in metric_names] for row in rows
         if all(name in row.get("metrics", {}) for name in metric_names)],
        dtype=np.float64,
    )
    pairwise_distance = None
    if len(values) > 1:
        distances = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=2)
        pairwise_distance = float(
            distances[np.triu_indices(len(values), k=1)].mean()
        )
    return {
        "outcomes": _outcome_rates(wins, draws, losses),
        "fitness": {"count": 0, "mean": None, "best": None, "worst": None},
        "descriptor_statistics": (
            {
                "mean_pairwise_distance": pairwise_distance,
                "per_metric": per_metric,
                "pairwise_distance_scope": (
                    "within the comparison subset for this map"
                ),
            }
            if per_metric
            else None
        ),
    }


def _descriptor_profile(summary):
    statistics = summary.get("descriptor_statistics") or {}
    return {
        name: values["mean"]
        for name, values in statistics.get("per_metric", {}).items()
    }


def _comparison_candidate_pairwise_distance(summaries):
    vectors = []
    metric_names = None
    for summary in summaries:
        statistics = summary.get("descriptor_statistics") or {}
        per_metric = statistics.get("per_metric", {})
        if not per_metric:
            continue
        if metric_names is None:
            metric_names = list(per_metric)
        if any(name not in per_metric for name in metric_names):
            continue
        vectors.append([per_metric[name]["mean"] for name in metric_names])
    if len(vectors) < 2:
        return None
    values = np.unique(np.asarray(vectors, dtype=np.float64), axis=0)
    if len(values) < 2:
        return 0.0
    distances = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=2)
    return float(distances[np.triu_indices(len(values), k=1)].mean())


def _comparison_candidate_map_performance(candidate, metric_names):
    rows_by_map_opponent = {}
    for opponent, result in candidate.get("opponents", {}).items():
        for row in result.get("maps", []):
            rows_by_map_opponent.setdefault((row["map_path"], opponent), []).append(row)
    by_map = {}
    for (map_path, opponent), rows in rows_by_map_opponent.items():
        map_result = by_map.setdefault(map_path, {"by_opponent": {}, "_rows": []})
        map_result["by_opponent"][opponent] = _summarize_comparison_map_rows(
            rows, metric_names
        )
        map_result["_rows"].extend(rows)
    for map_path, map_result in by_map.items():
        map_result["overall"] = _summarize_comparison_map_rows(
            map_result.pop("_rows"), metric_names
        )

    def best_map(rows):
        eligible = [
            (map_path, summary)
            for map_path, summary in rows
            if summary["outcomes"]["matches"]
        ]
        return (
            max(
                eligible,
                key=lambda item: (
                    item[1]["outcomes"]["win_rate"],
                    item[1]["outcomes"]["wins"] - item[1]["outcomes"]["losses"],
                ),
            )[0]
            if eligible
            else None
        )

    return {
        "by_map": by_map,
        "best_map": best_map(
            (path, summary["overall"]) for path, summary in by_map.items()
        ),
        "best_map_by_opponent": {
            opponent: best_map(
                (path, summary["by_opponent"][opponent])
                for path, summary in by_map.items()
                if opponent in summary["by_opponent"]
            )
            for opponent in candidate.get("opponents", {})
        },
        "scope": "selected candidate comparison matches only",
    }


def _aggregate_comparison_maps(comparison_candidates):
    summaries_by_map = {}
    summaries_by_map_opponent = {}
    summaries_by_opponent = {}
    for candidate in comparison_candidates:
        for map_path, map_result in candidate.get(
            "map_performance", {}
        ).get("by_map", {}).items():
            summaries_by_map.setdefault(map_path, []).append(
                map_result["overall"]
            )
            for opponent, summary in map_result["by_opponent"].items():
                summaries_by_map_opponent.setdefault(
                    (map_path, opponent), []
                ).append(summary)
                summaries_by_opponent.setdefault(opponent, []).append(summary)
    if not summaries_by_map:
        return None
    maps = {}
    for map_path, summaries in summaries_by_map.items():
        overall = _merge_map_summaries(summaries)
        if overall.get("descriptor_statistics"):
            overall["descriptor_statistics"][
                "mean_pairwise_distance"
            ] = _comparison_candidate_pairwise_distance(summaries)
            overall["descriptor_statistics"]["pairwise_distance_scope"] = (
                "unique candidate descriptor means for this map in the "
                "comparison subset"
            )
        by_opponent = {}
        for opponent in {
            name
            for path, name in summaries_by_map_opponent
            if path == map_path
        }:
            opponent_summaries = summaries_by_map_opponent[
                (map_path, opponent)
            ]
            merged = _merge_map_summaries(opponent_summaries)
            if merged.get("descriptor_statistics"):
                merged["descriptor_statistics"][
                    "mean_pairwise_distance"
                ] = _comparison_candidate_pairwise_distance(
                    opponent_summaries
                )
                merged["descriptor_statistics"]["pairwise_distance_scope"] = (
                    "unique candidate descriptor means for this map/opponent "
                    "in the comparison subset"
                )
            by_opponent[opponent] = merged
        maps[map_path] = {"overall": overall, "by_opponent": by_opponent}
    opponent_profiles = {
        opponent: {
            "overall": merged,
            "descriptor_profile": _descriptor_profile(merged),
            "by_map": {
                map_path: result["by_opponent"][opponent]
                for map_path, result in maps.items()
                if opponent in result["by_opponent"]
            },
        }
        for opponent, summaries in summaries_by_opponent.items()
        for merged in [_merge_map_summaries(summaries)]
    }
    return {
        "by_map": maps,
        "by_opponent": opponent_profiles,
        "scope": (
            "all map-level matches in the supplied comparison file; not the "
            "full training population"
        ),
    }


def _aggregate_training_maps(per_generation):
    available = [
        item.get("training_map_analysis")
        for item in per_generation
        if item.get("training_map_analysis")
    ]
    if not available:
        return None
    map_paths = {
        map_path
        for analysis in available
        for map_path in analysis.get("by_map", {})
    }
    opponent_names = {
        opponent
        for analysis in available
        for opponent in analysis.get("by_opponent", {})
    }
    maps = {}
    for map_path in map_paths:
        map_summaries = [
            analysis["by_map"][map_path]["overall"]
            for analysis in available
            if map_path in analysis.get("by_map", {})
        ]
        by_opponent = {
            opponent: _merge_map_summaries(
                [
                    analysis["by_map"][map_path]["by_opponent"][opponent]
                    for analysis in available
                    if map_path in analysis.get("by_map", {})
                    and opponent in analysis["by_map"][map_path].get(
                        "by_opponent", {}
                    )
                ]
            )
            for opponent in opponent_names
        }
        maps[map_path] = {
            "overall": _merge_map_summaries(map_summaries),
            "by_opponent": by_opponent,
        }
    opponents = {}
    for opponent in opponent_names:
        summaries = [
            analysis["by_opponent"][opponent]["overall"]
            for analysis in available
            if opponent in analysis.get("by_opponent", {})
        ]
        merged = _merge_map_summaries(summaries)
        opponents[opponent] = {
            "overall": merged,
            "descriptor_profile": _descriptor_profile(merged),
            "by_map": {
                map_path: maps[map_path]["by_opponent"][opponent]
                for map_path in map_paths
                if opponent in maps[map_path]["by_opponent"]
            },
        }
    return {
        "by_map": maps,
        "by_opponent": opponents,
        "available_generations": len(available),
        "scope": (
            "all logged candidate evaluation matches from generations in the "
            "selected analysis range; repeated candidates count per evaluation"
        ),
    }


def _map_rankings(map_data):
    if not map_data or not map_data.get("by_map"):
        return {}
    by_map = map_data["by_map"]
    eligible = [
        (path, value)
        for path, value in by_map.items()
        if value["overall"]["outcomes"]["matches"]
    ]
    if not eligible:
        return {}
    most_diverse = [
        (path, value)
        for path, value in eligible
        if value["overall"].get("descriptor_statistics")
        and value["overall"]["descriptor_statistics"].get(
            "mean_pairwise_distance"
        ) is not None
    ]
    opponent_sensitivity = []
    for path, value in eligible:
        rates = [
            summary["outcomes"]["win_rate"]
            for summary in value.get("by_opponent", {}).values()
            if summary["outcomes"]["win_rate"] is not None
        ]
        if len(rates) > 1:
            opponent_sensitivity.append((path, max(rates) - min(rates)))
    return {
        "hardest_map_by_win_rate": min(
            eligible,
            key=lambda item: item[1]["overall"]["outcomes"]["win_rate"],
        )[0],
        "easiest_map_by_win_rate": max(
            eligible,
            key=lambda item: item[1]["overall"]["outcomes"]["win_rate"],
        )[0],
        "most_diverse_map_by_mean_pairwise_descriptor_distance": (
            max(
                most_diverse,
                key=lambda item: item[1]["overall"][
                    "descriptor_statistics"
                ]["mean_pairwise_distance"],
            )[0]
            if most_diverse
            else None
        ),
        "map_with_largest_opponent_win_rate_range": (
            max(opponent_sensitivity, key=lambda item: item[1])[0]
            if opponent_sensitivity
            else None
        ),
    }


def _candidate_wdl(candidate):
    summary = candidate.get("summary", {})
    rates = _outcome_rates(
        int(summary.get("candidate_wins", summary.get("wins", 0))),
        int(summary.get("candidate_draws", summary.get("draws", 0))),
        int(summary.get("candidate_losses", summary.get("losses", 0))),
    )
    return rates


def _comparison_candidates(comparison_file, population_data, metric_metadata):
    if comparison_file is None:
        return []
    comparison = json.loads(Path(comparison_file).read_text(encoding="utf-8"))
    candidates = comparison.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError(f"{comparison_file} has no candidate comparison results")

    population_by_generation = {
        item["generation"]: item for item in population_data
    }
    metric_names = [metric["name"] for metric in metric_metadata]
    enriched = []
    for candidate in candidates:
        candidate_index = int(candidate["index"])
        expected_descriptors = torch.tensor(
            [candidate["descriptors"][metric["name"]] for metric in metric_metadata],
            dtype=torch.float32,
        )
        matches = []
        for generation, item in population_by_generation.items():
            if candidate_index >= len(item["fitness"]):
                continue
            if not torch.isclose(
                item["fitness"][candidate_index],
                torch.tensor(float(candidate["fitness"])),
                atol=1e-5,
                rtol=1e-5,
            ):
                continue
            if torch.allclose(
                item["descriptors"][candidate_index],
                expected_descriptors,
                atol=1e-5,
                rtol=1e-5,
            ):
                matches.append(generation)
        if not matches:
            raise ValueError(
                f"comparison candidate index {candidate_index} does not match "
                "any selected generation checkpoint; use the comparison file "
                "from this run and include its generation"
            )
        generation = max(matches)
        enriched.append(
            {
                "generation": generation,
                "candidate_index": candidate_index,
                "fitness": float(candidate["fitness"]),
                "descriptors": dict(candidate["descriptors"]),
                "outcomes": {
                    "overall": _candidate_wdl(candidate),
                    "by_opponent": {
                        opponent: _candidate_wdl({"summary": {
                            "candidate_wins": result.get("candidate_wins", 0),
                            "candidate_draws": result.get("candidate_draws", 0),
                            "candidate_losses": result.get("candidate_losses", 0),
                        }})
                        for opponent, result in candidate.get("opponents", {}).items()
                    },
                },
                "map_performance": _comparison_candidate_map_performance(
                    candidate,
                    metric_names,
                ),
                "comparison_source": str(comparison_file),
            }
        )
    return enriched


def _mean_peer_distances(descriptors):
    if len(descriptors) < 2:
        return torch.zeros(len(descriptors), dtype=torch.float64)
    values = descriptors.detach().cpu().to(torch.float64)
    distances = torch.cdist(values, values)
    distances.fill_diagonal_(0.0)
    return distances.sum(dim=1) / (len(values) - 1)


def _metric_z_scores(descriptors, metric_metadata):
    values = descriptors.detach().cpu().to(torch.float64)
    candidate_count = len(values)
    results = []
    for metric_index, metric in enumerate(metric_metadata):
        z_scores = []
        for candidate_index in range(candidate_count):
            peers = torch.cat(
                (
                    values[:candidate_index, metric_index],
                    values[candidate_index + 1 :, metric_index],
                )
            )
            deviation = peers.std(unbiased=False)
            if peers.numel() < 2 or deviation.item() == 0.0:
                z_scores.append(None)
            else:
                z_scores.append(
                    float(
                        (
                            values[candidate_index, metric_index] - peers.mean()
                        ).div(deviation).item()
                    )
                )
        results.append({"name": metric["name"], "z_scores": z_scores})
    return results


def _interesting_candidates(
    population_data,
    metric_metadata,
    comparison_candidates,
    archive_outcomes,
    hard_opponent_count,
    outlier_z_threshold,
):
    comparison_by_identity = {
        (candidate["generation"], candidate["candidate_index"]): candidate
        for candidate in comparison_candidates
    }
    population_candidates = []
    for item in population_data:
        peer_distances = _mean_peer_distances(item["descriptors"])
        metric_scores = _metric_z_scores(item["descriptors"], metric_metadata)
        for index in range(len(item["fitness"])):
            candidate = {
                "generation": item["generation"],
                "candidate_index": index,
                "fitness": float(item["fitness"][index].item()),
                "descriptors": {
                    metric["name"]: float(
                        item["descriptors"][index, metric_index].item()
                    )
                    for metric_index, metric in enumerate(metric_metadata)
                },
                "mean_distance_to_generation_peers": float(
                    peer_distances[index].item()
                ),
                "mean_distance_to_generation_peers_percent_of_maximum": (
                    100.0
                    * float(peer_distances[index].item())
                    / theoretical_max_descriptor_distance(metric_metadata)
                ),
                "descriptor_z_scores": {
                    metric["name"]: metric["z_scores"][index]
                    for metric in metric_scores
                },
            }
            comparison = comparison_by_identity.get(
                (item["generation"], index)
            )
            if comparison is not None:
                candidate["outcomes"] = comparison["outcomes"]
                candidate["map_performance"] = comparison["map_performance"]
            population_candidates.append(candidate)

    if not population_candidates:
        return {
            "comparison_source": None,
            "candidate_outcomes_scope": (
                "candidate-level outcomes are unavailable unless a matching "
                "comparison JSON is supplied"
            ),
            "hardest_opponents": [],
            "overall_best_win_rate": None,
            "hard_opponent_winners": [],
            "most_behaviorally_distinct": None,
            "most_behaviorally_distinct_winner": None,
            "per_descriptor_outliers": [],
            "balanced_hard_opponent_and_diversity": None,
        }

    def candidate_rank(candidate):
        outcome = candidate.get("outcomes", {}).get("overall", {})
        return (
            candidate.get("mean_distance_to_generation_peers", 0.0),
            outcome.get("win_rate") if outcome.get("win_rate") is not None else -1.0,
            candidate["fitness"],
            candidate["generation"],
        )

    most_distinct = max(population_candidates, key=candidate_rank)
    compared = [
        candidate
        for candidate in population_candidates
        if candidate.get("outcomes", {}).get("overall", {}).get("matches", 0) > 0
    ]
    opponent_rates = {
        opponent: outcome
        for opponent, outcome in archive_outcomes["by_opponent"].items()
        if opponent != "self_play"
    }
    if not opponent_rates:
        opponent_rates = archive_outcomes["by_opponent"]
    hardest_opponents = [
        opponent
        for opponent, _ in sorted(
            opponent_rates.items(),
            key=lambda item: (
                item[1]["win_rate"]
                if item[1]["win_rate"] is not None
                else float("inf"),
                item[0],
            ),
        )[:hard_opponent_count]
    ]
    overall_best = (
        max(
            compared,
            key=lambda candidate: (
                candidate["outcomes"]["overall"]["win_rate"],
                candidate["fitness"],
            ),
        )
        if compared
        else None
    )

    hard_winners = []
    for opponent in hardest_opponents:
        eligible = [
            candidate
            for candidate in compared
            if opponent in candidate["outcomes"]["by_opponent"]
        ]
        if not eligible:
            continue
        winner = max(
            eligible,
            key=lambda candidate: (
                candidate["outcomes"]["by_opponent"][opponent]["win_rate"],
                candidate["fitness"],
            ),
        )
        existing = next(
            (
                entry
                for entry in hard_winners
                if entry["candidate"]["generation"] == winner["generation"]
                and entry["candidate"]["candidate_index"]
                == winner["candidate_index"]
            ),
            None,
        )
        if existing is None:
            hard_winners.append(
                {"candidate": winner, "hard_opponents_won": [opponent]}
            )
        else:
            existing["hard_opponents_won"].append(opponent)

    eligible_winners = [
        candidate
        for candidate in compared
        if candidate["outcomes"]["overall"]["win_rate"] >= 0.5
    ]
    distinct_winner = (
        max(
            eligible_winners,
            key=lambda candidate: (
                candidate["mean_distance_to_generation_peers"],
                candidate["outcomes"]["overall"]["win_rate"],
                candidate["fitness"],
            ),
        )
        if eligible_winners
        else None
    )

    descriptor_outliers = []
    for metric in metric_metadata:
        eligible = [
            candidate
            for candidate in compared
            if candidate["descriptor_z_scores"][metric["name"]] is not None
            and abs(candidate["descriptor_z_scores"][metric["name"]])
            >= outlier_z_threshold
        ]
        if not eligible:
            continue
        outlier = max(
            eligible,
            key=lambda candidate: (
                abs(candidate["descriptor_z_scores"][metric["name"]]),
                candidate["outcomes"]["overall"]["win_rate"],
                candidate["fitness"],
            ),
        )
        descriptor_outliers.append(
            {
                "descriptor": metric["name"],
                "z_score_vs_generation_peers": outlier["descriptor_z_scores"][
                    metric["name"]
                ],
                "candidate": outlier,
            }
        )

    balanced = None
    if compared and hardest_opponents:
        balanced_candidates = []
        for candidate in compared:
            rates = [
                candidate["outcomes"]["by_opponent"][opponent]["win_rate"]
                for opponent in hardest_opponents
                if opponent in candidate["outcomes"]["by_opponent"]
            ]
            if rates:
                balanced_candidates.append(
                    (
                        candidate,
                        sum(rates) / len(rates),
                        candidate["mean_distance_to_generation_peers"],
                    )
                )
        if balanced_candidates:
            hard_rates = [entry[1] for entry in balanced_candidates]
            diverse_scores = [entry[2] for entry in balanced_candidates]

            def percentile_rank(value, values):
                low, high = min(values), max(values)
                return 0.5 if high == low else (value - low) / (high - low)

            # Equal min-max scaling keeps win performance and distinctiveness on
            # comparable [0, 1] scales without letting either dominate by units.
            balanced = max(
                balanced_candidates,
                key=lambda entry: (
                    0.5 * percentile_rank(entry[1], hard_rates)
                    + 0.5 * percentile_rank(entry[2], diverse_scores),
                    entry[0]["fitness"],
                ),
            )[0]

    return {
        "comparison_source": (
            comparison_candidates[0]["comparison_source"]
            if comparison_candidates
            else None
        ),
        "candidate_outcomes_scope": (
            "candidate-level W/D/L values come only from the supplied comparison "
            "JSON; historical generation checkpoints do not store per-candidate "
            "outcomes"
        ),
        "hardest_opponents": hardest_opponents,
        "overall_best_win_rate": overall_best,
        "hard_opponent_winners": hard_winners,
        "most_behaviorally_distinct": most_distinct,
        "most_behaviorally_distinct_winner": (
            {
                **distinct_winner,
                "different_from_overall_most_distinct": (
                    distinct_winner["generation"] != most_distinct["generation"]
                    or distinct_winner["candidate_index"]
                    != most_distinct["candidate_index"]
                ),
            }
            if distinct_winner is not None
            else None
        ),
        "per_descriptor_outlier_z_threshold": outlier_z_threshold,
        "per_descriptor_outliers": descriptor_outliers,
        "balanced_hard_opponent_and_diversity": balanced,
    }


def _read_generation_log(path):
    records = {}
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON in {path} at line {line_number}"
                ) from error
            if "generation" in record:
                records[int(record["generation"])] = record
    if not records:
        raise ValueError(f"{path} contains no generation records")
    return records


class _ArchivedPopulation:
    def __init__(self, values, evaluations):
        self.values = values
        self.evals = evaluations

    def __len__(self):
        return len(self.values)


def _descriptor_metadata(records, checkpoints, dimension, log_path):
    for record in records.values():
        metadata = record.get("run_metadata", {}).get("descriptors")
        if metadata is not None:
            break
    else:
        metadata = None

    if metadata is None:
        for checkpoint in checkpoints:
            metadata = checkpoint.get("run_metadata", {}).get("descriptors")
            if metadata is not None:
                break

    if metadata is None:
        comparison_path = Path(log_path).with_name("comparison.json")
        if comparison_path.exists():
            comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
            candidates = comparison.get("candidates", [])
            if candidates:
                descriptor_names = list(candidates[0].get("descriptors", {}))
                if len(descriptor_names) == dimension:
                    metadata = [
                        {"name": name, "min": -1.0, "max": 1.0}
                        for name in descriptor_names
                    ]

    if metadata is None:
        metadata = [
            {"name": f"descriptor_{index + 1}", "min": -1.0, "max": 1.0}
            for index in range(dimension)
        ]
        print(
            "warning: descriptor names were not found in the log, checkpoints, "
            "or comparison.json; using generic names"
        )
    if len(metadata) != dimension:
        raise ValueError(
            "descriptor metadata width does not match the saved populations"
        )
    return metadata


def analyze_archive(
    log_file,
    archive_directory,
    start_generation=None,
    end_generation=None,
    bins=None,
    k=None,
    q=None,
    comparison_file=None,
    hard_opponent_count=2,
    outlier_z_threshold=2.0,
    charts_dir=None,
    descriptor_pairs=None,
):
    """Analyze one run's archived populations without simulating additional games."""
    if hard_opponent_count < 1:
        raise ValueError("hard_opponent_count must be positive")
    if outlier_z_threshold <= 0:
        raise ValueError("outlier_z_threshold must be positive")
    if descriptor_pairs is not None and charts_dir is None:
        raise ValueError("--descriptor-pairs requires --charts-dir")
    log_records = _read_generation_log(log_file)
    archive_directory = Path(archive_directory)
    checkpoint_paths = {}
    for path in archive_directory.glob("generation_*.pt"):
        try:
            generation = int(path.stem.removeprefix("generation_"))
        except ValueError:
            continue
        checkpoint_paths[generation] = path
    if not checkpoint_paths:
        raise ValueError(f"no generation checkpoints found in {archive_directory}")

    first_logged = min(log_records)
    last_logged = max(log_records)
    start_generation = (
        first_logged if start_generation is None else start_generation
    )
    end_generation = last_logged if end_generation is None else end_generation
    if start_generation < 1 or end_generation < start_generation:
        raise ValueError("generation range must be positive and ordered")

    generations = sorted(
        generation
        for generation in checkpoint_paths
        if start_generation <= generation <= end_generation
    )
    if not generations:
        raise ValueError("no archived generations fall in the requested range")
    missing_logs = [
        generation for generation in generations if generation not in log_records
    ]
    if missing_logs:
        print(
            "warning: selected archived generations are absent from the log: "
            + ", ".join(map(str, missing_logs))
        )

    checkpoints = [
        load_best(checkpoint_paths[generation])
        for generation in generations
    ]
    for generation, checkpoint in zip(generations, checkpoints):
        if checkpoint.get("generation") != generation:
            raise ValueError(
                f"generation filename and checkpoint metadata disagree: {generation}"
            )
        log_metadata = log_records.get(generation, {}).get("run_metadata")
        checkpoint_metadata = checkpoint.get("run_metadata")
        if log_metadata and checkpoint_metadata:
            for key in ("seed", "descriptors"):
                if key in log_metadata and key in checkpoint_metadata:
                    if log_metadata[key] != checkpoint_metadata[key]:
                        raise ValueError(
                            f"log and checkpoint metadata disagree for generation "
                            f"{generation}: {key}"
                        )
    population_data = []
    for generation, checkpoint in zip(generations, checkpoints):
        evaluations = checkpoint.get("population_evals")
        if evaluations is None or evaluations.ndim != 2 or evaluations.shape[1] < 2:
            raise ValueError(
                f"generation {generation} checkpoint has no fitness/descriptor data"
            )
        population_data.append(
            {
                "generation": generation,
                "fitness": evaluations[:, 0].detach().cpu().to(torch.float32),
                "descriptors": evaluations[:, 1:].detach().cpu().to(torch.float32),
            }
        )

    dimension = population_data[0]["descriptors"].shape[1]
    if any(item["descriptors"].shape[1] != dimension for item in population_data):
        raise ValueError("descriptor width differs between archived generations")
    metric_metadata = _descriptor_metadata(
        log_records,
        checkpoints,
        dimension,
        log_file,
    )
    run_metadata = next(
        (
            record["run_metadata"]
            for record in log_records.values()
            if record.get("run_metadata")
        ),
        {},
    )
    training_config = checkpoints[0].get("training_config", {})
    bins = (
        bins
        if bins is not None
        else run_metadata.get(
            "coverage_bins",
            checkpoints[0].get("run_metadata", {}).get("coverage_bins", 3),
        )
    )
    k = training_config.get("k", 1) if k is None else k
    q = training_config.get("q", 1) if q is None else q
    if bins < 1 or k < 1 or q < 1:
        raise ValueError("bins, k, and q must be positive")

    all_fitness = torch.cat([item["fitness"] for item in population_data])
    all_descriptors = torch.cat(
        [item["descriptors"] for item in population_data]
    )
    identities = [
        (item["generation"], index)
        for item in population_data
        for index in range(len(item["fitness"]))
    ]

    per_generation = []
    for item in population_data:
        coverage = descriptor_coverage_summary(
            item["descriptors"],
            metric_metadata,
            bins,
        )
        per_generation.append(
            {
                "generation": item["generation"],
                "population_size": len(item["fitness"]),
                "coverage": coverage,
                "descriptor_statistics": descriptor_statistics(
                    item["descriptors"],
                    metric_metadata,
                ),
                "training_evaluation_outcomes": _summarize_generation_outcomes(
                    log_records.get(item["generation"], {})
                ),
                "training_evaluation_fitness": log_records.get(
                    item["generation"], {}
                ).get("opponent_fitness"),
                "training_map_analysis": log_records.get(
                    item["generation"], {}
                ).get("map_analysis"),
                "mean_novelty": log_records.get(
                    item["generation"], {}
                ).get("mean_novelty"),
                "max_novelty": log_records.get(
                    item["generation"], {}
                ).get("max_novelty"),
            }
        )

    archive_outcomes = _aggregate_generation_outcomes(per_generation)
    global_descriptor_statistics = descriptor_statistics(
        all_descriptors,
        metric_metadata,
    )
    global_descriptor_statistics["candidate_occurrences"] = len(all_fitness)
    global_descriptor_statistics["scope"] = (
        "all archived candidate occurrences in the selected generations; "
        "repeated survivors count repeatedly"
    )
    comparison_path = (
        Path(comparison_file)
        if comparison_file
        else Path(log_file).with_name("comparison.json")
    )
    if not comparison_path.exists():
        if comparison_file is not None:
            raise FileNotFoundError(comparison_path)
        comparison_path = None
    try:
        comparison_candidates = _comparison_candidates(
            comparison_path,
            population_data,
            metric_metadata,
        )
    except ValueError as error:
        if comparison_file is not None:
            raise
        print(f"warning: ignoring automatic comparison file: {error}")
        comparison_candidates = []
    training_maps = _aggregate_training_maps(per_generation)
    comparison_maps = _aggregate_comparison_maps(
        comparison_candidates,
    )
    primary_map_data = training_maps or comparison_maps
    map_analysis = {
        "training_log": training_maps,
        "comparison_file": comparison_maps,
        "rankings": _map_rankings(primary_map_data),
        "ranking_source": (
            "training_log"
            if training_maps
            else "comparison_file_subset"
            if comparison_maps
            else None
        ),
        "strategy_interpretation": (
            "Descriptor profiles indicate measured behavioral differences "
            "associated with maps or opponents; they do not prove causal "
            "strategy changes."
        ),
        "availability": (
            "Training-log map statistics are full evaluation summaries for "
            "new logs. Comparison-file statistics cover only candidates and "
            "maps explicitly evaluated in that comparison."
        ),
    }
    interesting = _interesting_candidates(
        population_data,
        metric_metadata,
        comparison_candidates,
        archive_outcomes,
        hard_opponent_count,
        outlier_z_threshold,
    )

    map_elites = map_elites_indices(
        all_fitness,
        all_descriptors,
        metric_metadata,
        bins,
    )
    cell_ids = descriptor_cells(all_descriptors, metric_metadata, bins)
    map_elites_results = [
        {
            "generation": identities[index][0],
            "candidate_index": identities[index][1],
            "cell": list(cell_ids[index]),
            "fitness": float(all_fitness[index].item()),
            "descriptors": {
                metric["name"]: float(all_descriptors[index, metric_index].item())
                for metric_index, metric in enumerate(metric_metadata)
            },
        }
        for index in map_elites
    ]

    dns_scores = DominatedNoveltySearch.compute_dominated_novelty(
        all_fitness,
        all_descriptors,
        k=k,
        q=q,
    )
    dns_count = len(map_elites)
    dns_indices = torch.topk(
        dns_scores,
        dns_count,
        largest=True,
        sorted=True,
    ).indices.tolist()
    dns_coverage = descriptor_coverage_summary(
        all_descriptors[dns_indices],
        metric_metadata,
        bins,
    )
    dns_results = [
        {
            "generation": identities[index][0],
            "candidate_index": identities[index][1],
            "fitness": float(all_fitness[index].item()),
            "novelty": (
                float(dns_scores[index].item())
                if torch.isfinite(dns_scores[index])
                else None
            ),
            "novelty_is_infinite": bool(torch.isinf(dns_scores[index]).item()),
            "descriptors": {
                metric["name"]: float(all_descriptors[index, metric_index].item())
                for metric_index, metric in enumerate(metric_metadata)
            },
        }
        for index in dns_indices
    ]

    result = {
        "log_file": str(log_file),
        "archive_directory": str(archive_directory),
        "seed": run_metadata.get(
            "seed",
            checkpoints[0].get("run_metadata", {}).get("seed"),
        ),
        "generations": generations,
        "descriptor_metrics": metric_metadata,
        "bins_per_metric": bins,
        "grid_cells": bins ** dimension,
        "candidate_occurrences": len(all_fitness),
        "per_generation": per_generation,
        "global_descriptor_statistics": global_descriptor_statistics,
        "archive_outcomes": archive_outcomes,
        "map_analysis": map_analysis,
        "comparison_candidates": comparison_candidates,
        "most_interesting_candidates": interesting,
        "map_elites": {
            "elite_count": len(map_elites),
            "coverage": {
                "bins_per_metric": bins,
                "occupied_cells": len(map_elites),
                "total_cells": bins ** dimension,
                "percentage": 100.0 * len(map_elites) / (bins ** dimension),
            },
            "elites": map_elites_results,
        },
        "dns_equivalent": {
            "selection_scope": "global across archived population occurrences",
            "k": k,
            "q": q,
            "population_size": dns_count,
            "coverage": dns_coverage,
            "candidates": dns_results,
        },
    }
    if charts_dir is not None:
        result["charts"] = generate_archive_charts(
            per_generation,
            population_data,
            metric_metadata,
            bins,
            charts_dir,
            descriptor_pairs=descriptor_pairs,
        )
        map_chart = generate_map_analysis_chart(map_analysis, charts_dir)
        if map_chart is not None:
            result["charts"]["map_analysis"] = map_chart
    return result


def generate_map_analysis_chart(map_analysis, charts_directory):
    """Plot map difficulty/diversity and opponent-conditioned win rates."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source_name = "training_log" if map_analysis["training_log"] else "comparison_file"
    source = map_analysis[source_name]
    if source is None or not source.get("by_map"):
        return None
    by_map = source["by_map"]
    map_paths = sorted(by_map)
    labels = [Path(path).stem for path in map_paths]
    win_rates = [
        by_map[path]["overall"]["outcomes"]["win_rate"]
        if by_map[path]["overall"]["outcomes"]["win_rate"] is not None
        else np.nan
        for path in map_paths
    ]
    distances = [
        (
            by_map[path]["overall"].get("descriptor_statistics") or {}
        ).get("mean_pairwise_distance")
        for path in map_paths
    ]
    opponents = sorted(
        {
            opponent
            for value in by_map.values()
            for opponent in value.get("by_opponent", {})
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    positions = np.arange(len(map_paths))
    axes[0].bar(positions - 0.18, win_rates, width=0.36, label="Win rate")
    axes[0].set_ylabel("Candidate win rate")
    axes[0].set_ylim(0, 1)
    distance_axis = axes[0].twinx()
    distance_axis.bar(
        positions + 0.18,
        [value if value is not None else 0.0 for value in distances],
        width=0.36,
        color="tab:orange",
        alpha=0.75,
        label="Mean pairwise descriptor distance",
    )
    distance_axis.set_ylabel("Mean pairwise descriptor distance")
    axes[0].set_xticks(positions, labels, rotation=45, ha="right")
    axes[0].set_title("Map difficulty and behavioral diversity")
    axes[0].grid(axis="y", alpha=0.2)
    left_handles, left_labels = axes[0].get_legend_handles_labels()
    right_handles, right_labels = distance_axis.get_legend_handles_labels()
    axes[0].legend(
        left_handles + right_handles,
        left_labels + right_labels,
        fontsize="small",
        loc="upper left",
    )

    if opponents:
        heatmap = np.asarray(
            [
                [
                    by_map[path]["by_opponent"][opponent]["outcomes"]["win_rate"]
                    if opponent in by_map[path].get("by_opponent", {})
                    else np.nan
                    for path in map_paths
                ]
                for opponent in opponents
            ],
            dtype=np.float64,
        )
        image = axes[1].imshow(heatmap, vmin=0.0, vmax=1.0, aspect="auto")
        axes[1].set_yticks(np.arange(len(opponents)), opponents)
        axes[1].set_xticks(positions, labels, rotation=45, ha="right")
        axes[1].set_title("Win rate by opponent and map")
        figure.colorbar(image, ax=axes[1], label="Win rate")
    else:
        axes[1].set_visible(False)
    output = Path(charts_directory)
    output.mkdir(parents=True, exist_ok=True)
    chart_path = output / "map_analysis.png"
    figure.savefig(chart_path, dpi=150)
    plt.close(figure)
    return str(chart_path)


def generate_archive_charts(
    per_generation,
    population_data,
    metric_metadata,
    bins,
    charts_directory,
    descriptor_pairs=None,
):
    """Write training trends and descriptor-space projections as PNG charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(charts_directory)
    output.mkdir(parents=True, exist_ok=True)
    generations = [item["generation"] for item in per_generation]
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)

    outcome_keys = ("win_rate", "draw_rate", "loss_rate")
    outcome_labels = ("Win", "Draw", "Loss")
    for key, label in zip(outcome_keys, outcome_labels):
        rates = [
            item["training_evaluation_outcomes"]["overall"][key]
            for item in per_generation
        ]
        axes[0, 0].plot(generations, rates, label=label.lower())
    axes[0, 0].set_title("Training evaluation outcomes")
    axes[0, 0].set_ylabel("Rate")
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].legend()

    fitness_means = []
    for item in per_generation:
        values = [
            result["mean"]
            for result in (item["training_evaluation_fitness"] or {}).values()
            if result.get("mean") is not None
        ]
        fitness_means.append(float(np.mean(values)) if values else np.nan)
    axes[0, 1].plot(generations, fitness_means)
    axes[0, 1].set_title("Mean evaluation fitness")

    axes[0, 2].plot(
        generations,
        [
            item["mean_novelty"]
            if item["mean_novelty"] is not None
            else np.nan
            for item in per_generation
        ],
        label="mean",
    )
    axes[0, 2].plot(
        generations,
        [
            item["max_novelty"]
            if item["max_novelty"] is not None
            else np.nan
            for item in per_generation
        ],
        label="max",
    )
    axes[0, 2].set_title("DNS novelty")
    axes[0, 2].legend()

    axes[1, 0].plot(
        generations,
        [
            item["descriptor_statistics"][
                "mean_pairwise_distance_percent_of_maximum"
            ]
            for item in per_generation
        ],
    )
    axes[1, 0].set_title("Mean pairwise distance")
    axes[1, 0].set_ylabel("% of theoretical maximum")

    axes[1, 1].plot(
        generations,
        [item["coverage"]["percentage"] for item in per_generation],
    )
    axes[1, 1].set_title(f"Grid coverage ({bins} bins/descriptor)")
    axes[1, 1].set_ylabel("Occupied cells (%)")

    for metric in metric_metadata:
        metric_stats = [
            next(
                item
                for item in generation["descriptor_statistics"]["per_metric"]
                if item["name"] == metric["name"]
            )
            for generation in per_generation
        ]
        means = np.asarray([item["mean"] for item in metric_stats])
        deviations = np.asarray([item["std"] for item in metric_stats])
        axes[1, 2].plot(generations, means, label=metric["name"])
        axes[1, 2].fill_between(
            generations,
            means - deviations,
            means + deviations,
            alpha=0.12,
        )
    axes[1, 2].set_title("Descriptor mean ± population std")
    axes[1, 2].set_ylim(-1.05, 1.05)
    axes[1, 2].legend(fontsize="small")

    for axis in axes.flat:
        axis.set_xlabel("Generation")
        axis.grid(alpha=0.2)
    trend_path = output / "training_trends.png"
    figure.savefig(trend_path, dpi=150)
    plt.close(figure)

    descriptors = torch.cat(
        [item["descriptors"] for item in population_data]
    ).detach().cpu().numpy()
    fitness = torch.cat(
        [item["fitness"] for item in population_data]
    ).detach().cpu().numpy()
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    if descriptors.shape[1] >= 2:
        variances = np.var(descriptors, axis=0)
        x_index, y_index = sorted(
            np.argsort(variances)[-2:].tolist(),
            key=lambda index: variances[index],
            reverse=True,
        )
        axes[0].scatter(
            descriptors[:, x_index],
            descriptors[:, y_index],
            c=fitness,
            cmap="viridis",
            s=15,
            alpha=0.65,
        )
        x_metric, y_metric = metric_metadata[x_index], metric_metadata[y_index]
        x_edges = np.linspace(x_metric["min"], x_metric["max"], bins + 1)
        y_edges = np.linspace(y_metric["min"], y_metric["max"], bins + 1)
        for edge in x_edges:
            axes[0].axvline(edge, color="grey", linewidth=0.5, alpha=0.45)
        for edge in y_edges:
            axes[0].axhline(edge, color="grey", linewidth=0.5, alpha=0.45)
        axes[0].set_xlabel(x_metric["name"])
        axes[0].set_ylabel(y_metric["name"])
        axes[0].set_title(
            f"Descriptor grid projection ({x_metric['name']} vs "
            f"{y_metric['name']})"
        )
    else:
        axes[0].scatter(descriptors[:, 0], np.zeros(len(descriptors)), c=fitness)
        axes[0].set_xlabel(metric_metadata[0]["name"])
        axes[0].set_title("One-dimensional descriptor space")

    centered = descriptors - descriptors.mean(axis=0, keepdims=True)
    if centered.shape[1] > 1 and len(centered) > 1:
        _, _, components = np.linalg.svd(centered, full_matrices=False)
        projected = centered @ components[:2].T
    else:
        projected = np.column_stack(
            (centered[:, 0], np.zeros(len(centered)))
        )
    scatter = axes[1].scatter(
        projected[:, 0],
        projected[:, 1],
        c=fitness,
        cmap="viridis",
        s=15,
        alpha=0.65,
    )
    axes[1].set_xlabel("PCA component 1")
    axes[1].set_ylabel("PCA component 2")
    axes[1].set_title("Continuous descriptor projection (PCA)")
    figure.colorbar(scatter, ax=axes, label="Fitness")
    space_path = output / "descriptor_space.png"
    figure.savefig(space_path, dpi=150)
    plt.close(figure)
    grid_projection_metrics = (
        [
            metric_metadata[x_index]["name"],
            metric_metadata[y_index]["name"],
        ]
        if descriptors.shape[1] >= 2
        else [metric_metadata[0]["name"]]
    )
    selected_pairs = _resolve_descriptor_pairs(
        metric_metadata,
        descriptor_pairs,
    )
    pair_charts = []
    for pair_number, (x_index, y_index) in enumerate(selected_pairs, start=1):
        x_metric = metric_metadata[x_index]
        y_metric = metric_metadata[y_index]
        figure, axis = plt.subplots(figsize=(7, 6), constrained_layout=True)
        scatter = axis.scatter(
            descriptors[:, x_index],
            descriptors[:, y_index],
            c=fitness,
            cmap="viridis",
            s=24,
            alpha=0.75,
        )
        x_edges = np.linspace(x_metric["min"], x_metric["max"], bins + 1)
        y_edges = np.linspace(y_metric["min"], y_metric["max"], bins + 1)
        for edge in x_edges:
            axis.axvline(edge, color="grey", linewidth=0.6, alpha=0.4)
        for edge in y_edges:
            axis.axhline(edge, color="grey", linewidth=0.6, alpha=0.4)
        axis.set_xlim(x_metric["min"], x_metric["max"])
        axis.set_ylim(y_metric["min"], y_metric["max"])
        axis.set_xlabel(x_metric["name"])
        axis.set_ylabel(y_metric["name"])
        axis.set_title(f"{x_metric['name']} vs {y_metric['name']}")
        axis.grid(alpha=0.15)
        figure.colorbar(scatter, ax=axis, label="Fitness")

        x_slug = _metric_filename_slug(x_metric["name"])
        y_slug = _metric_filename_slug(y_metric["name"])
        chart_path = output / (
            f"descriptor_pair_{pair_number:02d}_{x_slug}_vs_{y_slug}.png"
        )
        figure.savefig(chart_path, dpi=150)
        plt.close(figure)
        pair_charts.append(
            {
                "metrics": [x_metric["name"], y_metric["name"]],
                "path": str(chart_path),
            }
        )
    return {
        "training_trends": str(trend_path),
        "descriptor_space": str(space_path),
        "grid_projection_metrics": grid_projection_metrics,
        "descriptor_pair_charts": pair_charts,
    }


def _resolve_descriptor_pairs(metric_metadata, requested_pairs=None):
    if len(metric_metadata) < 2:
        if requested_pairs:
            raise ValueError("descriptor pairs require at least two descriptors")
        return []
    metric_indices = {
        metric["name"]: index for index, metric in enumerate(metric_metadata)
    }
    if len(metric_indices) != len(metric_metadata):
        raise ValueError("descriptor metric names must be unique")
    if requested_pairs is None:
        return list(combinations(range(len(metric_metadata)), 2))
    if not requested_pairs:
        raise ValueError("descriptor_pairs must not be empty")

    resolved = []
    seen = set()
    for pair in requested_pairs:
        names = pair.split(":")
        if len(names) != 2 or not all(name.strip() for name in names):
            raise ValueError(
                f"invalid descriptor pair {pair!r}; use METRIC_X:METRIC_Y"
            )
        x_name, y_name = (name.strip() for name in names)
        unknown = [
            name for name in (x_name, y_name) if name not in metric_indices
        ]
        if unknown:
            raise ValueError(
                "unknown descriptor name(s) in --descriptor-pairs: "
                + ", ".join(unknown)
            )
        x_index, y_index = metric_indices[x_name], metric_indices[y_name]
        if x_index == y_index:
            raise ValueError("a descriptor pair must contain two different metrics")
        key = tuple(sorted((x_index, y_index)))
        if key in seen:
            raise ValueError(f"duplicate descriptor pair {pair!r}")
        seen.add(key)
        resolved.append((x_index, y_index))
    return resolved


def _metric_filename_slug(name):
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return slug or "metric"


def generate_interesting_candidate_videos(
    result,
    archive_directory,
    videos_directory,
    opponents=None,
    maps=None,
    candidate_limit=5,
    step_speed=30.0,
    max_attempts=1,
):
    """Re-evaluate and record the ranked interesting candidates from checkpoints."""
    from game import Game, GameConfig
    from neuroevolution_dns.comparison import (
        record_candidate_until_win,
        save_comparison,
    )
    from neuroevolution_dns.convlstm_problem import ConvLSTMProblem
    from neuroevolution_dns.train import resolve_fitness_evaluator, resolve_opponents

    interesting = result["most_interesting_candidates"]
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    recommendations = {}
    hard_opponents = [
        opponent
        for opponent in interesting["hardest_opponents"]
        if opponent != "self_play"
    ]

    def add_recommendation(candidate, reason, target_opponents):
        if candidate is None:
            return
        identity = (candidate["generation"], candidate["candidate_index"])
        recommendation = recommendations.setdefault(
            identity,
            {"candidate": candidate, "reasons": [], "opponents": []},
        )
        recommendation["reasons"].append(reason)
        for opponent in target_opponents:
            if opponent not in recommendation["opponents"]:
                recommendation["opponents"].append(opponent)

    def candidate_hard_opponents(candidate):
        candidate_opponents = candidate.get("outcomes", {}).get(
            "by_opponent", {}
        )
        eligible = [
            opponent
            for opponent in hard_opponents
            if opponent in candidate_opponents
        ]
        return eligible or [
            opponent
            for opponent in candidate_opponents
            if opponent != "self_play"
        ]

    overall_best = interesting["overall_best_win_rate"]
    if overall_best is not None:
        candidate_outcomes = overall_best.get("outcomes", {}).get(
            "by_opponent", {}
        )
        candidates_for_target = candidate_hard_opponents(overall_best)
        if candidates_for_target:
            target = max(
                candidates_for_target,
                key=lambda opponent: candidate_outcomes[opponent].get(
                    "win_rate", -1.0
                ),
            )
            target_opponents = [target]
        else:
            target_opponents = []
        add_recommendation(
            overall_best,
            "highest_overall_win_rate",
            target_opponents,
        )
    for entry in interesting["hard_opponent_winners"]:
        add_recommendation(
            entry["candidate"],
            "best_against_hard_opponents",
            entry["hard_opponents_won"],
        )
    add_recommendation(
        interesting["most_behaviorally_distinct"],
        "most_behaviorally_distinct",
        hard_opponents,
    )
    add_recommendation(
        interesting["most_behaviorally_distinct_winner"],
        "most_behaviorally_distinct_with_at_least_50_percent_win_rate",
        hard_opponents,
    )
    add_recommendation(
        interesting["balanced_hard_opponent_and_diversity"],
        "balanced_hard_opponent_performance_and_diversity",
        hard_opponents,
    )
    for entry in interesting["per_descriptor_outliers"]:
        add_recommendation(
            entry["candidate"],
            f"descriptor_outlier:{entry['descriptor']}",
            hard_opponents,
        )

    if not recommendations:
        raise ValueError(
            "no interesting candidates were selected; provide a matching "
            "comparison JSON or adjust the analysis scope"
        )
    if candidate_limit < 1:
        raise ValueError("candidate_limit must be positive")
    archive_directory = Path(archive_directory)
    output_directory = Path(videos_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    selected_candidates = []
    seen_policies = set()
    checkpoint_cache = {}
    for recommendation in recommendations.values():
        candidate = recommendation["candidate"]
        generation = candidate["generation"]
        checkpoint = checkpoint_cache.get(generation)
        if checkpoint is None:
            checkpoint = load_best(
                archive_directory / f"generation_{generation:04d}.pt"
            )
            checkpoint_cache[generation] = checkpoint
        parameter_bytes = (
            checkpoint["population_values"][candidate["candidate_index"]]
            .detach()
            .cpu()
            .contiguous()
            .numpy()
            .tobytes()
        )
        policy_hash = hashlib.sha256(parameter_bytes).hexdigest()
        if policy_hash in seen_policies:
            continue
        seen_policies.add(policy_hash)
        selected_candidates.append(recommendation)
        if len(selected_candidates) >= candidate_limit:
            break

    grouped = {}
    for recommendation in selected_candidates:
        candidate = recommendation["candidate"]
        grouped.setdefault(candidate["generation"], []).append(recommendation)

    generated = []
    for generation, generation_recommendations in grouped.items():
        checkpoint_path = archive_directory / f"generation_{generation:04d}.pt"
        checkpoint = load_best(checkpoint_path)
        saved_opponent_names = checkpoint.get("opponents")
        if not saved_opponent_names:
            raise ValueError(
                f"generation {generation} checkpoint has no opponent metadata"
            )
        training_config = checkpoint.get("training_config") or {}
        saved_maps = checkpoint.get(
            "map_paths",
            [checkpoint.get("map_path")],
        )
        selected_maps = [str(path) for path in maps] if maps else list(saved_maps)
        if not selected_maps:
            raise ValueError(f"generation {generation} checkpoint has no map metadata")
        unavailable_maps = [
            path for path in selected_maps if path not in saved_maps
        ]
        if unavailable_maps:
            raise ValueError(
                "video maps must be part of the checkpoint maps: "
                + ", ".join(unavailable_maps)
            )
        game = Game(
            None,
            None,
            selected_maps[0],
            GameConfig(
                render=False,
                verbose=False,
                max_steps=int(checkpoint["max_steps"]),
            ),
        )
        saved_opponents = resolve_opponents(saved_opponent_names)
        problem = ConvLSTMProblem(
            game=game,
            opponents=saved_opponents,
            fitness_evaluator=resolve_fitness_evaluator(
                training_config.get("fitness_evaluator", "win_or_maximal_dominance"),
                game,
            ),
            outcome_weight=float(training_config.get("outcome_weight", 0.5)),
            device="cpu",
            num_actors=0,
            map_paths=saved_maps,
            population_size=len(checkpoint["population_values"]),
            hidden_dim=int(checkpoint.get("hidden_dim", 16)),
            opponent_names=saved_opponent_names,
            opponent_mode=training_config.get("opponent_mode", "persistent"),
        )
        population = _ArchivedPopulation(
            values=checkpoint["population_values"],
            evaluations=checkpoint["population_evals"],
        )
        generation_directory = output_directory / f"generation_{generation:04d}"
        try:
            candidate_reports = []
            for recommendation in generation_recommendations:
                candidate = recommendation["candidate"]
                target_opponents = (
                    list(opponents)
                    if opponents
                    else recommendation["opponents"]
                    or hard_opponents
                    or list(saved_opponent_names)
                )
                unavailable_opponents = [
                    name
                    for name in target_opponents
                    if name not in saved_opponent_names
                ]
                if unavailable_opponents:
                    raise ValueError(
                        "video opponents must be part of the checkpoint "
                        "opponents: " + ", ".join(unavailable_opponents)
                    )

                opponent_results = {}
                for opponent_name in target_opponents:
                    if maps:
                        candidate_maps = selected_maps
                    else:
                        map_performance = candidate.get(
                            "map_performance", {}
                        ).get("by_map", {})

                        def map_rank(map_path):
                            opponent_result = map_performance.get(
                                map_path, {}
                            ).get("by_opponent", {}).get(opponent_name)
                            if opponent_result is None:
                                return (0.0, 0)
                            outcomes = opponent_result["outcomes"]
                            return (
                                outcomes.get("win_rate") or 0.0,
                                outcomes.get("wins", 0)
                                - outcomes.get("losses", 0),
                            )

                        candidate_maps = sorted(
                            selected_maps,
                            key=map_rank,
                            reverse=True,
                        )
                    opponent_index = saved_opponent_names.index(opponent_name)
                    opponent_directory = (
                        generation_directory
                        / f"candidate_{candidate['candidate_index']}"
                        / opponent_name
                    )
                    opponent_results[opponent_name] = record_candidate_until_win(
                        problem,
                        population,
                        candidate["candidate_index"],
                        opponent_name,
                        saved_opponents[opponent_index],
                        candidate_maps,
                        opponent_directory,
                        max_attempts=max_attempts,
                        step_speed=step_speed,
                    )
                candidate_reports.append(
                    {
                        "generation": generation,
                        "candidate_index": candidate["candidate_index"],
                        "fitness": candidate["fitness"],
                        "descriptors": candidate["descriptors"],
                        "reasons": recommendation["reasons"],
                        "opponents": opponent_results,
                    }
                )
        finally:
            problem.close_evaluation_workers()
        attempts_report = {
            "schema_version": 1,
            "metadata": {
                "generation": generation,
                "purpose": "bounded interesting-candidate win-seeking video rerun",
                "max_attempts_per_candidate_opponent": max_attempts,
                "maps": selected_maps,
            },
            "candidates": candidate_reports,
        }
        attempts_path = generation_directory / "video_attempts.json"
        save_comparison(attempts_path, attempts_report)
        generated.append(
            {
                "generation": generation,
                "candidate_indices": [
                    item["candidate_index"] for item in candidate_reports
                ],
                "opponents": sorted(
                    {
                        name
                        for item in candidate_reports
                        for name in item["opponents"]
                    }
                ),
                "maps": selected_maps,
                "video_attempts_file": str(attempts_path),
                "candidates": candidate_reports,
            }
        )
    return {
        "videos_directory": str(output_directory),
        "candidate_limit": candidate_limit,
        "max_attempts_per_candidate_opponent": max_attempts,
        "selected_candidates": [
            {
                "generation": recommendation["candidate"]["generation"],
                "candidate_index": recommendation["candidate"][
                    "candidate_index"
                ],
                "reasons": recommendation["reasons"],
                "opponents": recommendation["opponents"],
            }
            for recommendation in selected_candidates
        ],
        "generated_video_attempts": generated,
    }


def _print_descriptor_statistics(statistics, indent="  "):
    print(
        f"{indent}mean_pairwise_distance="
        f"{statistics['mean_pairwise_distance']:.4f} "
        f"({statistics['mean_pairwise_distance_percent_of_maximum']:.2f}% "
        "of theoretical max)"
    )
    for metric in statistics["per_metric"]:
        print(
            f"{indent}{metric['name']}: "
            f"min={metric['min']:.4f} max={metric['max']:.4f} "
            f"mean={metric['mean']:.4f} std={metric['std']:.4f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Analyze one run's saved generations without replaying games."
    )
    parser.add_argument("--log-file", required=True, help="Run's JSONL generation log.")
    parser.add_argument(
        "--archive-generations",
        required=True,
        help="Directory containing generation_XXXX.pt checkpoints.",
    )
    parser.add_argument("--start-generation", type=int)
    parser.add_argument("--end-generation", type=int)
    parser.add_argument(
        "--bins",
        type=int,
        help="Uniform bins per descriptor; defaults to the run's logged setting or 3.",
    )
    parser.add_argument(
        "--k",
        type=int,
        help="DNS neighborhood size; defaults to the saved run setting.",
    )
    parser.add_argument(
        "--q",
        type=int,
        help="DNS infinite-score quota; defaults to the saved run setting.",
    )
    parser.add_argument(
        "--comparison-file",
        help=(
            "Candidate-level W/D/L comparison JSON. Defaults to comparison.json "
            "beside the log when present."
        ),
    )
    parser.add_argument(
        "--hard-opponent-count",
        type=int,
        default=2,
        help="Number of lowest-win-rate opponents treated as hardest (default 2).",
    )
    parser.add_argument(
        "--outlier-z-threshold",
        type=float,
        default=2.0,
        help=(
            "Minimum absolute leave-one-out descriptor z-score for an outlier "
            "(default 2; descriptive threshold, not an inferential test)."
        ),
    )
    parser.add_argument(
        "--charts-dir",
        help=(
            "Write training trend, descriptor-space, map, and metric-pair PNG "
            "charts to this directory. All unique descriptor pairs are plotted "
            "unless --descriptor-pairs is supplied."
        ),
    )
    parser.add_argument(
        "--descriptor-pairs",
        nargs="+",
        metavar="METRIC_X:METRIC_Y",
        help=(
            "Select descriptor pairs for individual scatter charts, e.g. "
            "'WorkersVsCombatants:NumberOfBarracks'. Defaults to all unique "
            "pairs when --charts-dir is enabled."
        ),
    )
    parser.add_argument(
        "--generate-videos",
        metavar="DIRECTORY",
        help="Re-evaluate selected interesting candidates and save comparison GIFs.",
    )
    parser.add_argument(
        "--video-opponents",
        nargs="+",
        help="Subset of checkpoint opponents for video evaluation; defaults to hardest.",
    )
    parser.add_argument(
        "--video-maps",
        nargs="+",
        help="Subset of checkpoint maps for video evaluation; defaults to all maps, tried in candidate-ranked order.",
    )
    parser.add_argument(
        "--video-win-attempts",
        type=int,
        default=10,
        help=(
            "Maximum attempts per interesting candidate/opponent; stop early "
            "after a win (default 10)."
        ),
    )
    parser.add_argument(
        "--video-candidate-limit",
        type=int,
        default=5,
        help="Maximum distinct interesting candidates to video (default 5).",
    )
    parser.add_argument(
        "--video-step-speed",
        type=float,
        default=30.0,
        help="Playback rate for generated GIFs.",
    )
    parser.add_argument("--output", help="Optional path for the full JSON analysis.")
    args = parser.parse_args()

    result = analyze_archive(
        args.log_file,
        args.archive_generations,
        start_generation=args.start_generation,
        end_generation=args.end_generation,
        bins=args.bins,
        k=args.k,
        q=args.q,
        comparison_file=args.comparison_file,
        hard_opponent_count=args.hard_opponent_count,
        outlier_z_threshold=args.outlier_z_threshold,
        charts_dir=args.charts_dir,
        descriptor_pairs=args.descriptor_pairs,
    )
    for generation in result["per_generation"]:
        coverage = generation["coverage"]
        outcomes = generation["training_evaluation_outcomes"]["overall"]
        print(
            f"generation={generation['generation']} "
            f"coverage={coverage['occupied_cells']}/{coverage['total_cells']} "
            f"({coverage['percentage']:.2f}%) "
            f"mean_pairwise="
            f"{generation['descriptor_statistics']['mean_pairwise_distance']:.4f} "
            f"({generation['descriptor_statistics']['mean_pairwise_distance_percent_of_maximum']:.2f}% max) "
            f"evaluation_W-D-L={outcomes['wins']}-{outcomes['draws']}-"
            f"{outcomes['losses']}"
        )
        _print_descriptor_statistics(generation["descriptor_statistics"])
    global_statistics = result["global_descriptor_statistics"]
    print(
        "Global descriptor statistics "
        f"({global_statistics['candidate_occurrences']} candidate occurrences; "
        "repeated survivors count repeatedly):"
    )
    _print_descriptor_statistics(global_statistics)
    map_coverage = result["map_elites"]["coverage"]
    dns_coverage = result["dns_equivalent"]["coverage"]
    print(
        "Map-Elites-equivalent archive: "
        f"{map_coverage['occupied_cells']}/{map_coverage['total_cells']} cells "
        f"({map_coverage['percentage']:.2f}%), "
        f"{result['map_elites']['elite_count']} elites"
    )
    print(
        "DNS-equivalent selection: "
        f"{dns_coverage['occupied_cells']}/{dns_coverage['total_cells']} cells "
        f"({dns_coverage['percentage']:.2f}%), "
        f"population={result['dns_equivalent']['population_size']} "
        f"k={result['dns_equivalent']['k']} q={result['dns_equivalent']['q']}"
    )
    archive_outcomes = result["archive_outcomes"]
    print(
        "Archive evaluation W-D-L="
        f"{archive_outcomes['overall']['wins']}-"
        f"{archive_outcomes['overall']['draws']}-"
        f"{archive_outcomes['overall']['losses']} "
        f"(win rate={archive_outcomes['overall']['win_rate']})"
    )
    for opponent, outcome in archive_outcomes["by_opponent"].items():
        print(
            f"  {opponent}: W-D-L={outcome['wins']}-{outcome['draws']}-"
            f"{outcome['losses']} win_rate={outcome['win_rate']}"
        )
    map_report = result["map_analysis"]
    map_data = (
        map_report["training_log"]
        or map_report["comparison_file"]
    )
    if map_data:
        print(
            "Map analysis source="
            f"{'training log' if map_report['training_log'] else 'comparison subset'}"
        )
        for map_path, summary in sorted(map_data["by_map"].items()):
            outcome = summary["overall"]["outcomes"]
            diversity = (
                summary["overall"].get("descriptor_statistics") or {}
            ).get("mean_pairwise_distance")
            print(
                f"  {Path(map_path).name}: W-D-L={outcome['wins']}-"
                f"{outcome['draws']}-{outcome['losses']} "
                f"win_rate={outcome['win_rate']} "
                f"mean_pairwise_descriptor_distance={diversity}"
            )
        for opponent, profile in sorted(map_data.get("by_opponent", {}).items()):
            descriptor_profile = profile.get("descriptor_profile", {})
            if descriptor_profile:
                metrics = ", ".join(
                    f"{name}={value:.3f}"
                    for name, value in descriptor_profile.items()
                )
                print(f"  {opponent} descriptor profile: {metrics}")
        rankings = map_report["rankings"]
        for label, key in (
            ("hardest map", "hardest_map_by_win_rate"),
            ("easiest map", "easiest_map_by_win_rate"),
            (
                "most diverse map",
                "most_diverse_map_by_mean_pairwise_descriptor_distance",
            ),
            (
                "most opponent-sensitive map",
                "map_with_largest_opponent_win_rate_range",
            ),
        ):
            if rankings.get(key) is not None:
                print(f"  {label}={Path(rankings[key]).name}")
        if map_report["ranking_source"] == "comparison_file_subset":
            print(
                "  Note: these map results cover only candidates in the "
                "comparison file, not each full training generation."
            )
    interesting = result["most_interesting_candidates"]
    if interesting["overall_best_win_rate"] is not None:
        candidate = interesting["overall_best_win_rate"]
        outcome = candidate["outcomes"]["overall"]
        print(
            "Best compared-candidate win rate: "
            f"generation={candidate['generation']} "
            f"candidate={candidate['candidate_index']} "
            f"W-D-L={outcome['wins']}-{outcome['draws']}-{outcome['losses']} "
            f"rate={outcome['win_rate']:.3f}"
        )
    for candidate in result["comparison_candidates"]:
        outcome = candidate["outcomes"]["overall"]
        print(
            "compared_candidate="
            f"generation_{candidate['generation']:04d}_"
            f"candidate_{candidate['candidate_index']} "
            f"W-D-L={outcome['wins']}-{outcome['draws']}-{outcome['losses']} "
            f"win/draw/loss={outcome['win_rate']:.3f}/"
            f"{outcome['draw_rate']:.3f}/{outcome['loss_rate']:.3f}"
        )
        best_maps = candidate.get("map_performance", {}).get(
            "best_map_by_opponent", {}
        )
        if best_maps:
            print(
                "  best maps by opponent: "
                + ", ".join(
                    f"{opponent}={Path(map_path).name}"
                    for opponent, map_path in best_maps.items()
                    if map_path is not None
                )
            )
    for entry in interesting["hard_opponent_winners"]:
        candidate = entry["candidate"]
        print(
            "hard_opponent_winner="
            f"generation_{candidate['generation']:04d}_"
            f"candidate_{candidate['candidate_index']} "
            f"opponents={','.join(entry['hard_opponents_won'])}"
        )
    for entry in interesting["per_descriptor_outliers"]:
        candidate = entry["candidate"]
        print(
            f"descriptor_outlier={entry['descriptor']} "
            f"generation_{candidate['generation']:04d}_"
            f"candidate_{candidate['candidate_index']} "
            f"z={entry['z_score_vs_generation_peers']:.2f}"
        )
    distinct = interesting["most_behaviorally_distinct"]
    if distinct is not None:
        print(
            "Most behaviorally distinct: "
            f"generation={distinct['generation']} "
            f"candidate={distinct['candidate_index']} "
            f"mean_peer_distance="
            f"{distinct['mean_distance_to_generation_peers']:.4f}"
        )
    if args.generate_videos:
        video_result = generate_interesting_candidate_videos(
            result,
            args.archive_generations,
            args.generate_videos,
            opponents=args.video_opponents,
            maps=args.video_maps,
            candidate_limit=args.video_candidate_limit,
            step_speed=args.video_step_speed,
            max_attempts=args.video_win_attempts,
        )
        result["generated_videos"] = video_result
        print(f"saved_interesting_videos={video_result['videos_directory']}")
        for candidate in video_result["selected_candidates"]:
            print(
                "  video_candidate="
                f"generation_{candidate['generation']:04d}_"
                f"candidate_{candidate['candidate_index']} "
                f"reasons={','.join(candidate['reasons'])}"
            )
        for generation in video_result["generated_video_attempts"]:
            for candidate in generation["candidates"]:
                for opponent, attempt in candidate["opponents"].items():
                    status = (
                        f"win found after {attempt['attempts']} attempt(s)"
                        if attempt["win_found"]
                        else f"no win in {attempt['attempts']} attempt(s)"
                    )
                    print(
                        f"  video_result=generation_{generation['generation']:04d}_"
                        f"candidate_{candidate['candidate_index']} "
                        f"opponent={opponent}: {status}; "
                        f"report={generation['video_attempts_file']}"
                    )
    if result.get("charts"):
        print(f"saved_charts={args.charts_dir}")
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"saved_analysis={output_path}")


if __name__ == "__main__":
    main()
