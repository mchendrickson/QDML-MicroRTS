import json
from pathlib import Path
import tempfile
import unittest

import torch

from neuroevolution_dns.archive_analysis import (
    _interesting_candidates,
    _resolve_descriptor_pairs,
    analyze_archive,
)
from neuroevolution_dns.checkpoint import save_generation_checkpoint


class ArchiveAnalysisTests(unittest.TestCase):
    def test_descriptor_pair_selection_defaults_to_all_and_accepts_subset(self):
        metrics = [
            {"name": name, "min": -1.0, "max": 1.0}
            for name in ("alpha", "beta", "gamma", "delta", "epsilon")
        ]

        self.assertEqual(len(_resolve_descriptor_pairs(metrics)), 10)
        self.assertEqual(
            _resolve_descriptor_pairs(
                metrics,
                ["gamma:alpha", "epsilon:beta"],
            ),
            [(2, 0), (4, 1)],
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            _resolve_descriptor_pairs(metrics, ["alpha:beta", "beta:alpha"])
        with self.assertRaisesRegex(ValueError, "unknown descriptor"):
            _resolve_descriptor_pairs(metrics, ["alpha:missing"])

    def test_self_play_is_not_ranked_as_a_fixed_hard_opponent(self):
        interesting = _interesting_candidates(
            [
                {
                    "generation": 1,
                    "fitness": torch.tensor([1.0, 0.8, 0.6]),
                    "descriptors": torch.tensor([[0.5], [-0.5], [0.2]]),
                }
            ],
            [{"name": "x", "min": -1.0, "max": 1.0}],
            [],
            {
                "by_opponent": {
                    "easy": {"win_rate": 0.8},
                    "hard": {"win_rate": 0.2},
                    "self_play": {"win_rate": 0.0},
                }
            },
            hard_opponent_count=2,
            outlier_z_threshold=2.0,
        )

        self.assertEqual(interesting["hardest_opponents"], ["hard", "easy"])

    def test_analysis_reconstructs_both_archives_from_generation_checkpoints(self):
        class Population:
            def __init__(self, evaluations):
                self.evals = torch.tensor(evaluations, dtype=torch.float32)
                self.values = torch.zeros((len(evaluations), 1))

            def argbest(self):
                return int(torch.argmax(self.evals[:, 0]).item())

        class Searcher:
            population_buckets = None

            def __init__(self, evaluations):
                self.population = Population(evaluations)

        metadata = {
            "seed": 12,
            "descriptors": [
                {"name": "x", "min": -1.0, "max": 1.0},
                {"name": "y", "min": -1.0, "max": 1.0},
            ],
            "coverage_bins": 3,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "archive"
            log_path = root / "log.jsonl"
            for generation, evaluations in (
                (1, [[0.1, -1.0, -1.0], [0.2, 0.0, 0.0]]),
                (2, [[0.9, -0.9, -0.9], [0.3, 1.0, 1.0]]),
            ):
                save_generation_checkpoint(
                    archive,
                    Searcher(evaluations),
                    generation=generation,
                    map_path="map.xml",
                    max_steps=10,
                    training_config={"k": 2, "q": 1},
                    run_metadata=metadata,
                )
            log_records = [
                {
                    "generation": 1,
                    "opponent_outcomes": {
                        "coacAI": {
                            "evaluated_candidates": 2,
                            "matches": 2,
                            "wins": 0,
                            "draws": 0,
                            "losses": 2,
                            "best_wdl": {"wins": 0, "draws": 0, "losses": 1},
                        }
                    },
                },
                {
                    "generation": 2,
                    "opponent_outcomes": {
                        "coacAI": {
                            "evaluated_candidates": 2,
                            "matches": 2,
                            "wins": 1,
                            "draws": 0,
                            "losses": 1,
                            "best_wdl": {"wins": 1, "draws": 0, "losses": 0},
                        }
                    },
                },
            ]
            comparison_path = root / "comparison.json"
            comparison_path.write_text(
                json.dumps(
                    {
                        "candidates": [
                            {
                                "index": 0,
                                "fitness": 0.9,
                                "descriptors": {
                                    "x": -0.9,
                                    "y": -0.9,
                                },
                                "summary": {
                                    "candidate_wins": 2,
                                    "candidate_draws": 0,
                                    "candidate_losses": 0,
                                },
                                "opponents": {
                                    "coacAI": {
                                        "candidate_wins": 1,
                                        "candidate_draws": 0,
                                        "candidate_losses": 1,
                                        "maps": [
                                            {
                                                "map_path": "map-a.xml",
                                                "outcome": "win",
                                                "win_loss": 1.0,
                                                "metrics": {"x": -0.8, "y": -0.8},
                                            },
                                            {
                                                "map_path": "map-b.xml",
                                                "outcome": "loss",
                                                "win_loss": -1.0,
                                                "metrics": {"x": -0.7, "y": -0.9},
                                            },
                                        ],
                                    }
                                },
                            },
                            {
                                "index": 1,
                                "fitness": 0.3,
                                "descriptors": {
                                    "x": 1.0,
                                    "y": 1.0,
                                },
                                "summary": {
                                    "candidate_wins": 1,
                                    "candidate_draws": 1,
                                    "candidate_losses": 0,
                                },
                                "opponents": {
                                    "coacAI": {
                                        "candidate_wins": 0,
                                        "candidate_draws": 0,
                                        "candidate_losses": 2,
                                        "maps": [
                                            {
                                                "map_path": "map-a.xml",
                                                "outcome": "loss",
                                                "win_loss": -1.0,
                                                "metrics": {"x": 1.0, "y": 1.0},
                                            },
                                            {
                                                "map_path": "map-b.xml",
                                                "outcome": "loss",
                                                "win_loss": -1.0,
                                                "metrics": {"x": 1.0, "y": 1.0},
                                            },
                                        ],
                                    }
                                },
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            map_summary = {
                "outcomes": {
                    "wins": 1,
                    "draws": 0,
                    "losses": 1,
                    "matches": 2,
                    "win_rate": 0.5,
                    "draw_rate": 0.0,
                    "loss_rate": 0.5,
                },
                "fitness": {
                    "count": 2,
                    "mean": 0.5,
                    "best": 0.9,
                    "worst": 0.1,
                },
                "descriptor_statistics": {
                    "mean_pairwise_distance": 0.4,
                    "per_metric": {
                        "x": {"mean": 0.0, "std": 0.5, "min": -1.0, "max": 1.0},
                        "y": {"mean": 0.0, "std": 0.5, "min": -1.0, "max": 1.0},
                    },
                },
            }
            log_records[1]["map_analysis"] = {
                "by_map": {
                    "map.xml": {
                        "overall": map_summary,
                        "by_opponent": {"coacAI": map_summary},
                    }
                },
                "by_opponent": {
                    "coacAI": {
                        "overall": map_summary,
                        "by_map": {"map.xml": map_summary},
                    }
                },
            }
            log_path.write_text(
                "\n".join(json.dumps(record) for record in log_records) + "\n",
                encoding="utf-8",
            )
            charts = root / "charts"
            result = analyze_archive(
                log_path,
                archive,
                hard_opponent_count=1,
                charts_dir=charts,
            )
            self.assertTrue(Path(result["charts"]["training_trends"]).exists())
            self.assertTrue(Path(result["charts"]["descriptor_space"]).exists())
            self.assertTrue(Path(result["charts"]["map_analysis"]).exists())
            self.assertEqual(len(result["charts"]["descriptor_pair_charts"]), 1)
            pair_chart = result["charts"]["descriptor_pair_charts"][0]
            self.assertEqual(pair_chart["metrics"], ["x", "y"])
            self.assertTrue(Path(pair_chart["path"]).exists())
            self.assertEqual(
                len(result["charts"]["grid_projection_metrics"]),
                2,
            )
            selected_result = analyze_archive(
                log_path,
                archive,
                hard_opponent_count=1,
                charts_dir=root / "selected-charts",
                descriptor_pairs=["y:x"],
            )
            selected_pair_charts = selected_result["charts"][
                "descriptor_pair_charts"
            ]
            self.assertEqual(len(selected_pair_charts), 1)
            self.assertEqual(selected_pair_charts[0]["metrics"], ["y", "x"])
            self.assertTrue(Path(selected_pair_charts[0]["path"]).exists())

        self.assertEqual(result["candidate_occurrences"], 4)
        self.assertEqual(result["map_elites"]["elite_count"], 3)
        self.assertEqual(result["dns_equivalent"]["population_size"], 3)
        self.assertEqual(len(result["per_generation"]), 2)
        self.assertEqual(
            result["per_generation"][1]["training_map_analysis"]["by_map"][
                "map.xml"
            ]["overall"]["outcomes"]["matches"],
            2,
        )
        self.assertEqual(
            result["map_analysis"]["training_log"]["available_generations"],
            1,
        )
        self.assertEqual(
            result["map_analysis"]["rankings"][
                "most_diverse_map_by_mean_pairwise_descriptor_distance"
            ],
            "map.xml",
        )
        compared = result["comparison_candidates"][0]
        self.assertEqual(
            compared["map_performance"]["best_map_by_opponent"]["coacAI"],
            "map-a.xml",
        )
        self.assertGreater(
            result["map_analysis"]["comparison_file"]["by_map"]["map-a.xml"][
                "overall"
            ]["descriptor_statistics"]["mean_pairwise_distance"],
            0.0,
        )
        self.assertEqual(result["descriptor_metrics"][0]["name"], "x")
        first_generation_stats = result["per_generation"][0][
            "descriptor_statistics"
        ]
        self.assertEqual(first_generation_stats["per_metric"][0]["min"], -1.0)
        self.assertEqual(first_generation_stats["per_metric"][0]["max"], 0.0)
        self.assertEqual(first_generation_stats["per_metric"][0]["mean"], -0.5)
        self.assertEqual(first_generation_stats["per_metric"][0]["std"], 0.5)
        self.assertAlmostEqual(
            first_generation_stats["mean_pairwise_distance"],
            2**0.5,
        )
        self.assertAlmostEqual(
            first_generation_stats[
                "mean_pairwise_distance_percent_of_maximum"
            ],
            50.0,
            places=5,
        )
        global_stats = result["global_descriptor_statistics"]
        self.assertEqual(global_stats["candidate_occurrences"], 4)
        self.assertEqual(global_stats["per_metric"][0]["min"], -1.0)
        self.assertEqual(global_stats["per_metric"][0]["max"], 1.0)
        self.assertAlmostEqual(global_stats["per_metric"][0]["mean"], -0.225)
        self.assertAlmostEqual(
            global_stats["per_metric"][0]["std"],
            0.651875**0.5,
            places=6,
        )
        self.assertAlmostEqual(
            global_stats["mean_pairwise_distance"],
            6.9 * (2**0.5) / 6,
            places=6,
        )
        self.assertAlmostEqual(
            result["archive_outcomes"]["overall"]["win_rate"],
            0.25,
        )
        self.assertEqual(
            result["archive_outcomes"]["by_opponent"]["coacAI"]["matches"],
            4,
        )
        self.assertEqual(
            result["per_generation"][1]["training_evaluation_outcomes"][
                "by_opponent"
            ]["coacAI"]["win_rate"],
            0.5,
        )
        interesting = result["most_interesting_candidates"]
        self.assertEqual(interesting["hardest_opponents"], ["coacAI"])
        self.assertEqual(
            interesting["overall_best_win_rate"]["candidate_index"],
            0,
        )
        self.assertEqual(
            interesting["hard_opponent_winners"][0]["candidate"][
                "candidate_index"
            ],
            0,
        )
        self.assertEqual(
            interesting["most_behaviorally_distinct_winner"]["candidate_index"],
            0,
        )
        self.assertEqual(interesting["per_descriptor_outliers"], [])


if __name__ == "__main__":
    unittest.main()
