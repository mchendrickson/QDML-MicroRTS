import unittest

import torch

from neuroevolution_dns.descriptor_analysis import (
    descriptor_cells,
    descriptor_population_summary,
    descriptor_statistics,
    map_elites_indices,
    theoretical_max_descriptor_distance,
)


class DescriptorAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.metrics = [
            {"name": "left_right", "min": -1.0, "max": 1.0},
            {"name": "early_late", "min": -1.0, "max": 1.0},
        ]

    def test_cells_include_both_range_endpoints(self):
        descriptors = torch.tensor(
            [
                [-1.0, -1.0],
                [0.0, 0.0],
                [1.0, 1.0],
            ]
        )

        self.assertEqual(
            descriptor_cells(descriptors, self.metrics, bins=3),
            [(0, 0), (1, 1), (2, 2)],
        )

    def test_summary_reports_spread_coverage_and_top_novel_candidate(self):
        fitness = torch.tensor([0.1, 0.5, 0.3])
        descriptors = torch.tensor(
            [
                [-1.0, -0.5],
                [0.0, 0.0],
                [1.0, 0.5],
            ]
        )
        novelty = torch.tensor([0.1, float("inf"), 0.2])

        summary = descriptor_population_summary(
            fitness,
            descriptors,
            novelty,
            self.metrics,
            bins=3,
        )

        self.assertEqual(summary["coverage"]["occupied_cells"], 3)
        self.assertAlmostEqual(summary["coverage"]["percentage"], 100 / 3)
        self.assertEqual(summary["most_diverse_candidate"]["index"], 1)
        self.assertTrue(summary["most_diverse_candidate"]["novelty_is_infinite"])
        self.assertEqual(
            summary["most_diverse_candidate"]["descriptors"],
            {"left_right": 0.0, "early_late": 0.0},
        )
        self.assertAlmostEqual(summary["per_metric"][0]["std"], (2 / 3) ** 0.5)

    def test_map_elites_keeps_highest_fitness_per_cell(self):
        fitness = torch.tensor([0.2, 0.8, 0.4])
        descriptors = torch.tensor(
            [
                [-0.9, -0.9],
                [-0.8, -0.8],
                [0.9, 0.9],
            ]
        )

        self.assertEqual(
            map_elites_indices(fitness, descriptors, self.metrics, bins=3),
            [1, 2],
        )

    def test_statistics_include_per_metric_spread_and_all_pairwise_distance(self):
        descriptors = torch.tensor([[0.0], [2.0], [4.0]])
        metrics = [{"name": "x", "min": -1.0, "max": 5.0}]

        statistics = descriptor_statistics(descriptors, metrics)

        self.assertEqual(
            statistics["per_metric"],
            [
                {
                    "name": "x",
                    "mean": 2.0,
                    "std": (8 / 3) ** 0.5,
                    "min": 0.0,
                    "max": 4.0,
                }
            ],
        )
        self.assertAlmostEqual(
            statistics["mean_pairwise_distance"],
            8 / 3,
            places=6,
        )
        self.assertAlmostEqual(
            statistics["theoretical_max_pairwise_distance"],
            6.0,
        )
        self.assertAlmostEqual(
            statistics["mean_pairwise_distance_percent_of_maximum"],
            8 / 18 * 100,
            places=5,
        )
        self.assertAlmostEqual(
            theoretical_max_descriptor_distance(self.metrics),
            2**0.5 * 2,
        )


if __name__ == "__main__":
    unittest.main()
