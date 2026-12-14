"""Integration tests for data generation, validation, and chronological splitting."""

import unittest

from aqi_ml.data.generator import generate_monitoring_dataset
from aqi_ml.data.validation import validate_and_clean_dataset
from aqi_ml.models.trainer import split_chronological


class TestPipelineIntegration(unittest.TestCase):
    def test_generate_validate_and_split(self) -> None:
        raw_df = generate_monitoring_dataset(
            start_date="2024-01-01",
            end_date="2025-03-31",
            seed=7,
        )
        clean_df, summary = validate_and_clean_dataset(raw_df)
        self.assertEqual(summary.station_count, 5)
        self.assertEqual(summary.duplicate_keys, 0)
        self.assertGreater(summary.total_rows, 2000)

        train_df, test_df = split_chronological(clean_df, cutoff_date="2025-01-01")
        self.assertLess(train_df["date"].max(), test_df["date"].min())


if __name__ == "__main__":
    unittest.main()
