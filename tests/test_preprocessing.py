"""Unit tests for feature engineering and Scikit-learn preprocessing pipeline."""

import unittest

import numpy as np
import pandas as pd

from aqi_ml.features.preprocessing import RAW_MODEL_FEATURES, build_preprocessor


class TestPreprocessing(unittest.TestCase):
    def test_preprocessor_handles_missing_and_unseen_station(self) -> None:
        train_df = pd.DataFrame(
            [
                {
                    "date": "2024-01-15",
                    "pm25_ugm3": 35.0,
                    "pm10_ugm3": 70.0,
                    "no2_ppb": 30.0,
                    "so2_ppb": 12.0,
                    "co_ppm": 1.1,
                    "o3_ppb": 28.0,
                    "temperature_c": 10.0,
                    "humidity_pct": 70.0,
                    "wind_speed_ms": 2.1,
                    "pressure_hpa": 1016.0,
                    "precipitation_mm": 0.0,
                    "station_id": "STN-IND-01",
                    "zone_type": "Industrial",
                },
                {
                    "date": "2024-07-20",
                    "pm25_ugm3": 14.0,
                    "pm10_ugm3": 32.0,
                    "no2_ppb": 18.0,
                    "so2_ppb": 6.0,
                    "co_ppm": 0.6,
                    "o3_ppb": 52.0,
                    "temperature_c": 29.0,
                    "humidity_pct": 48.0,
                    "wind_speed_ms": 3.8,
                    "pressure_hpa": 1011.0,
                    "precipitation_mm": 4.2,
                    "station_id": "STN-CST-05",
                    "zone_type": "Coastal Background",
                },
            ]
        )[list(RAW_MODEL_FEATURES)]

        test_df = pd.DataFrame(
            [
                {
                    "date": "2025-03-10",
                    "pm25_ugm3": np.nan,
                    "pm10_ugm3": 55.0,
                    "no2_ppb": 25.0,
                    "so2_ppb": np.nan,
                    "co_ppm": 1.0,
                    "o3_ppb": 35.0,
                    "temperature_c": 18.0,
                    "humidity_pct": 60.0,
                    "wind_speed_ms": 2.5,
                    "pressure_hpa": 1014.0,
                    "precipitation_mm": 0.0,
                    "station_id": "STN-NEW-99",
                    "zone_type": "Suburban",
                }
            ]
        )[list(RAW_MODEL_FEATURES)]

        pre = build_preprocessor()
        X_train_t = pre.fit_transform(train_df)
        X_test_t = pre.transform(test_df)

        self.assertEqual(X_train_t.shape[1], X_test_t.shape[1])
        self.assertFalse(np.isnan(X_test_t).any())


if __name__ == "__main__":
    unittest.main()
