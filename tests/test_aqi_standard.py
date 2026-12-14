"""Unit tests for EPA AQI breakpoint calculations and risk classification."""

import unittest

from aqi_ml.data.aqi_standard import (
    classify_aqi_risk,
    compute_aqi_from_pollutants,
    compute_subindex,
)


class TestAQIStandard(unittest.TestCase):
    def test_pm25_breakpoint_boundaries(self) -> None:
        self.assertAlmostEqual(compute_subindex("pm25_ugm3", 0.0), 0.0, places=3)
        self.assertAlmostEqual(compute_subindex("pm25_ugm3", 9.0), 50.0, places=3)
        self.assertAlmostEqual(compute_subindex("pm25_ugm3", 35.4), 100.0, places=3)
        self.assertEqual(compute_subindex("pm25_ugm3", 500.0), 500.0)

    def test_dominant_pollutant_selection(self) -> None:
        aqi, dominant = compute_aqi_from_pollutants(
            {
                "pm25_ugm3": 45.0,
                "pm10_ugm3": 60.0,
                "no2_ppb": 22.0,
                "so2_ppb": 10.0,
                "co_ppm": 0.9,
                "o3_ppb": 35.0,
            }
        )
        self.assertGreater(aqi, 100.0)
        self.assertEqual(dominant, "PM2.5")

    def test_risk_classification_tiers(self) -> None:
        self.assertEqual(classify_aqi_risk(32.4), "Good")
        self.assertEqual(classify_aqi_risk(75.0), "Moderate")
        self.assertEqual(classify_aqi_risk(125.0), "Unhealthy for Sensitive Groups")
        self.assertEqual(classify_aqi_risk(175.0), "Unhealthy")
        self.assertEqual(classify_aqi_risk(240.0), "Very Unhealthy")
        self.assertEqual(classify_aqi_risk(360.0), "Hazardous")


if __name__ == "__main__":
    unittest.main()
