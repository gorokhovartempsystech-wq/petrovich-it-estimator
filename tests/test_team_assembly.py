import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from tempfile import TemporaryDirectory

import pandas as pd

from team_assembly import (KEY, LEAD, STREAM, SYSTEMS, add_early_features, fit_group_median,
                           forecast, forecast_hours, run_batch)


class ForecastTest(unittest.TestCase):
    def test_hybrid_uses_group_only_for_complete_known_inputs_with_few_systems(self):
        examples = pd.DataFrame({
            STREAM: ["A"] * 5,
            LEAD: ["X", "X", "Y", "", "X"],
            SYSTEMS: ["One, one, Two", "One, Two, Three, Four", "One", "One", ""],
        })
        train = examples.iloc[[0] * 10 + [1] * 10 + [3] * 10].assign(
            y_true=[100] * 10 + [200] * 10 + [50] * 10)
        params = fit_group_median(add_early_features(train))
        params["median"] = 60
        actual, reasons = forecast_hours(examples, params, "hybrid")
        self.assertEqual(actual.tolist(), [80, 60, 60, 60, 60])
        self.assertIn("группы", reasons[0])
        self.assertIn("4 и более систем", reasons[1])
        self.assertIn("новая группа", reasons[2])
        self.assertTrue(all("неполные" in reason for reason in reasons[3:]))

    def test_group_mode_adjusts_known_groups_and_preserves_days(self):
        examples = pd.DataFrame({
            STREAM: ["A", "B"], LEAD: ["X", "Y"], SYSTEMS: ["One", "Two, Three"],
        })
        train = examples.iloc[[0] * 10 + [1] * 10].assign(y_true=[100] * 10 + [4] * 10)
        bundle = {
            "selected": {"hours": "median", "days": "median"},
            "models": {
                "hours": {"median": 52.0, "known": [], "models": {"median": 52.0}},
                "days": {"median": 49, "known": [], "models": {"median": 49}},
            },
            "group_median_hours": fit_group_median(add_early_features(train)),
        }
        inputs = pd.concat([examples, examples.iloc[[0]].assign(**{LEAD: "Unknown"})],
                           ignore_index=True).assign(Key=["K2", "K1", "K3"])
        bundle["selected"]["hours"] = "hybrid"
        baseline = forecast(inputs, bundle, mode="baseline")
        self.assertEqual(baseline["Трудозатраты, ч"].tolist(), [52, 52, 52])
        default = forecast(inputs, bundle)
        self.assertEqual(default["Трудозатраты, ч"].tolist(), [76, 28, 52])
        pd.testing.assert_frame_equal(default, forecast(inputs, bundle, mode="hybrid"))
        for field in [LEAD, SYSTEMS]:
            pd.testing.assert_frame_equal(forecast(inputs.drop(columns=field), bundle), baseline)
        four = inputs.assign(**{SYSTEMS: "A,B,C,D"})
        pd.testing.assert_frame_equal(forecast(four, bundle), baseline)
        with TemporaryDirectory() as work:
            source, out = Path(work)/"in.csv", Path(work)/"out.csv"
            inputs.to_csv(source, index=False)
            run_batch(bundle, source, out)
            pd.testing.assert_frame_equal(pd.read_csv(out), default, check_dtype=False)
        result = forecast(inputs, bundle, mode="group-median")
        self.assertEqual(result[KEY].tolist(), ["K2", "K1", "K3"])
        self.assertEqual(result["Трудозатраты, ч"].tolist(), [76, 28, 52])
        self.assertEqual(result["Размер"].tolist(), ["M", "S", "M"])
        pd.testing.assert_series_equal(result["Длительность, дни"], baseline["Длительность, дни"])
        with self.assertRaisesRegex(ValueError, "пересобрать"):
            forecast(inputs, {k: v for k, v in bundle.items() if k != "group_median_hours"},
                     mode="group-median")

    def test_numeric_lead_time_is_blank_for_an_extreme_only_batch(self):
        bundle = {
            "selected": {"hours": "median", "days": "median"},
            "models": {
                "hours": {"median": 320, "known": [], "models": {"median": 320}},
                "days": {"median": 49, "known": [], "models": {"median": 49}},
            },
        }
        inputs = pd.DataFrame({KEY: ["TEST-01"], STREAM: ["Тест"]})
        result = forecast(inputs, bundle)
        self.assertEqual(result["Размер"].item(), "Extreme L")
        self.assertTrue(pd.isna(result["Длительность, дни"].item()))
        self.assertEqual(result["Плановый срок"].item(), "Требует отдельной оценки")

    def test_batch_csv_and_excel_give_the_same_forecast_in_input_order(self):
        bundle = {
            "selected": {"hours": "median", "days": "median"},
            "models": {
                "hours": {"median": 52, "known": [], "models": {"median": 52}},
                "days": {"median": 49, "known": [], "models": {"median": 49}},
            },
        }
        inputs = pd.DataFrame({KEY: ["0002", "0001"], STREAM: ["Тест", ""]})
        with TemporaryDirectory() as working_dir:
            path = Path(working_dir)
            csv_input, excel_input = path / "input.csv", path / "input.xlsx"
            csv_output, excel_output = path / "output.csv", path / "output.xlsx"
            inputs.to_csv(csv_input, index=False)
            inputs.to_excel(excel_input, index=False)
            run_batch(bundle, csv_input, excel_output)
            run_batch(bundle, excel_input, csv_output)
            actual_csv = pd.read_csv(csv_output, dtype={KEY: str})
            actual_excel = pd.read_excel(excel_output, dtype={KEY: str})
            pd.testing.assert_frame_equal(actual_csv, actual_excel)
            self.assertEqual(actual_csv[KEY].tolist(), ["0002", "0001"])
            with self.assertRaises(ValueError):
                run_batch(bundle, csv_input, csv_input)
            pd.testing.assert_frame_equal(
                pd.read_csv(csv_input, dtype=str, keep_default_na=False), inputs)
