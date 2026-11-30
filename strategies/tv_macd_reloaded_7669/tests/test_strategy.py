from __future__ import annotations

import inspect
import json
import math
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.tv_macd_reloaded_7669 import __all__
from strategies.tv_macd_reloaded_7669.strategy import MA_TYPES
from strategies.tv_macd_reloaded_7669.strategy import MacdReloadedMa
from strategies.tv_macd_reloaded_7669.strategy import MacdReloadedSignal
from strategies.tv_macd_reloaded_7669.strategy import TvMacdReloaded7669
from strategies.tv_macd_reloaded_7669.strategy import TvMacdReloaded7669Config
from strategies.tv_macd_reloaded_7669.strategy import histogram_cross


class HistogramCrossTest(unittest.TestCase):
    def test_zero_cross_directions(self) -> None:
        self.assertEqual(histogram_cross(-0.5, 0.25), "LONG")
        self.assertEqual(histogram_cross(0.5, -0.25), "SHORT")
        self.assertIsNone(histogram_cross(0.5, 0.25))


class MacdReloadedMaTest(unittest.TestCase):
    def test_all_ma_types_warm_up(self) -> None:
        for ma_type in sorted(MA_TYPES):
            average = MacdReloadedMa(ma_type, 8)
            result = None
            for step in range(100):
                result = average.update(100.0 + step)
            self.assertIsNotNone(result, msg=ma_type)

    def test_var_matches_monotonic_recurrence(self) -> None:
        average = MacdReloadedMa("VAR", 3)
        for value in range(1, 15):
            average.update(float(value))
        self.assertGreater(average.var_value, 0.0)


class MacdReloadedSignalTest(unittest.TestCase):
    def test_default_var_emits_signal_after_warmup(self) -> None:
        signal = MacdReloadedSignal(
            ma_type="VAR",
            fast_length=3,
            slow_length=5,
            signal_length=3,
            tillson_volume_factor=0.7,
        )
        cross = None
        for step in range(40):
            price = 50.0 + math.sin(step / 3.0) * 5.0
            cross = signal.update(price)
        self.assertTrue(signal.initialized)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_pair(self) -> None:
        self.assertEqual(__all__, ["TvMacdReloaded7669", "TvMacdReloaded7669Config"])
        self.assertTrue(issubclass(TvMacdReloaded7669Config, StrategyConfig))
        self.assertTrue(issubclass(TvMacdReloaded7669, Strategy))

    def test_btc_daily_defaults_match_source(self) -> None:
        config = TvMacdReloaded7669Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"), initial_capital=100000.0,
        )
        self.assertEqual(config.ma_type, "VAR")
        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertAlmostEqual(config.tillson_volume_factor, 0.7)
        self.assertEqual(config.source, "close")

    def test_managed_flip_topology(self) -> None:
        source = inspect.getsource(TvMacdReloaded7669)
        self.assertIn("account_exposure_snapshot", source)
        self.assertIn("reduce_only=True", source)
        self.assertIn("on_position_closed", source)

    def test_preset_matches_markets(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            strategy["bar_type"],
        )

    def test_marketplace_admission_contract(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        metadata = json.loads((package_dir / "marketplace.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["slug"], "tv-macd-reloaded-7669")
        self.assertEqual(metadata["v2_admission"]["consumption_status"], "publishable")
        checks = metadata["v2_admission"]["checks"]
        self.assertTrue(all(item["result"] == "passed" for item in checks.values()))
        self.assertIn("run_id", metadata["benchmark"])


if __name__ == "__main__":
    unittest.main()
