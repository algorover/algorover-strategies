from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.cvd_divergence as strategy_package
from strategies.cvd_divergence.strategy import CvdDivergence
from strategies.cvd_divergence.strategy import CvdDivergenceConfig
from strategies.cvd_divergence.strategy import CvdDivergenceSignalEngine
from strategies.cvd_divergence.strategy import CvdSample
from strategies.cvd_divergence.strategy import pine_volume_delta


class CvdDivergenceTests(unittest.TestCase):
    def test_volume_delta_matches_source_branch_calculation(self) -> None:
        delta = pine_volume_delta(
            previous_close=10.0,
            open_price=11.0,
            high=14.0,
            low=9.0,
            close=13.0,
            volume=100.0,
        )
        self.assertAlmostEqual(delta, 300.0 / 7.0)

    def test_regular_and_hidden_low_divergences_preserve_long_direction(self) -> None:
        engine = CvdDivergenceSignalEngine(7, 3, 5, 60)
        engine._bar_index = 10
        engine._previous_low_pivot = (4, CvdSample(cvd=10.0, low=100.0, high=110.0))
        self.assertTrue(engine._low_divergence(CvdSample(cvd=12.0, low=99.0, high=108.0)))
        engine._bar_index = 16
        self.assertTrue(engine._low_divergence(CvdSample(cvd=11.0, low=101.0, high=109.0)))

    def test_regular_and_hidden_high_divergences_preserve_short_direction(self) -> None:
        engine = CvdDivergenceSignalEngine(7, 3, 5, 60)
        engine._bar_index = 10
        engine._previous_high_pivot = (4, CvdSample(cvd=20.0, low=95.0, high=105.0))
        self.assertTrue(engine._high_divergence(CvdSample(cvd=18.0, low=96.0, high=106.0)))
        engine._bar_index = 16
        self.assertTrue(engine._high_divergence(CvdSample(cvd=19.0, low=97.0, high=104.0)))

    def test_shifted_barssince_range_matches_source_boundaries(self) -> None:
        engine = CvdDivergenceSignalEngine(7, 3, 5, 60)
        engine._bar_index = 10
        self.assertTrue(engine._in_range(4))
        self.assertFalse(engine._in_range(5))
        engine._bar_index = 65
        self.assertTrue(engine._in_range(4))
        engine._bar_index = 66
        self.assertFalse(engine._in_range(4))

    def test_invalid_lookback_range_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "range_min"):
            CvdDivergence(
                CvdDivergenceConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                    range_min=61,
                    range_max=60,
                ),
            )

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        """Discovery exports exactly one concrete config and one strategy."""

        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [CvdDivergenceConfig])
        self.assertEqual(strategies, [CvdDivergence])

    def test_default_config_and_marketplace_preserve_source_contract(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        strategy = default["strategy"]
        self.assertEqual(strategy["ma_length"], 20)
        self.assertEqual(strategy["pivot_right"], 3)
        self.assertEqual(strategy["pivot_left"], 7)
        self.assertEqual(strategy["range_max"], 60)
        self.assertEqual(strategy["range_min"], 5)
        self.assertEqual(strategy["stop_loss_pct"], 5.0)
        self.assertEqual(strategy["take_profit_pct"], 10.0)
        self.assertEqual(strategy["warmup_days"], 70)
        self.assertEqual(
            strategy["bar_type"],
            f"{strategy['instrument_id']}-1-DAY-LAST-EXTERNAL",
        )

    def test_python_sources_are_english_only(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        for path in package_dir.rglob("*.py"):
            source = path.read_text()
            self.assertFalse(any("\u4e00" <= char <= "\u9fff" for char in source), path)


if __name__ == "__main__":
    unittest.main()
