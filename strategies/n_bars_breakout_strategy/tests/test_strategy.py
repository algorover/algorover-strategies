from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.n_bars_breakout_strategy.strategy import NBarsBreakoutSignal
from strategies.n_bars_breakout_strategy.strategy import NBarsBreakoutStrategyConfig


class NBarsBreakoutSignalTest(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = NBarsBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            n_bars=5,
            source="Close",
            warmup_days=22,
        )

        self.assertEqual(config.n_bars, 5)
        self.assertEqual(config.source, "Close")
        # Legacy 25% allocation = leverage 10 x order_fraction 0.025.
        self.assertAlmostEqual(config.leverage * config.order_fraction, 0.25)

    def test_close_source_requires_a_true_crossover(self) -> None:
        signal = NBarsBreakoutSignal(3, "Close")
        for close in [10.0, 11.0, 12.0, 11.0]:
            self.assertIsNone(signal.update(close, close, close))

        decision = signal.update(13.0, 13.0, 13.0)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.action, "ENTER_LONG")
        self.assertEqual(decision.boundary, 12.0)
        self.assertIsNone(signal.update(14.0, 14.0, 14.0))

    def test_close_crossunder_exits_long_without_short_signal(self) -> None:
        signal = NBarsBreakoutSignal(3, "Close")
        for close in [10.0, 9.0, 8.0, 9.0]:
            self.assertIsNone(signal.update(close, close, close))

        decision = signal.update(7.0, 7.0, 7.0)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.action, "EXIT_LONG")
        self.assertEqual(decision.boundary, 8.0)

    def test_high_low_source_uses_wicks(self) -> None:
        signal = NBarsBreakoutSignal(2, "High/Low")
        for high, low, close in [(10.0, 6.0, 8.0), (11.0, 7.0, 8.0), (10.0, 7.0, 8.0)]:
            self.assertIsNone(signal.update(high, low, close))

        decision = signal.update(12.0, 7.0, 8.0)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.action, "ENTER_LONG")

    def test_invalid_source_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source must be"):
            NBarsBreakoutSignal(5, "Median")


class RecommendedPresetTest(unittest.TestCase):
    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        config = NBarsBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            n_bars=strategy["n_bars"],
            source=strategy["source"],
            warmup_days=strategy["warmup_days"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.n_bars + 1)
        self.assertAlmostEqual(config.leverage * config.order_fraction, 0.25)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)


if __name__ == "__main__":
    unittest.main()
