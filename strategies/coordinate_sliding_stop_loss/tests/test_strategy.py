import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.coordinate_sliding_stop_loss import (
    CoordinateSlidingStopLoss,
    CoordinateSlidingStopLossConfig,
)


class CoordinateSlidingStopLossTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = CoordinateSlidingStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            ),
            smooth_k=1,
            smooth_d=7,
            rsi_length=5,
            stoch_length=7,
            roc_length=14,
            percent_change=2.0,
            stop_loss_pct=2.0,
            take_profit_pct=9.0,
            order_fraction=1.0,
            warmup_days=3,
        )
        strategy = CoordinateSlidingStopLoss(config)
        self.assertEqual(strategy.config.smooth_k, 1)
        self.assertEqual(strategy.config.take_profit_pct, 9.0)

    def test_signal_preserves_direction_and_activity_threshold(self):
        signal = CoordinateSlidingStopLoss._signal_from_values
        self.assertEqual(signal(70.0, 60.0, 1.01, 2.0), (True, False))
        self.assertEqual(signal(30.0, 40.0, -1.01, 2.0), (False, True))
        self.assertEqual(signal(70.0, 60.0, 1.0, 2.0), (False, False))
        self.assertEqual(signal(40.0, 40.0, 5.0, 2.0), (False, False))

    def test_fixed_brackets_match_source_percentages(self):
        strategy = CoordinateSlidingStopLoss(
            CoordinateSlidingStopLossConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str(
                    "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
                ),
            ),
        )
        strategy._stop_price = 98.0
        strategy._take_profit_price = 109.0
        self.assertTrue(strategy._bracket_hit(105.0, 97.9, is_long=True))
        self.assertTrue(strategy._bracket_hit(109.1, 100.0, is_long=True))
        self.assertFalse(strategy._bracket_hit(108.9, 98.1, is_long=True))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = CoordinateSlidingStopLossConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy("coordinate_sliding_stop_loss", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()
