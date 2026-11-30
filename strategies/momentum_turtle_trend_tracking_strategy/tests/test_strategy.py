import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.momentum_turtle_trend_tracking_strategy import (
    MomentumTurtleTrendTracking,
)
from strategies.momentum_turtle_trend_tracking_strategy import (
    MomentumTurtleTrendTrackingConfig,
)


class StrategyTests(unittest.TestCase):
    def make_strategy(
        self,
        roc_length: int = 2,
        percent_change: float = 2.0,
    ) -> MomentumTurtleTrendTracking:
        config = MomentumTurtleTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            roc_length=roc_length,
            percent_change=percent_change,
        )
        return MomentumTurtleTrendTracking(config)

    def test_source_defaults_construct_explicitly(self):
        config = MomentumTurtleTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            roc_length=30,
            percent_change=7.0,
            stop_loss_pct=2.0,
            take_profit_pct=5000.0,
            order_fraction=1.0,
        )
        self.assertEqual(config.roc_length, 30)
        self.assertEqual(config.percent_change, 7.0)
        self.assertEqual(config.stop_loss_pct, 2.0)
        self.assertEqual(config.take_profit_pct, 5000.0)

    def test_completed_bullish_daily_candle_enables_long_momentum(self):
        strategy = self.make_strategy()
        self.assertEqual(strategy._advance_values(1, 100, 130, 99, 105), (False, False))
        strategy._advance_values(1, 105, 130, 99, 110)
        long_active, short_active = strategy._advance_values(2, 110, 121, 109, 120)
        self.assertTrue(long_active)
        self.assertFalse(short_active)

    def test_completed_bearish_daily_candle_enables_short_momentum(self):
        strategy = self.make_strategy()
        strategy._advance_values(1, 110, 111, 80, 105)
        strategy._advance_values(1, 105, 111, 80, 100)
        long_active, short_active = strategy._advance_values(2, 100, 101, 89, 90)
        self.assertFalse(long_active)
        self.assertTrue(short_active)

    def test_momentum_threshold_is_strict(self):
        strategy = self.make_strategy(percent_change=30.0)
        strategy._advance_values(1, 100, 130, 99, 105)
        strategy._advance_values(1, 105, 130, 99, 110)
        self.assertEqual(strategy._advance_values(2, 110, 121, 109, 120), (False, False))

    def test_long_percentage_stop_and_target(self):
        strategy = self.make_strategy()
        self.assertTrue(strategy._risk_exit_values(101.0, 98.0, True, 100.0))
        self.assertTrue(strategy._risk_exit_values(5100.0, 100.0, True, 100.0))
        self.assertFalse(strategy._risk_exit_values(101.0, 99.0, True, 100.0))

    def test_short_percentage_stop_preserves_distant_source_target(self):
        strategy = self.make_strategy()
        self.assertTrue(strategy._risk_exit_values(102.0, 99.0, False, 100.0))
        self.assertFalse(strategy._risk_exit_values(101.0, 1.0, False, 100.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = MomentumTurtleTrendTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            roc_length=strategy_payload["roc_length"],
            percent_change=strategy_payload["percent_change"],
            stop_loss_pct=strategy_payload["stop_loss_pct"],
            take_profit_pct=strategy_payload["take_profit_pct"],
            order_fraction=strategy_payload["order_fraction"],
            initial_capital=strategy_payload["initial_capital"],
            warmup_days=strategy_payload["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertGreater(config.roc_length, 0)
        self.assertGreater(config.warmup_days * 24, config.roc_length)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
