import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_tracking_turtle_trading_strategy import (
    DualTrackingTurtleTradingStrategy,
    DualTrackingTurtleTradingStrategyConfig,
)
from strategies.dual_tracking_turtle_trading_strategy.strategy import (
    confirmed_high,
    confirmed_low,
)


def _bar(high: float, low: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    close = (high + low) / 2.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualTrackingTurtleTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            entry_1=55,
            profit_1=20,
            entry_2=20,
            profit_2=10,
            stop_1_pct=1.0,
            stop_2_pct=2.0,
        )
        strategy = DualTrackingTurtleTradingStrategy(config)
        self.assertEqual(strategy.config.entry_1, 55)
        self.assertEqual(strategy.config.profit_1, 20)
        self.assertEqual(strategy.config.entry_2, 20)
        self.assertEqual(strategy.config.profit_2, 10)
        self.assertEqual(strategy.config.stop_1_pct, 1.0)
        self.assertEqual(strategy.config.stop_2_pct, 2.0)

    def test_confirmed_levels_match_delayed_pine_extremes(self):
        self.assertEqual(confirmed_high([10.0, 9.0, 8.0, 7.0], 3, None), 10.0)
        self.assertEqual(confirmed_high([10.0, 11.0, 8.0, 7.0], 3, 5.0), 5.0)
        self.assertEqual(confirmed_low([1.0, 2.0, 3.0], 2, None), 1.0)
        self.assertEqual(confirmed_low([1.0, 0.5, 3.0], 2, 4.0), 4.0)

    def test_branch_entry_and_exit_state(self):
        config = DualTrackingTurtleTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            entry_1=3,
            profit_1=2,
            entry_2=2,
            profit_2=1,
        )
        strategy = DualTrackingTurtleTradingStrategy(config)
        for index, (high, low) in enumerate([(10, 5), (9, 6), (8, 7), (7, 6)]):
            strategy._advance(_bar(high, low, index + 1))
        strategy._arm_entry(_bar(9, 8, 10))
        self.assertEqual(strategy._pending_entry, (1, 10.0))

        strategy._entry_branch = 1
        strategy._entry_price = 100.0
        strategy._update_exit_order(_bar(11, 9, 11))
        self.assertEqual(strategy._stoploss_1, 99.0)
        self.assertEqual(strategy._active_exit_stop, 99.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DualTrackingTurtleTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, max(config.entry_1, config.entry_2))


if __name__ == "__main__":
    unittest.main()
