import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dynamic_trendline_breakout_reversal import DynamicTrendlineBreakoutReversal
from strategies.dynamic_trendline_breakout_reversal import DynamicTrendlineBreakoutReversalConfig
from strategies.dynamic_trendline_breakout_reversal.strategy import _breakout_signals
from strategies.dynamic_trendline_breakout_reversal.strategy import _pine_linreg_endpoint
from strategies.dynamic_trendline_breakout_reversal.strategy import _risk_action


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    timestamp = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    timestamp += index * 86_400_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=Price.from_str(f"{close + 1.0:.2f}"),
        low=Price.from_str(f"{close - 1.0:.2f}"),
        close=price,
        volume=Quantity.from_str("1.000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class StrategyTests(unittest.TestCase):
    def test_explicit_fmz_defaults_construct(self):
        config = DynamicTrendlineBreakoutReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            stop_loss_pct=10.0,
            take_profit_pct=10.0,
            multiplier=2,
            length=20,
            breakout_threshold_pct=1.0,
            base_quantity=1.0,
            max_quantity=1_000_000_000_000.0,
            warmup_days=20,
        )
        strategy = DynamicTrendlineBreakoutReversal(config)
        self.assertEqual(strategy.config.length, 20)
        self.assertEqual(strategy.config.multiplier, 2)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = DynamicTrendlineBreakoutReversalConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.length)

    def test_linreg_endpoint_and_breakout_direction(self):
        self.assertEqual(_pine_linreg_endpoint([1.0, 2.0, 3.0, 4.0]), 4.0)
        self.assertEqual(_breakout_signals(102.0, 100.0, 1.0), (True, False))
        self.assertEqual(_breakout_signals(98.0, 100.0, 1.0), (False, True))
        self.assertEqual(_breakout_signals(100.5, 100.0, 1.0), (False, False))

    def test_stop_close_reverses_but_intrabar_stop_only_closes(self):
        common = {
            "side": OrderSide.BUY,
            "entry_price": 100.0,
            "high": 101.0,
            "stop_loss_pct": 10.0,
            "take_profit_pct": 10.0,
        }
        self.assertEqual(_risk_action(low=89.0, close=89.0, **common), "reverse")
        self.assertEqual(_risk_action(low=89.0, close=95.0, **common), "close")

    def test_warmup_suppresses_signals(self):
        config = DynamicTrendlineBreakoutReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            length=3,
        )
        strategy = DynamicTrendlineBreakoutReversal(config)
        self.assertEqual(strategy._advance(_bar(100.0, 0), trade=True), (False, False))
        self.assertEqual(strategy._advance(_bar(100.0, 1), trade=True), (False, False))
        signals = strategy._advance(_bar(110.0, 2), trade=True)
        self.assertEqual(signals, (True, False))


if __name__ == "__main__":
    unittest.main()
