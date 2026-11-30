import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.zigzag_pa_strategy_v41 import ZigzagPaStrategyV41
from strategies.zigzag_pa_strategy_v41 import ZigzagPaStrategyV41Config
from strategies.zigzag_pa_strategy_v41.strategy import fib_level, matches_pattern, pattern_ratios


PACKAGE_DIR = Path(__file__).resolve().parents[1]


def _price(value: float):
    return SimpleNamespace(as_double=lambda: value)


def _bar(open_: float, high: float, low: float, close: float):
    return SimpleNamespace(open=_price(open_), high=_price(high), low=_price(low), close=_price(close))


class ZigzagPaStrategyV41Tests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = ZigzagPaStrategyV41Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            target1_trade_size=10000.0,
            target1_entry_rate=0.236,
            target1_take_profit_rate=0.618,
            target1_stop_loss_rate=-0.236,
            target2_active=False,
            target2_trade_size=10000.0,
            target2_entry_rate=0.236,
            target2_take_profit_rate=1.618,
            target2_stop_loss_rate=-0.236,
        )
        strategy = ZigzagPaStrategyV41(config)
        self.assertEqual(strategy.config.target1_trade_size, 10000.0)
        self.assertFalse(strategy.config.target2_active)

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text(encoding="utf-8"))
        values = preset["strategy"]
        config = ZigzagPaStrategyV41Config(
            **values,
        )
        self.assertEqual(str(config.instrument_id), preset["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), preset["backtest"]["markets"][0]["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_pattern_ratios_and_bullish_abcd(self):
        pivots = (100.0, 90.0, 80.0, 85.0, 75.0)
        self.assertEqual(pattern_ratios(*pivots), (1.0, 1.5, 0.5, 2.0))
        self.assertTrue(matches_pattern(1, *pivots))
        self.assertFalse(matches_pattern(-1, *pivots))

    def test_fibonacci_direction_is_preserved(self):
        self.assertAlmostEqual(fib_level(110.0, 100.0, 0.236), 107.64)
        self.assertAlmostEqual(fib_level(90.0, 100.0, 0.236), 92.36)
        self.assertAlmostEqual(fib_level(110.0, 100.0, -0.236), 112.36)

    def test_zigzag_uses_current_and_previous_bar_extreme(self):
        config = ZigzagPaStrategyV41Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = ZigzagPaStrategyV41(config)
        strategy._update_pivots(_bar(10.0, 10.0, 9.0, 10.0))
        strategy._update_pivots(_bar(10.0, 12.0, 10.0, 11.0))
        added = strategy._update_pivots(_bar(11.0, 15.0, 10.0, 10.5))
        self.assertTrue(added)
        self.assertEqual(strategy._pivots[0], 15.0)


if __name__ == "__main__":
    unittest.main()
