from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.doji_stop_bracket_flip as package
from strategies.doji_stop_bracket_flip.strategy import Candle
from strategies.doji_stop_bracket_flip.strategy import DojiStopBracketFlip
from strategies.doji_stop_bracket_flip.strategy import DojiStopBracketFlipConfig
from strategies.doji_stop_bracket_flip.strategy import doji_entry_signal
from strategies.doji_stop_bracket_flip.strategy import fixed_exit_prices


class DojiStopBracketFlipTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self):
        config = DojiStopBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )

        self.assertTrue(config.use_stop_loss_take_profit)
        self.assertEqual(config.take_profit_ticks, 200)
        self.assertEqual(config.stop_loss_ticks, 200)
        self.assertEqual(config.doji_size, 0.05)

    def test_large_previous_candle_uses_current_doji_extremes(self):
        signal = doji_entry_signal(
            previous=Candle(open=90.0, high=110.0, low=80.0, close=109.0),
            current=Candle(open=100.0, high=101.0, low=99.0, close=100.05),
            doji_size=0.05,
        )

        self.assertIsNotNone(signal)
        self.assertEqual(signal.buy_stop, 101.0)
        self.assertEqual(signal.sell_stop, 99.0)

    def test_other_previous_candle_expands_stop_levels(self):
        signal = doji_entry_signal(
            previous=Candle(open=100.0, high=105.0, low=95.0, close=102.0),
            current=Candle(open=100.0, high=101.0, low=99.0, close=100.0),
            doji_size=0.05,
        )

        self.assertIsNotNone(signal)
        self.assertEqual(signal.buy_stop, 105.0)
        self.assertEqual(signal.sell_stop, 95.0)

    def test_non_doji_has_no_entry_pair(self):
        signal = doji_entry_signal(
            previous=None,
            current=Candle(open=100.0, high=102.0, low=98.0, close=101.0),
            doji_size=0.05,
        )

        self.assertIsNone(signal)

    def test_fixed_tick_exits_preserve_direction(self):
        self.assertEqual(
            fixed_exit_prices(
                entry_price=100.0,
                is_long=True,
                tick_size=0.1,
                take_profit_ticks=200,
                stop_loss_ticks=200,
            ),
            (120.0, 80.0),
        )
        self.assertEqual(
            fixed_exit_prices(
                entry_price=100.0,
                is_long=False,
                tick_size=0.1,
                take_profit_ticks=200,
                stop_loss_ticks=200,
            ),
            (80.0, 120.0),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = DojiStopBracketFlipConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            use_stop_loss_take_profit=strategy["use_stop_loss_take_profit"],
            take_profit_ticks=strategy["take_profit_ticks"],
            stop_loss_ticks=strategy["stop_loss_ticks"],
            doji_size=strategy["doji_size"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [DojiStopBracketFlipConfig])
        self.assertEqual(strategies, [DojiStopBracketFlip])


if __name__ == "__main__":
    unittest.main()
