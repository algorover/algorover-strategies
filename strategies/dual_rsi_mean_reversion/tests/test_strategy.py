import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_rsi_mean_reversion import (
    DualRsiMeanReversionConfig,
    DualRsiMeanReversionStrategy,
)
from strategies.dual_rsi_mean_reversion.strategy import _entry_signals, _rsi_from_averages


PACKAGE_DIR = Path(__file__).resolve().parents[1]
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualRsiMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            enable_long=True,
            enable_short=True,
            capital_percent=100.0,
            rsi_period=14,
            rsi_limit=30.0,
            rsi_signal_bars=3,
            use_open_color_filter=True,
            open_color_bars=2,
            from_year=2018,
            from_month=1,
            from_day=1,
            to_year=2100,
            to_month=12,
            to_day=31,
            max_entries_per_side=100,
        )
        strategy = DualRsiMeanReversionStrategy(config)
        self.assertEqual(strategy.config.rsi_period, 14)
        self.assertEqual(strategy.config.rsi_limit, 30.0)
        self.assertEqual(strategy.config.max_entries_per_side, 100)

    def test_wilder_rsi_zero_denominator_matches_pine(self):
        self.assertEqual(_rsi_from_averages(1.0, 0.0), 100.0)
        self.assertEqual(_rsi_from_averages(0.0, 1.0), 0.0)
        self.assertEqual(_rsi_from_averages(0.0, 0.0), 100.0)

    def test_signal_direction_and_recent_rsi_window(self):
        long_signal = _entry_signals(
            (1, 0, 0),
            (0, 0, 0),
            (1, 1),
            rsi_signal_bars=3,
            open_color_bars=2,
            use_open_color_filter=True,
            enable_long=True,
            enable_short=True,
        )
        short_signal = _entry_signals(
            (0, 0, 0),
            (0, 1, 0),
            (-1, -1),
            rsi_signal_bars=3,
            open_color_bars=2,
            use_open_color_filter=True,
            enable_long=True,
            enable_short=True,
        )
        self.assertEqual(long_signal, (OrderSide.BUY,))
        self.assertEqual(short_signal, (OrderSide.SELL,))

    def test_color_filter_can_be_disabled_without_changing_direction(self):
        signals = _entry_signals(
            (1, 0, 0),
            (0, 1, 0),
            (),
            rsi_signal_bars=3,
            open_color_bars=2,
            use_open_color_filter=False,
            enable_long=True,
            enable_short=True,
        )
        self.assertEqual(signals, (OrderSide.BUY, OrderSide.SELL))

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_payload = dict(payload["strategy"])
        config = DualRsiMeanReversionConfig(
            instrument_id=InstrumentId.from_str(strategy_payload.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_payload.pop("bar_type")),
            **strategy_payload,
        )
        market = payload["backtest"]["markets"][0]
        self.assertGreater(config.warmup_days, 0)
        self.assertLess(config.rsi_limit, 100.0 - config.rsi_limit)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])


if __name__ == "__main__":
    unittest.main()
