import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.advanced_15_minute_chart_trading_signal import Advanced15MinuteChartTradingSignalConfig
from strategies.advanced_15_minute_chart_trading_signal import Advanced15MinuteChartTradingSignalStrategy
from strategies.advanced_15_minute_chart_trading_signal.strategy import bracket_prices, signal_flags


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = Advanced15MinuteChartTradingSignalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            stop_loss_ratio=0.01,
            take_profit_ratio=0.02,
            bb_period=20,
            bb_multiplier=2.0,
            fast_ma_period=10,
            slow_ma_period=30,
            macd_fast_period=12,
            macd_slow_period=26,
            macd_signal_period=9,
            rsi_period=14,
            stochastic_k_period=14,
            stochastic_d_period=3,
            stochastic_smooth_k=3,
            vwap_period=20,
            warmup_days=1,
        )
        strategy = Advanced15MinuteChartTradingSignalStrategy(config)
        self.assertEqual(strategy.config.stochastic_smooth_k, 3)
        self.assertEqual(strategy.config.bb_multiplier, 2.0)

    def test_signal_direction_and_full_conjunction(self):
        long_signal, short_signal = signal_flags(
            previous_fast=99.0,
            previous_slow=100.0,
            fast=101.0,
            slow=100.0,
            macd=2.0,
            macd_signal=1.0,
            rsi=55.0,
            close=102.0,
            vwap=100.0,
            stochastic_k=70.0,
            stochastic_d=60.0,
        )
        self.assertTrue(long_signal)
        self.assertFalse(short_signal)

        long_signal, short_signal = signal_flags(
            previous_fast=101.0,
            previous_slow=100.0,
            fast=99.0,
            slow=100.0,
            macd=-2.0,
            macd_signal=-1.0,
            rsi=45.0,
            close=98.0,
            vwap=100.0,
            stochastic_k=30.0,
            stochastic_d=40.0,
        )
        self.assertFalse(long_signal)
        self.assertTrue(short_signal)

    def test_brackets_preserve_long_and_short_direction(self):
        self.assertEqual(bracket_prices(100.0, 0.01, 0.02, is_long=True), (99.0, 102.0))
        self.assertEqual(bracket_prices(100.0, 0.01, 0.02, is_long=False), (101.0, 98.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        config = Advanced15MinuteChartTradingSignalConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])


if __name__ == "__main__":
    unittest.main()
