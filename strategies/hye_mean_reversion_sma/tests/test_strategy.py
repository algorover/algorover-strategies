import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.hye_mean_reversion_sma import HyeMeanReversionSma
from strategies.hye_mean_reversion_sma import HyeMeanReversionSmaConfig
from strategies.hye_mean_reversion_sma.strategy import _evaluate_signals


class HyeMeanReversionSmaTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = HyeMeanReversionSmaConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            trade_direction="Long Only",
            small_ma_period=2,
            big_ma_period=5,
            percent_below_to_buy=3.0,
            percent_above_to_sell=3.0,
            rsi_period=2,
            rsi_level_for_buy=30.0,
            rsi_level_for_sell=70.0,
        )
        strategy = HyeMeanReversionSma(config)
        self.assertEqual(strategy.config.trade_direction, "Long Only")
        self.assertEqual(strategy.config.small_ma_period, 2)
        self.assertEqual(strategy.config.big_ma_period, 5)
        self.assertEqual(strategy.config.rsi_period, 2)

    def test_long_entry_and_unfiltered_exit_follow_source_rules(self):
        entry = _evaluate_signals(
            previous_small=100.0,
            previous_big=100.0,
            current_small=94.0,
            current_big=98.0,
            rsi_ema=29.0,
            percent_below_to_buy=3.0,
            percent_above_to_sell=3.0,
            rsi_level_for_buy=30.0,
            rsi_level_for_sell=70.0,
            trade_direction="Long Only",
        )
        self.assertTrue(entry.enter_long)
        self.assertFalse(entry.enter_short)

        exit_signal = _evaluate_signals(
            previous_small=99.0,
            previous_big=100.0,
            current_small=101.0,
            current_big=100.0,
            rsi_ema=10.0,
            percent_below_to_buy=3.0,
            percent_above_to_sell=3.0,
            rsi_level_for_buy=30.0,
            rsi_level_for_sell=70.0,
            trade_direction="Long Only",
        )
        self.assertTrue(exit_signal.exit_long)

    def test_short_entry_requires_enabled_direction_and_high_rsi(self):
        common = dict(
            previous_small=100.0,
            previous_big=100.0,
            current_small=104.0,
            current_big=100.0,
            rsi_ema=71.0,
            percent_below_to_buy=3.0,
            percent_above_to_sell=3.0,
            rsi_level_for_buy=30.0,
            rsi_level_for_sell=70.0,
        )
        self.assertFalse(_evaluate_signals(**common, trade_direction="Long Only").enter_short)
        self.assertTrue(_evaluate_signals(**common, trade_direction="Both").enter_short)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = HyeMeanReversionSmaConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, max(config.big_ma_period, config.rsi_period + 5))


if __name__ == "__main__":
    unittest.main()
