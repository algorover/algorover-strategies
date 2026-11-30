import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ema_volume_trend_confirmation import (
    DualEmaVolumeTrendConfirmation,
)
from strategies.dual_ema_volume_trend_confirmation import (
    DualEmaVolumeTrendConfirmationConfig,
)
from strategies.dual_ema_volume_trend_confirmation.strategy import _signal_flags


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualEmaVolumeTrendConfirmationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_length=21,
            slow_ema_length=50,
            volume_ma_length=20,
            warmup_days=60,
        )
        strategy = DualEmaVolumeTrendConfirmation(config)
        self.assertEqual(strategy.config.fast_ema_length, 21)
        self.assertEqual(strategy.config.slow_ema_length, 50)
        self.assertEqual(strategy.config.volume_ma_length, 20)

    def test_bullish_crossover_requires_above_average_volume(self):
        confirmed = _signal_flags(
            previous_spread=-1.0,
            current_spread=1.0,
            volume=120.0,
            volume_average=100.0,
            close=105.0,
            fast_ema=103.0,
            slow_ema=102.0,
        )
        unconfirmed = _signal_flags(
            previous_spread=-1.0,
            current_spread=1.0,
            volume=100.0,
            volume_average=100.0,
            close=105.0,
            fast_ema=103.0,
            slow_ema=102.0,
        )
        self.assertTrue(confirmed[0])
        self.assertFalse(confirmed[1])
        self.assertFalse(unconfirmed[0])

    def test_bearish_crossover_requires_below_average_volume(self):
        confirmed = _signal_flags(
            previous_spread=1.0,
            current_spread=-1.0,
            volume=80.0,
            volume_average=100.0,
            close=95.0,
            fast_ema=97.0,
            slow_ema=98.0,
        )
        self.assertFalse(confirmed[0])
        self.assertTrue(confirmed[1])

    def test_exit_flags_match_either_ema_rule(self):
        flags = _signal_flags(
            previous_spread=1.0,
            current_spread=1.0,
            volume=100.0,
            volume_average=100.0,
            close=99.0,
            fast_ema=101.0,
            slow_ema=98.0,
        )
        self.assertTrue(flags[2])
        self.assertTrue(flags[3])

    def test_fast_length_must_be_less_than_slow_length(self):
        config = DualEmaVolumeTrendConfirmationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_ema_length=50,
            slow_ema_length=50,
        )
        with self.assertRaisesRegex(ValueError, "fast_ema_length"):
            DualEmaVolumeTrendConfirmation(config)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualEmaVolumeTrendConfirmationConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            fast_ema_length=strategy_data["fast_ema_length"],
            slow_ema_length=strategy_data["slow_ema_length"],
            volume_ma_length=strategy_data["volume_ma_length"],
            warmup_days=strategy_data["warmup_days"],
            **{key: strategy_data[key] for key in (
                "stop_loss_pct", "initial_capital", "leverage", "order_fraction",
                "max_equivalent_leverage", "max_total_exposure_fraction",
            )},
        )
        DualEmaVolumeTrendConfirmation(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
