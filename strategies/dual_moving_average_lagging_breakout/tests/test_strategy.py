import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_moving_average_lagging_breakout import (
    DualMovingAverageLaggingBreakout,
    DualMovingAverageLaggingBreakoutConfig,
)
from strategies.dual_moving_average_lagging_breakout.strategy import (
    moving_average_breakout_signal,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, index: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=(index + 1) * 14_400_000_000_000,
        ts_init=(index + 1) * 14_400_000_000_000,
    )


class DualMovingAverageLaggingBreakoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")

    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DualMovingAverageLaggingBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fast_ma_period=14,
            slow_ma_period=50,
            atr_period=14,
            atr_multiplier=1.5,
            show_trades=True,
        )
        self.assertEqual(config.fast_ma_period, 14)
        self.assertEqual(config.slow_ma_period, 50)
        self.assertEqual(config.atr_period, 14)
        self.assertEqual(config.atr_multiplier, 1.5)
        self.assertTrue(config.show_trades)

    def test_signal_helper_preserves_breakout_direction(self) -> None:
        self.assertEqual(moving_average_breakout_signal(99.0, 100.0, 101.0, 100.0, 95.0), 1)
        self.assertEqual(moving_average_breakout_signal(101.0, 100.0, 99.0, 100.0, 105.0), -1)
        self.assertEqual(moving_average_breakout_signal(99.0, 100.0, 101.0, 100.0, 105.0), 0)

    def test_protection_uses_source_bar_formulas(self) -> None:
        config = DualMovingAverageLaggingBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fast_ma_period=2,
            slow_ma_period=3,
            atr_period=2,
            atr_multiplier=1.5,
        )
        strategy = DualMovingAverageLaggingBreakout(config)
        bar = _bar(self.bar_type, high=102.0, low=98.0, close=100.0, index=0)
        strategy._set_long_protection(bar, atr=2.0)
        self.assertEqual(strategy._long_stop, 95.0)
        self.assertEqual(strategy._long_target, 110.0)
        strategy._set_short_protection(bar, atr=2.0)
        self.assertEqual(strategy._short_stop, 105.0)
        self.assertEqual(strategy._short_target, 90.0)

    def test_stored_protection_applies_to_the_following_bar(self) -> None:
        config = DualMovingAverageLaggingBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fast_ma_period=2,
            slow_ma_period=3,
            atr_period=2,
        )
        strategy = DualMovingAverageLaggingBreakout(config)
        strategy._long_stop = 95.0
        strategy._long_target = 110.0
        self.assertTrue(strategy._long_exit_hit(_bar(self.bar_type, 101.0, 94.0, 100.0, 0)))
        self.assertTrue(strategy._long_exit_hit(_bar(self.bar_type, 111.0, 99.0, 100.0, 1)))
        self.assertFalse(strategy._long_exit_hit(_bar(self.bar_type, 109.0, 96.0, 100.0, 2)))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = DualMovingAverageLaggingBreakoutConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertEqual(config.bar_type.instrument_id, instrument_id)
        self.assertGreater(config.warmup_days, 0)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(instrument_id))
        self.assertEqual(market["bar_type"], str(bar_type))


if __name__ == "__main__":
    unittest.main()
