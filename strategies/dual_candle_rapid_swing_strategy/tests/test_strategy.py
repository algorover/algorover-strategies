from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.dual_candle_rapid_swing_strategy import DualCandleRapidSwing
from strategies.dual_candle_rapid_swing_strategy import DualCandleRapidSwingConfig
from strategies.dual_candle_rapid_swing_strategy.strategy import DualCandleSignalEngine
from strategies.dual_candle_rapid_swing_strategy.strategy import NegativeVolumeOscillator


class NegativeVolumeOscillatorTest(unittest.TestCase):
    def test_nvi_changes_only_when_volume_falls(self) -> None:
        oscillator = NegativeVolumeOscillator(ema_period=3, range_period=4)
        self.assertIsNone(oscillator.update(close=100.0, volume=100.0))
        self.assertIsNone(oscillator.update(close=110.0, volume=110.0))
        self.assertAlmostEqual(oscillator.nvi, 0.0)
        value = oscillator.update(close=121.0, volume=90.0)
        self.assertIsNotNone(value)
        self.assertAlmostEqual(oscillator.nvi, 0.1)
        self.assertGreater(value, 0.0)  # type: ignore[operator]


class DualCandleSignalEngineTest(unittest.TestCase):
    def test_long_entry_closes_after_two_following_bars(self) -> None:
        engine = DualCandleSignalEngine(ema_period=15, range_period=90, holding_bars=2)
        self.assertIsNone(engine.update_from_oscillator(-1.0).entry)
        entry = engine.update_from_oscillator(1.0)
        self.assertEqual(entry.entry, "LONG")
        self.assertFalse(entry.close_long)
        self.assertFalse(engine.update_from_oscillator(1.5).close_long)
        self.assertTrue(engine.update_from_oscillator(1.25).close_long)

    def test_short_entry_closes_after_two_following_bars(self) -> None:
        engine = DualCandleSignalEngine(ema_period=15, range_period=90, holding_bars=2)
        engine.update_from_oscillator(1.0)
        entry = engine.update_from_oscillator(-1.0)
        self.assertEqual(entry.entry, "SHORT")
        self.assertFalse(engine.update_from_oscillator(-1.5).close_short)
        self.assertTrue(engine.update_from_oscillator(-1.25).close_short)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_and_concrete_exports_are_preserved(self) -> None:
        config = DualCandleRapidSwingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ema_period, 15)
        self.assertEqual(config.range_period, 90)
        self.assertEqual(config.holding_bars, 2)
        self.assertEqual(config.order_fraction, 1.0)
        self.assertEqual(config.warmup_days, 90)
        self.assertTrue(issubclass(DualCandleRapidSwingConfig, StrategyConfig))
        self.assertTrue(issubclass(DualCandleRapidSwing, Strategy))

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-day timeframe"):
            DualCandleRapidSwing(
                DualCandleRapidSwingConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_order_fraction_above_envelope_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds exposure envelope"):
            DualCandleRapidSwing(
                DualCandleRapidSwingConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                    order_fraction=1.5,
                )
            )


if __name__ == "__main__":
    unittest.main()
