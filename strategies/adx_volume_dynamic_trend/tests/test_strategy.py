from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.adx_volume_dynamic_trend import AdxVolumeDynamicTrend
from strategies.adx_volume_dynamic_trend import AdxVolumeDynamicTrendConfig
from strategies.adx_volume_dynamic_trend.strategy import PineDmi
from strategies.adx_volume_dynamic_trend.strategy import SignalEngine


class PineDmiTest(unittest.TestCase):
    def test_adx_initializes_after_both_wilder_windows(self) -> None:
        dmi = PineDmi(di_period=21, adx_period=21)
        values = []
        for index in range(42):
            values.append(dmi.update(100.0 + index, 99.0 + index, 99.5 + index))
        self.assertIsNone(values[40])
        self.assertIsNotNone(values[41])
        plus_di, minus_di, adx = values[41]  # type: ignore[misc]
        self.assertGreater(plus_di, minus_di)
        self.assertAlmostEqual(adx, 100.0)


class SignalEngineTest(unittest.TestCase):
    def test_rising_trend_with_volume_spike_emits_long(self) -> None:
        engine = SignalEngine(21, 26.0, 20, 1.8)
        signal = None
        for index in range(42):
            volume = 1000.0 if index == 41 else 100.0
            signal = engine.update(101.0 + index, 99.0 + index, 100.0 + index, volume)
        self.assertEqual(signal, "LONG")

    def test_falling_trend_with_volume_spike_emits_short(self) -> None:
        engine = SignalEngine(21, 26.0, 20, 1.8)
        signal = None
        for index in range(42):
            volume = 1000.0 if index == 41 else 100.0
            signal = engine.update(201.0 - index, 199.0 - index, 200.0 - index, volume)
        self.assertEqual(signal, "SHORT")

    def test_trend_without_relative_volume_has_no_signal(self) -> None:
        engine = SignalEngine(21, 26.0, 20, 1.8)
        signal = None
        for index in range(42):
            signal = engine.update(101.0 + index, 99.0 + index, 100.0 + index, 100.0)
        self.assertIsNone(signal)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved(self) -> None:
        config = AdxVolumeDynamicTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.adx_length, 21)
        self.assertEqual(config.adx_threshold, 26.0)
        self.assertEqual(config.volume_length, 20)
        self.assertEqual(config.volume_multiplier, 1.8)
        self.assertEqual(config.order_fraction, 0.10)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-hour timeframe"):
            AdxVolumeDynamicTrend(
                AdxVolumeDynamicTrendConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
                )
            )


if __name__ == "__main__":
    unittest.main()
