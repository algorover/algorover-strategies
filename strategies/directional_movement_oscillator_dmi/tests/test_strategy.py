from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.directional_movement_oscillator_dmi import DirectionalMovementOscillatorDmi
from strategies.directional_movement_oscillator_dmi import DirectionalMovementOscillatorDmiConfig
from strategies.directional_movement_oscillator_dmi.strategy import DmiOscillatorSignalEngine
from strategies.directional_movement_oscillator_dmi.strategy import SimpleMovingAverage
from strategies.directional_movement_oscillator_dmi.strategy import WilderRma


class IndicatorTest(unittest.TestCase):
    def test_rma_uses_sma_seed_then_wilder_updates(self) -> None:
        rma = WilderRma(period=3)
        self.assertIsNone(rma.update(1.0))
        self.assertIsNone(rma.update(2.0))
        self.assertEqual(rma.update(3.0), 2.0)
        self.assertEqual(rma.update(5.0), 3.0)

    def test_signal_average_waits_for_full_window(self) -> None:
        average = SimpleMovingAverage(period=3)
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(6.0), 3.0)


class SignalEngineTest(unittest.TestCase):
    def test_nonzero_oscillator_emits_source_long_direction(self) -> None:
        engine = DmiOscillatorSignalEngine(di_length=10, smoothing_length=8)
        signal = None
        for index in range(17):
            signal = engine.update(101.0 + index, 99.0 + index, 100.0 + index)
        self.assertEqual(signal, "LONG")

    def test_zero_oscillator_with_nonzero_average_emits_short(self) -> None:
        engine = DmiOscillatorSignalEngine(di_length=1, smoothing_length=2)
        self.assertIsNone(engine.update(2.0, 0.0, 1.0))
        self.assertEqual(engine.update(3.0, 1.0, 2.0), "LONG")
        self.assertEqual(engine.update(3.0, 1.0, 2.0), "SHORT")

    def test_zero_oscillator_and_zero_average_emit_no_entry(self) -> None:
        engine = DmiOscillatorSignalEngine(di_length=1, smoothing_length=1)
        self.assertIsNone(engine.update(2.0, 0.0, 1.0))


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved(self) -> None:
        config = DirectionalMovementOscillatorDmiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.di_length, 10)
        self.assertEqual(config.smoothing_length, 8)
        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(config.warmup_days, 3)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source four-hour timeframe"):
            DirectionalMovementOscillatorDmi(
                DirectionalMovementOscillatorDmiConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.directional_movement_oscillator_dmi as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [DirectionalMovementOscillatorDmiConfig])
        self.assertEqual(strategies, [DirectionalMovementOscillatorDmi])


if __name__ == "__main__":
    unittest.main()
