from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.essma import Essma
from strategies.essma import EssmaConfig
from strategies.essma import __all__
from strategies.essma.strategy import EssmaSignal
from strategies.essma.strategy import _AverageTrueRange
from strategies.essma.strategy import _MovingAverages


class MovingAveragesTest(unittest.TestCase):
    def test_smma_uses_the_source_two_bar_recursion(self) -> None:
        averages = _MovingAverages(2)
        self.assertIsNone(averages.update(1.0))
        self.assertEqual(averages.update(2.0)[0], 1.5)  # type: ignore[index]
        self.assertEqual(averages.update(3.0)[0], 2.5)  # type: ignore[index]
        self.assertEqual(averages.update(4.0)[0], 2.75)  # type: ignore[index]
        self.assertEqual(averages.update(5.0)[0], 3.75)  # type: ignore[index]

    def test_returns_pine_compatible_seeded_averages(self) -> None:
        averages = _MovingAverages(3)
        self.assertIsNone(averages.update(1.0))
        self.assertIsNone(averages.update(2.0))
        smma, ema, sma, wma, rma = averages.update(3.0)  # type: ignore[misc]
        self.assertEqual((smma, ema, sma, rma), (2.0, 2.25, 2.0, 2.0))
        self.assertAlmostEqual(wma, 14.0 / 6.0)


class AverageTrueRangeTest(unittest.TestCase):
    def test_seeds_with_true_range_average(self) -> None:
        atr = _AverageTrueRange(2)
        self.assertIsNone(atr.update(11.0, 9.0, 10.0))
        self.assertEqual(atr.update(13.0, 10.0, 12.0), 2.5)
        self.assertEqual(atr.update(14.0, 11.0, 13.0), 2.75)


class EssmaSignalTest(unittest.TestCase):
    def _signal(self, length: int = 2, use_atr: bool = False) -> EssmaSignal:
        return EssmaSignal(
            length=length,
            sma_weight=2.0,
            ema_weight=2.0,
            wma_weight=2.0,
            smma_weight=2.0,
            rma_weight=2.0,
            use_atr=use_atr,
            atr_length=2,
        )

    def test_default_shape_needs_one_hundred_bars_for_first_signal(self) -> None:
        signal = self._signal(length=50)
        for index in range(99):
            self.assertIsNone(signal.update(float(index), 1.0, 2.0, 0.0, 1.0))
        signal.update(100.0, 1.0, 2.0, 0.0, 1.0)
        self.assertIsNotNone(signal.essma)
        self.assertIsNotNone(signal.smooth)

    def test_crossover_allows_equality_on_the_previous_bar(self) -> None:
        signal = self._signal()
        signal.essma = 1.0
        signal.smooth = 1.0
        signal._smma.update = lambda value: (6.0, 0.0, 0.0, 0.0, 0.0)  # type: ignore[method-assign]
        signal._ema.update = lambda value: (0.0, 6.0, 0.0, 0.0, 0.0)  # type: ignore[method-assign]
        signal._sma.update = lambda value: (0.0, 0.0, 6.0, 0.0, 0.0)  # type: ignore[method-assign]
        signal._wma.update = lambda value: (0.0, 0.0, 0.0, 2.0, 0.0)  # type: ignore[method-assign]
        signal._rma.update = lambda value: (0.0, 0.0, 0.0, 0.0, 2.0)  # type: ignore[method-assign]
        signal._smooth.update = lambda value: 1.0  # type: ignore[method-assign]
        self.assertEqual(signal.update(1.0, 2.0, 3.0, 1.0, 2.0), "LONG")

    def test_atr_source_waits_for_atr_warmup(self) -> None:
        signal = self._signal(length=1, use_atr=True)
        self.assertIsNone(signal.update(100.0, 10.0, 12.0, 9.0, 11.0))

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["Essma", "EssmaConfig"])
        self.assertTrue(issubclass(EssmaConfig, StrategyConfig))
        self.assertTrue(issubclass(Essma, Strategy))


if __name__ == "__main__":
    unittest.main()
