from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.jurik_ema_crossover_volume_trend import JurikEmaCrossoverVolumeTrendStrategy
from strategies.jurik_ema_crossover_volume_trend import JurikEmaCrossoverVolumeTrendStrategyConfig
from strategies.jurik_ema_crossover_volume_trend.strategy import JurikEmaSignalCalculator


class JurikEmaSignalCalculatorTest(unittest.TestCase):
    def test_uses_the_source_finite_alpha_weights(self) -> None:
        calculator = JurikEmaSignalCalculator(3, 10, 0.0)

        self.assertIsNone(calculator.update(1.0, 1.0))
        self.assertIsNone(calculator.update(2.0, 1.0))
        value = calculator.update(3.0, 1.0)

        self.assertIsNotNone(value)
        assert value is not None
        self.assertAlmostEqual(value.jurik, 17.0 / 7.0)

    def test_requires_strict_volume_and_simultaneous_crosses(self) -> None:
        calculator = JurikEmaSignalCalculator(2, 3, 100.0)

        calculator.update(10.0, 200.0)
        neutral = calculator.update(10.0, 100.0)
        long_signal = calculator.update(14.0, 101.0)
        short_signal = calculator.update(6.0, 101.0)

        self.assertIsNotNone(neutral)
        self.assertFalse(neutral.enter_long)  # type: ignore[union-attr]
        self.assertTrue(long_signal.enter_long)  # type: ignore[union-attr]
        self.assertFalse(long_signal.enter_short)  # type: ignore[union-attr]
        self.assertTrue(short_signal.enter_short)  # type: ignore[union-attr]
        self.assertFalse(short_signal.enter_long)  # type: ignore[union-attr]

    def test_reset_requires_a_new_full_window(self) -> None:
        calculator = JurikEmaSignalCalculator(2, 3, 0.0)
        calculator.update(1.0, 1.0)
        calculator.update(2.0, 1.0)

        calculator.reset()

        self.assertIsNone(calculator.update(3.0, 1.0))


class PackageContractTest(unittest.TestCase):
    def test_exports_one_concrete_config_and_strategy(self) -> None:
        self.assertTrue(issubclass(JurikEmaCrossoverVolumeTrendStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(JurikEmaCrossoverVolumeTrendStrategy, Strategy))

    def test_keeps_assigned_marketplace_slug(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        marketplace = json.loads((package_root / "marketplace.json").read_text())

        self.assertEqual(marketplace["slug"], "jurik-ema-crossover-volume-trend")


if __name__ == "__main__":
    unittest.main()
