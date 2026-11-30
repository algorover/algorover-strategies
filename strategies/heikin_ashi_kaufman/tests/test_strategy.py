from __future__ import annotations

import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.heikin_ashi_kaufman import HeikinAshiKaufman
from strategies.heikin_ashi_kaufman import HeikinAshiKaufmanConfig
from strategies.heikin_ashi_kaufman.strategy import crossover_signal
from strategies.heikin_ashi_kaufman.strategy import ema_step
from strategies.heikin_ashi_kaufman.strategy import kaufman_step


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def make_config(**overrides) -> HeikinAshiKaufmanConfig:
    """Return a valid config with optional field replacements."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "hlc3_shift": 1,
        "slow_ema_period": 20,
        "kama_length": 5,
        "fast_end": 2.5,
        "slow_end": 20.0,
        "order_fraction": 1.0,
        "warmup_days": 25,
    }
    values.update(overrides)
    return HeikinAshiKaufmanConfig(**values)


class HeikinAshiKaufmanTests(unittest.TestCase):
    def test_default_config_constructs_strategy(self) -> None:
        strategy = HeikinAshiKaufman(make_config())
        self.assertEqual(strategy.config.hlc3_shift, 1)
        self.assertEqual(strategy.config.slow_ema_period, 20)
        self.assertEqual(strategy.config.kama_length, 5)
        self.assertEqual(float(strategy.config.fast_end), 2.5)
        self.assertEqual(float(strategy.config.slow_end), 20.0)

    def test_invalid_config_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            HeikinAshiKaufman(make_config(fast_end=20.0, slow_end=20.0))
        with self.assertRaises(ValueError):
            HeikinAshiKaufman(make_config(order_fraction=1.1))
        with self.assertRaises(ValueError):
            HeikinAshiKaufman(make_config(warmup_days=20))

    def test_kaufman_step_matches_source_equations(self) -> None:
        first = kaufman_step(
            price=100.0,
            previous_kama=0.0,
            prices=(100.0,),
            length=5,
            fast_end=2.5,
            slow_end=20.0,
        )
        self.assertAlmostEqual(first, 100.0 * (2.0 / 21.0) ** 2)

        prices = (100.0, 101.0, 102.0, 103.0, 104.0, 105.0)
        next_value = kaufman_step(
            price=105.0,
            previous_kama=first,
            prices=prices,
            length=5,
            fast_end=2.5,
            slow_end=20.0,
        )
        expected_smoothing = (2.0 / 3.5) ** 2
        self.assertAlmostEqual(next_value, first + expected_smoothing * (105.0 - first))

    def test_ema_step_uses_source_period(self) -> None:
        self.assertEqual(ema_step(10.0, None, 20), 10.0)
        self.assertAlmostEqual(ema_step(20.0, 10.0, 20), 10.0 + 20.0 / 21.0)

    def test_crossover_signal_preserves_direction(self) -> None:
        self.assertEqual(
            crossover_signal(previous_fast=9.0, previous_slow=10.0, fast=11.0, slow=10.0),
            "LONG",
        )
        self.assertEqual(
            crossover_signal(previous_fast=11.0, previous_slow=10.0, fast=9.0, slow=10.0),
            "SHORT",
        )
        self.assertIsNone(
            crossover_signal(previous_fast=11.0, previous_slow=10.0, fast=12.0, slow=10.0),
        )


if __name__ == "__main__":
    unittest.main()
