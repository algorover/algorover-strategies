import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_sma_tii_crossover import (
    EmaSmaTiiCrossover,
    EmaSmaTiiCrossoverConfig,
)


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides) -> EmaSmaTiiCrossover:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str(
                "BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL",
            ),
        }
        values.update(overrides)
        return EmaSmaTiiCrossover(EmaSmaTiiCrossoverConfig(**values))

    def test_fmz_defaults_construct_explicitly(self) -> None:
        strategy = self.make_strategy(
            ema_length=5,
            sma_length=20,
            tii_major_length=60,
            tii_minor_length=30,
            take_profit_pct=0.05,
            stop_loss_pct=0.05,
        )
        self.assertEqual(strategy.config.ema_length, 5)
        self.assertEqual(strategy.config.sma_length, 20)
        self.assertEqual(strategy.config.tii_major_length, 60)
        self.assertEqual(strategy.config.tii_minor_length, 30)

    def test_entry_requires_upward_cross_and_rising_positive_tii(self) -> None:
        strategy = self.make_strategy(
            ema_length=2,
            sma_length=3,
            tii_major_length=2,
            tii_minor_length=2,
        )
        signals = [strategy._advance_signal(value) for value in (10.0, 9.0, 8.0, 9.0, 12.0)]
        self.assertEqual(signals, [False, False, False, True, False])

    def test_tii_substitutes_zero_until_major_sma_is_ready(self) -> None:
        strategy = self.make_strategy(tii_major_length=60, tii_minor_length=30)
        strategy._advance_signal(100.0)
        self.assertEqual(strategy._previous_tii, 100.0)

    def test_fixed_gain_and_loss_close_from_signal_anchor(self) -> None:
        strategy = self.make_strategy(take_profit_pct=0.05, stop_loss_pct=0.05)
        strategy._entry_price = 100.0
        self.assertFalse(strategy._exit_due(104.99))
        self.assertTrue(strategy._exit_due(105.0))
        self.assertFalse(strategy._exit_due(95.01))
        self.assertTrue(strategy._exit_due(95.0))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = EmaSmaTiiCrossoverConfig(**strategy_values)
        self.assertEqual(str(config.instrument_id), strategy_values["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy_values["bar_type"])
        self.assertEqual(
            preset["backtest"]["markets"][0]["instrument_id"],
            strategy_values["instrument_id"],
        )
        self.assertEqual(
            preset["backtest"]["markets"][0]["bar_type"],
            strategy_values["bar_type"],
        )


if __name__ == "__main__":
    unittest.main()
