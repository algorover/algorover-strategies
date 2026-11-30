from __future__ import annotations

import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.keltner_channels_ema_atr import KeltnerChannelsEmaAtr
from strategies.keltner_channels_ema_atr import KeltnerChannelsEmaAtrConfig


class StrategyTests(unittest.TestCase):
    def make_strategy(self, **overrides) -> KeltnerChannelsEmaAtr:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return KeltnerChannelsEmaAtr(KeltnerChannelsEmaAtrConfig(**values))

    def test_fmz_defaults_construct(self):
        strategy = self.make_strategy()
        self.assertEqual(strategy.config.ema_length, 21)
        self.assertEqual(strategy.config.atr_length, 13)
        self.assertEqual(strategy.config.atr_multiplier, 2.0)
        self.assertEqual(strategy.config.order_fraction, 0.10)
        self.assertEqual(strategy.config.warmup_days, 1)

    def test_indicators_wait_for_their_sma_seeds(self):
        strategy = self.make_strategy(ema_length=3, atr_length=2)
        first = strategy._advance(10.0, 11.0, 9.0, 10.0)
        second = strategy._advance(10.0, 11.0, 9.0, 10.0)
        third = strategy._advance(10.0, 11.0, 9.0, 10.0)
        self.assertEqual(first, (False, False, None, None))
        self.assertEqual(second, (False, False, None, None))
        self.assertEqual(third, (False, False, 14.0, 6.0))

    def test_entry_uses_close_below_lower_band(self):
        strategy = self.make_strategy(ema_length=2, atr_length=2, atr_multiplier=0.1)
        strategy._advance(10.0, 10.5, 9.5, 10.0)
        entry, exit_, upper, lower = strategy._advance(8.5, 10.0, 8.0, 8.0)
        self.assertAlmostEqual(upper, 9.15)
        self.assertAlmostEqual(lower, 8.85)
        self.assertTrue(entry)
        self.assertFalse(exit_)

    def test_exit_uses_open_above_current_upper_band(self):
        strategy = self.make_strategy(ema_length=2, atr_length=2, atr_multiplier=1.0)
        strategy._advance(10.0, 10.5, 9.5, 10.0)
        strategy._advance(10.0, 10.5, 9.5, 10.0)
        entry, exit_, upper, _ = strategy._advance(13.0, 13.0, 9.0, 10.0)
        self.assertIsNotNone(upper)
        self.assertFalse(entry)
        self.assertTrue(exit_)

    def test_true_range_uses_previous_close(self):
        strategy = self.make_strategy()
        self.assertEqual(strategy._true_range(11.0, 9.0, 10.0), 2.0)
        strategy._previous_close = 7.0
        self.assertEqual(strategy._true_range(11.0, 9.0, 10.0), 4.0)

    def test_package_exports_exactly_one_strategy_pair(self):
        import strategies.keltner_channels_ema_atr as package

        config_types = [
            value
            for value in vars(package).values()
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategy_types = [
            value
            for value in vars(package).values()
            if isinstance(value, type) and issubclass(value, Strategy) and value is not Strategy
        ]
        self.assertEqual(config_types, [KeltnerChannelsEmaAtrConfig])
        self.assertEqual(strategy_types, [KeltnerChannelsEmaAtr])

    def test_local_discovery(self):
        resolved = resolve_strategy(
            "keltner_channels_ema_atr", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.strategy_cls, KeltnerChannelsEmaAtr)
        self.assertIs(resolved.config_cls, KeltnerChannelsEmaAtrConfig)


if __name__ == "__main__":
    unittest.main()
