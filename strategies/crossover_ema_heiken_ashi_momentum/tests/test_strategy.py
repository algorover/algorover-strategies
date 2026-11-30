import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.crossover_ema_heiken_ashi_momentum import (
    CrossoverEmaHeikenAshiMomentum,
)
from strategies.crossover_ema_heiken_ashi_momentum import (
    CrossoverEmaHeikenAshiMomentumConfig,
)


class StrategyTests(unittest.TestCase):
    def make_strategy(
        self,
        fast_ema_length: int = 2,
        slow_ema_length: int = 3,
    ) -> CrossoverEmaHeikenAshiMomentum:
        config = CrossoverEmaHeikenAshiMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            fast_ema_length=fast_ema_length,
            slow_ema_length=slow_ema_length,
        )
        return CrossoverEmaHeikenAshiMomentum(config)

    def test_source_defaults_construct_explicitly(self):
        strategy = self.make_strategy(fast_ema_length=10, slow_ema_length=30)
        self.assertEqual(strategy.config.fast_ema_length, 10)
        self.assertEqual(strategy.config.slow_ema_length, 30)

    def test_long_signal_requires_uptrend_and_no_lower_wick(self):
        strategy = self.make_strategy()
        strategy._advance_values(10.0, 11.0, 9.0, 10.0)
        strategy._advance_values(10.0, 12.0, 10.0, 11.0)
        long_entry, long_exit, short_entry, _ = strategy._advance_values(
            11.0,
            14.0,
            10.375,
            13.0,
        )
        self.assertTrue(long_entry)
        self.assertFalse(long_exit)
        self.assertFalse(short_entry)

    def test_long_exit_is_opposing_heiken_ashi_wick(self):
        strategy = self.make_strategy()
        strategy._advance_values(10.0, 11.0, 9.0, 10.0)
        _, long_exit, _, _ = strategy._advance_values(10.0, 11.0, 8.0, 10.0)
        self.assertTrue(long_exit)

    def test_short_signal_requires_downtrend_and_no_upper_wick(self):
        strategy = self.make_strategy()
        strategy._advance_values(12.0, 13.0, 11.0, 12.0)
        strategy._advance_values(12.0, 12.0, 10.0, 11.0)
        _, _, short_entry, short_exit = strategy._advance_values(
            11.0,
            11.625,
            8.0,
            9.0,
        )
        self.assertTrue(short_entry)
        self.assertFalse(short_exit)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = CrossoverEmaHeikenAshiMomentumConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            fast_ema_length=strategy_payload["fast_ema_length"],
            slow_ema_length=strategy_payload["slow_ema_length"],
            order_fraction=strategy_payload["order_fraction"],
            warmup_days=strategy_payload["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertLess(config.fast_ema_length, config.slow_ema_length)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])


if __name__ == "__main__":
    unittest.main()
