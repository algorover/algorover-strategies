from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_momentum_strategy.strategy import DynamicMomentumStrategyConfig
from strategies.dynamic_momentum_strategy.strategy import SignalDirection
from strategies.dynamic_momentum_strategy.strategy import SmaCrossoverTracker
from strategies.dynamic_momentum_strategy.strategy import crossover_direction


class DynamicMomentumStrategyTest(unittest.TestCase):
    def test_source_defaults_construct_config(self) -> None:
        config = DynamicMomentumStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_period=14,
            slow_period=28,
            warmup_days=2,
            initial_capital=100000.0,
            order_fraction=0.0639246,
        )

        self.assertEqual(config.fast_period, 14)
        self.assertEqual(config.slow_period, 28)
        self.assertEqual(config.order_fraction, 0.0639246)

    def test_crossover_direction_matches_pine_semantics(self) -> None:
        self.assertIs(crossover_direction(10.0, 10.0, 11.0, 10.0), SignalDirection.LONG)
        self.assertIs(crossover_direction(10.0, 10.0, 9.0, 10.0), SignalDirection.SHORT)
        self.assertIsNone(crossover_direction(11.0, 10.0, 12.0, 10.0))
        self.assertIsNone(crossover_direction(9.0, 10.0, 8.0, 10.0))

    def test_tracker_emits_only_fresh_crosses(self) -> None:
        tracker = SmaCrossoverTracker(fast_period=2, slow_period=3)

        signals = [tracker.update(close) for close in (3.0, 2.0, 1.0, 4.0, 5.0, 1.0)]

        self.assertEqual(signals.count(SignalDirection.LONG), 1)
        self.assertEqual(signals.count(SignalDirection.SHORT), 1)
        self.assertIs(signals[3], SignalDirection.LONG)
        self.assertIs(signals[5], SignalDirection.SHORT)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        markets = payload["backtest"]["markets"]
        config = DynamicMomentumStrategyConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            }
        )

        self.assertEqual(len(markets), 1)
        self.assertEqual(markets[0]["instrument_id"], strategy["instrument_id"])
        self.assertEqual(markets[0]["bar_type"], strategy["bar_type"])
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_period)


if __name__ == "__main__":
    unittest.main()
