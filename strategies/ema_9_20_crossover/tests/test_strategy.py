import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ema_9_20_crossover import Ema920Crossover
from strategies.ema_9_20_crossover import Ema920CrossoverConfig
from strategies.ema_9_20_crossover.strategy import advance_trailing_stop
from strategies.ema_9_20_crossover.strategy import crossed_above
from strategies.ema_9_20_crossover.strategy import ohlc4
from strategies.ema_9_20_crossover.strategy import source_action


class Ema920CrossoverTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = Ema920CrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            short_ema_period=9,
            long_ema_period=20,
            trail_points_ticks=15,
            trail_offset_ticks=10,
            order_quantity=2.0,
            warmup_days=30,
        )
        strategy = Ema920Crossover(config)
        self.assertEqual(strategy.config.short_ema_period, 9)
        self.assertEqual(strategy.config.long_ema_period, 20)
        self.assertEqual(strategy.config.trail_points_ticks, 15)
        self.assertEqual(strategy.config.trail_offset_ticks, 10)
        self.assertEqual(strategy.config.order_quantity, 2.0)

    def test_ohlc4_is_used_instead_of_close(self):
        self.assertEqual(ohlc4(8.0, 14.0, 6.0, 12.0), 10.0)

    def test_price_cross_preserves_the_source_duplicate_condition(self):
        self.assertTrue(crossed_above(9.0, 10.0, 11.0, 10.5))
        self.assertEqual(source_action(0, True), (-1, True))
        self.assertEqual(source_action(1, True), (-1, True))
        self.assertEqual(source_action(1, False), (1, False))
        self.assertEqual(source_action(-1, True), (-1, False))

    def test_trailing_stop_uses_activation_and_offset_distances(self):
        active, stop, exited = advance_trailing_stop(1, 114.0, 105.0, 115.0, 10.0, False, None)
        self.assertEqual((active, stop, exited), (False, None, False))
        active, stop, exited = advance_trailing_stop(1, 118.0, 109.0, 115.0, 10.0, active, stop)
        self.assertEqual((active, stop, exited), (True, 108.0, False))
        active, stop, exited = advance_trailing_stop(1, 120.0, 109.0, 115.0, 10.0, active, stop)
        self.assertEqual((active, stop, exited), (True, 110.0, True))
        active, stop, exited = advance_trailing_stop(-1, 91.0, 82.0, 85.0, 10.0, False, None)
        self.assertEqual((active, stop, exited), (True, 92.0, False))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        config = Ema920CrossoverConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            short_ema_period=values["short_ema_period"],
            long_ema_period=values["long_ema_period"],
            trail_points_ticks=values["trail_points_ticks"],
            trail_offset_ticks=values["trail_offset_ticks"],
            order_quantity=values["order_quantity"],
            warmup_days=values["warmup_days"],
        )
        self.assertLess(config.short_ema_period, config.long_ema_period)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy("ema_9_20_crossover", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()
