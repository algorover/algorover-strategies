import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_price_zone_breakout import (
    DynamicPriceZoneBreakout,
    DynamicPriceZoneBreakoutConfig,
)
from strategies.dynamic_price_zone_breakout.strategy import PriceZoneState


class PriceZoneStateTests(unittest.TestCase):
    def test_first_close_anchors_source_default_ladder(self):
        state = PriceZoneState(step_size=1000.0)
        self.assertEqual(state.update(60000.0), 0)
        self.assertEqual(state.start_value, 60000.0)
        self.assertEqual(state.upper_level, 61000.0)
        self.assertEqual(state.lower_level, 59000.0)

    def test_strict_breaks_move_exactly_one_step(self):
        state = PriceZoneState(step_size=1000.0)
        state.update(60000.0)
        self.assertEqual(state.update(61000.0), 0)
        self.assertEqual(state.update(63500.0), 1)
        self.assertEqual(state.start_value, 61000.0)
        self.assertEqual(state.update(59500.0), -1)
        self.assertEqual(state.start_value, 60000.0)

    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicPriceZoneBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            step_size=1000.0,
            order_quantity=1.0,
            max_pyramiding_entries=200,
        )
        strategy = DynamicPriceZoneBreakout(config)
        self.assertEqual(strategy.config.step_size, 1000.0)
        self.assertEqual(strategy.config.order_quantity, 1.0)
        self.assertEqual(strategy.config.max_pyramiding_entries, 200)


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        config = DynamicPriceZoneBreakoutConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.step_size, 0.0)
        self.assertGreater(config.order_quantity, 0.0)
        self.assertGreater(config.max_pyramiding_entries, 0)
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy("dynamic_price_zone_breakout", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DynamicPriceZoneBreakout)
        self.assertIs(descriptor.config_cls, DynamicPriceZoneBreakoutConfig)


if __name__ == "__main__":
    unittest.main()
