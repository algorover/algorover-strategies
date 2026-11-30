import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from strategies.dynamic_average_cost_dca_compound import DynamicAverageCostDcaCompound
from strategies.dynamic_average_cost_dca_compound import DynamicAverageCostDcaCompoundConfig
from strategies.dynamic_average_cost_dca_compound.strategy import dca_price_level
from strategies.dynamic_average_cost_dca_compound.strategy import leg_take_profit_price
from strategies.dynamic_average_cost_dca_compound.strategy import simple_moving_average
from strategies.dynamic_average_cost_dca_compound.strategy import wilder_rsi


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DynamicAverageCostDcaCompoundConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            take_profit_pct=3.0,
            close_all_pct=6.0,
            max_entries=8,
            first_dca_drop_pct=2.0,
            dca_exponent_scale=1.4,
            ma_length=100,
            rsi_length=14,
            oversold=29.0,
        )
        self.assertIsInstance(DynamicAverageCostDcaCompound(config), DynamicAverageCostDcaCompound)

    def test_source_price_formulas(self):
        self.assertAlmostEqual(dca_price_level(100.0, 1, 2.0, 1.4), 97.2)
        self.assertAlmostEqual(dca_price_level(100.0, 2, 2.0, 1.4), 96.08)
        self.assertAlmostEqual(leg_take_profit_price(100.0, 102.0, 3.0), 103.06)

    def test_signal_helpers_cover_warmup_and_direction(self):
        self.assertIsNone(simple_moving_average([1.0, 2.0], 3))
        self.assertEqual(simple_moving_average([1.0, 2.0, 3.0], 3), 2.0)
        self.assertEqual(wilder_rsi([5.0, 4.0, 3.0, 2.0], 3), 0.0)
        self.assertEqual(wilder_rsi([1.0, 2.0, 3.0, 4.0], 3), 100.0)

    def test_default_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(preset_path.read_text(encoding="utf-8"))
        descriptor = resolve_strategy("dynamic_average_cost_dca_compound", strategies_root=Path(__file__).resolve().parents[2])
        config = instantiate_config_class(descriptor.config_cls, payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.ma_length)

    def test_discovery_exposes_exact_concrete_types(self):
        descriptor = resolve_strategy("dynamic_average_cost_dca_compound", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DynamicAverageCostDcaCompound)
        self.assertIs(descriptor.config_cls, DynamicAverageCostDcaCompoundConfig)


if __name__ == "__main__":
    unittest.main()
