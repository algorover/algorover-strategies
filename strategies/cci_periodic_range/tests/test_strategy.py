from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.cci_periodic_range as strategy_package
from strategies.cci_periodic_range.strategy import CciPeriodicRange
from strategies.cci_periodic_range.strategy import CciPeriodicRangeConfig
from strategies.cci_periodic_range.strategy import commodity_channel_index
from strategies.cci_periodic_range.strategy import crossing_action


class CciPeriodicRangeTests(unittest.TestCase):
    def test_cci_uses_mean_deviation_formula(self) -> None:
        self.assertAlmostEqual(commodity_channel_index((1.0, 2.0, 3.0)), 100.0)
        self.assertEqual(commodity_channel_index((2.0, 2.0, 2.0)), 0.0)

    def test_flat_position_enters_on_strict_threshold_crossings(self) -> None:
        self.assertEqual(crossing_action(0, 39.0, 41.0, 40.0), "enter_long")
        self.assertEqual(crossing_action(0, -39.0, -41.0, 40.0), "enter_short")
        self.assertIsNone(crossing_action(0, 40.0, 41.0, 40.0))
        self.assertIsNone(crossing_action(0, -40.0, -41.0, 40.0))

    def test_open_position_exits_without_reversal(self) -> None:
        self.assertEqual(crossing_action(1, 41.0, 39.0, 40.0), "exit_long")
        self.assertEqual(crossing_action(-1, -41.0, -39.0, 40.0), "exit_short")
        self.assertIsNone(crossing_action(1, -39.0, -41.0, 40.0))
        self.assertIsNone(crossing_action(-1, 39.0, 41.0, 40.0))

    def test_source_defaults_construct_explicit_config(self) -> None:
        config = CciPeriodicRangeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            diff=40,
            cci_length=100,
            average_length=10,
            order_quantity=1,
            warmup_days=5,
        )
        self.assertEqual(config.diff, 40)
        self.assertEqual(config.cci_length, 100)
        self.assertEqual(config.average_length, 10)

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [value for value in exported if issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if issubclass(value, Strategy)]
        self.assertEqual(configs, [CciPeriodicRangeConfig])
        self.assertEqual(strategies, [CciPeriodicRange])

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        default = json.loads((package_dir / "configs/default.json").read_text())
        values = default["strategy"]
        instrument_id = InstrumentId.from_str(values["instrument_id"])
        bar_type = BarType.from_str(values["bar_type"])
        config = CciPeriodicRangeConfig(
            **{
                **values,
                "instrument_id": instrument_id,
                "bar_type": bar_type,
            },
        )
        self.assertEqual(str(config.bar_type.instrument_id), str(config.instrument_id))
        self.assertGreaterEqual(config.warmup_days * 24, config.cci_length + config.average_length + 1)


if __name__ == "__main__":
    unittest.main()
