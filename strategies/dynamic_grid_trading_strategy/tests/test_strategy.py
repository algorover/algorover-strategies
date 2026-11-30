import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_grid_trading_strategy import DynamicGridTradingStrategy
from strategies.dynamic_grid_trading_strategy import DynamicGridTradingStrategyConfig
from strategies.dynamic_grid_trading_strategy.strategy import evaluate_grid_actions


class DynamicGridTradingStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicGridTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            moving_average_length=300,
            grid_deviation=0.03,
            grid_count=15,
            initial_capital=10000.0,
            order_fraction=0.0061133,
            max_total_exposure_fraction=0.12,
        )
        strategy = DynamicGridTradingStrategy(config)
        self.assertEqual(strategy.config.moving_average_length, 300)
        self.assertEqual(strategy.config.grid_deviation, 0.03)
        self.assertEqual(strategy.config.grid_count, 15)

    def test_entry_and_close_follow_grid_index_order(self):
        active = [False, False, False]
        actions = evaluate_grid_actions(
            closes=(100.0,),
            active=active,
            moving_average_length=1,
            grid_deviation=0.10,
            grid_count=3,
        )
        self.assertEqual(actions.transitions, (("entry", 2),))
        self.assertEqual(active, [False, False, True])

        active = [True, False, False]
        actions = evaluate_grid_actions(
            closes=(100.0, 100.0, 112.0),
            active=active,
            moving_average_length=3,
            grid_deviation=0.10,
            grid_count=3,
        )
        self.assertEqual(actions.transitions, (("close", 0), ("entry", 2)))
        self.assertEqual(active, [False, False, True])

    def test_warmup_does_not_emit_actions(self):
        active = [False, False]
        actions = evaluate_grid_actions(
            closes=(100.0, 101.0),
            active=active,
            moving_average_length=3,
            grid_deviation=0.03,
            grid_count=2,
        )
        self.assertIsNone(actions)
        self.assertEqual(active, [False, False])

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DynamicGridTradingStrategyConfig(
            **{
                **strategy_values,
                "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
                "bar_type": BarType.from_str(strategy_values["bar_type"]),
            }
        )
        DynamicGridTradingStrategy(config)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, config.moving_average_length)
        self.assertGreaterEqual(config.grid_count, 2)


if __name__ == "__main__":
    unittest.main()
