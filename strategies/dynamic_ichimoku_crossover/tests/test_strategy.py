import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_ichimoku_crossover import (
    DynamicIchimokuCrossover,
    DynamicIchimokuCrossoverConfig,
)
from strategies.dynamic_ichimoku_crossover.strategy import (
    _HighestLowestSumSma,
    crossover_signals,
)


class DynamicIchimokuCrossoverTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicIchimokuCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            conversion_period=9,
            base_period=26,
        )
        strategy = DynamicIchimokuCrossover(config)

        self.assertEqual(strategy.config.conversion_period, 9)
        self.assertEqual(strategy.config.base_period, 26)

    def test_source_line_uses_two_sample_sma_of_highest_lowest_sum(self):
        line = _HighestLowestSumSma(2)

        line.update(10.0, 2.0)
        self.assertIsNone(line.value)
        line.update(12.0, 4.0)
        self.assertIsNone(line.value)
        line.update(9.0, 5.0)
        self.assertEqual(line.value, 15.0)

    def test_crossover_direction_matches_source(self):
        self.assertEqual(crossover_signals(10.0, 10.0, 11.0, 10.0), (True, False))
        self.assertEqual(crossover_signals(10.0, 10.0, 9.0, 10.0), (False, True))
        self.assertEqual(crossover_signals(11.0, 10.0, 12.0, 10.0), (False, False))

    def test_recommended_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_values["instrument_id"])
        bar_type = BarType.from_str(strategy_values["bar_type"])
        config = DynamicIchimokuCrossoverConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            conversion_period=strategy_values["conversion_period"],
            base_period=strategy_values["base_period"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            warmup_days=strategy_values["warmup_days"],
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            order_fraction=strategy_values["order_fraction"],
            max_equivalent_leverage=strategy_values["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
        )

        self.assertIsInstance(DynamicIchimokuCrossover(config), DynamicIchimokuCrossover)
        self.assertEqual(str(bar_type.instrument_id), str(instrument_id))
        self.assertLess(config.conversion_period, config.base_period)
        self.assertGreaterEqual(config.warmup_days * 6, config.base_period + 2)

    def test_local_discovery(self):
        resolved = resolve_strategy(
            "dynamic_ichimoku_crossover",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()
