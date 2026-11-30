from __future__ import annotations

import json
from contextlib import redirect_stdout
from io import StringIO
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from strategies.bollinger_rsi_double_strategy_v11 import __all__
from strategies.bollinger_rsi_double_strategy_v11.strategy import BollingerRsiDoubleStrategyV11Config
from strategies.bollinger_rsi_double_strategy_v11.strategy import BollingerRsiDoubleStrategyV11Strategy
from strategies.bollinger_rsi_double_strategy_v11.strategy import SourceBollingerBands
from strategies.bollinger_rsi_double_strategy_v11.strategy import entry_direction


class SourceIndicatorTest(unittest.TestCase):
    def test_bollinger_uses_population_deviation(self) -> None:
        indicator = SourceBollingerBands(length=3, standard_deviations=2.0)
        for value in (1.0, 2.0, 3.0):
            indicator.update(value)
        deviation = (2.0 / 3.0) ** 0.5
        self.assertAlmostEqual(indicator.lower or 0.0, 2.0 - 2.0 * deviation)
        self.assertAlmostEqual(indicator.upper or 0.0, 2.0 + 2.0 * deviation)


class SourceSignalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.values = {
            "previous_close": 95.0,
            "close": 97.0,
            "previous_lower": 96.0,
            "lower": 96.5,
            "previous_upper": 104.0,
            "upper": 104.5,
            "previous_rsi": 49.0,
            "rsi": 51.0,
            "rsi_threshold": 50.0,
        }

    def test_long_requires_simultaneous_upward_crosses(self) -> None:
        self.assertEqual(entry_direction(**self.values), 1)
        self.assertEqual(entry_direction(**(self.values | {"previous_rsi": 51.0})), 0)
        self.assertEqual(entry_direction(**(self.values | {"previous_close": 97.0})), 0)

    def test_short_requires_simultaneous_downward_crosses(self) -> None:
        values = self.values | {
            "previous_close": 105.0,
            "close": 103.0,
            "previous_rsi": 51.0,
            "rsi": 49.0,
        }
        self.assertEqual(entry_direction(**values), -1)
        self.assertEqual(entry_direction(**(values | {"previous_rsi": 49.0})), 0)
        self.assertEqual(entry_direction(**(values | {"previous_close": 103.0})), 0)

    def test_crosses_preserve_pine_equality_boundary(self) -> None:
        values = self.values | {"previous_close": 96.0, "previous_lower": 96.0, "previous_rsi": 50.0}
        self.assertEqual(entry_direction(**values), 1)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_concrete_pair(self) -> None:
        self.assertEqual(
            __all__,
            ["BollingerRsiDoubleStrategyV11Config", "BollingerRsiDoubleStrategyV11Strategy"],
        )
        self.assertTrue(issubclass(BollingerRsiDoubleStrategyV11Config, StrategyConfig))
        self.assertTrue(issubclass(BollingerRsiDoubleStrategyV11Strategy, Strategy))

    def test_config_preserves_source_numeric_defaults(self) -> None:
        config = BollingerRsiDoubleStrategyV11Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.003,
        )
        self.assertEqual(config.rsi_length, 6)
        self.assertEqual(config.bb_length, 200)
        self.assertEqual(config.standard_deviations, 2.0)
        self.assertEqual(config.rsi_threshold, 50.0)

class ManagedSizingTest(unittest.TestCase):
    def setUp(self) -> None:
        config = BollingerRsiDoubleStrategyV11Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=10.0,
            order_fraction=0.003,
            max_total_exposure_fraction=0.006,
            max_equivalent_leverage=10.0,
        )
        self.strategy = BollingerRsiDoubleStrategyV11Strategy(config)
        self.strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )

    def test_opening_sizing_uses_current_equity_and_emits_structured_approval(self) -> None:
        output = StringIO()
        with (
            patch(
                "strategies.bollinger_rsi_double_strategy_v11.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = self.strategy._qty(10.0)
        self.assertAlmostEqual(quantity.as_double(), 0.15)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["target_notional"], 3.0)

    def test_position_or_reserved_order_counts_against_reversal_cap(self) -> None:
        for snapshot in ((100.0, 1000.0, 0.0), (100.0, 0.0, 1000.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bollinger_rsi_double_strategy_v11.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(self.strategy._qty(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["schema"], "algorover.runtime-event/v1")
            self.assertEqual(event["event"], "order_sizing.rejected")
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(event["error"]["effect"], "known_no_effect")
            self.assertFalse(event["error"]["retry_safe"])
            self.assertEqual(event["error"]["recovery"], "correct_input")

    def test_reversal_submitted_quantity_includes_actual_close_quantity(self) -> None:
        with (
            patch(
                "strategies.bollinger_rsi_double_strategy_v11.strategy.sizing_snapshot",
                return_value=(100.0, 3.0, 0.0),
            ),
            redirect_stdout(StringIO()),
        ):
            quantity = self.strategy._qty(10.0, close_quantity=1.0)
        self.assertAlmostEqual(quantity.as_double(), 1.15)

    def test_loss_stop_is_based_on_actual_average_entry_price(self) -> None:
        with (
            patch.object(self.strategy, "_average_entry_price", return_value=100.0),
            patch.object(self.strategy, "close_all_positions"),
        ):
            self.strategy._current_side = lambda: 1
            self.assertTrue(self.strategy._real_loss_exit(91.0))
            self.assertFalse(self.strategy._real_loss_exit(93.0))


if __name__ == "__main__":
    unittest.main()
