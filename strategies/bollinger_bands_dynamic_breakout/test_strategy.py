import inspect
import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

import strategies.bollinger_bands_dynamic_breakout as package
from strategies.bollinger_bands_dynamic_breakout.strategy import BollingerBandsDynamicBreakout
from strategies.bollinger_bands_dynamic_breakout.strategy import BollingerBandsDynamicBreakoutConfig


class BollingerBandsDynamicBreakoutTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_dynamic_breakout")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_dynamic_breakout")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [BollingerBandsDynamicBreakoutConfig])
        self.assertEqual(concrete_strategies, [BollingerBandsDynamicBreakout])
        self.assertEqual(
            package.__all__,
            ["BollingerBandsDynamicBreakout", "BollingerBandsDynamicBreakoutConfig"],
        )

    def test_crosses_above_requires_transition(self) -> None:
        self.assertTrue(BollingerBandsDynamicBreakout._crosses_above(99.0, 100.0, 102.0, 101.0))
        self.assertTrue(BollingerBandsDynamicBreakout._crosses_above(100.0, 100.0, 102.0, 101.0))
        self.assertFalse(BollingerBandsDynamicBreakout._crosses_above(101.0, 100.0, 102.0, 101.0))
        self.assertFalse(BollingerBandsDynamicBreakout._crosses_above(99.0, 100.0, 101.0, 101.0))

    def test_crosses_below_requires_transition(self) -> None:
        self.assertTrue(BollingerBandsDynamicBreakout._crosses_below(101.0, 100.0, 98.0, 99.0))
        self.assertTrue(BollingerBandsDynamicBreakout._crosses_below(100.0, 100.0, 98.0, 99.0))
        self.assertFalse(BollingerBandsDynamicBreakout._crosses_below(99.0, 100.0, 98.0, 99.0))
        self.assertFalse(BollingerBandsDynamicBreakout._crosses_below(101.0, 100.0, 99.0, 99.0))

    def test_default_config_is_a_consistent_recommended_preset(self) -> None:
        config_path = Path(__file__).with_name("configs") / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))

        self.assertEqual(
            payload["strategy"]["instrument_id"],
            payload["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            payload["strategy"]["bar_type"],
            payload["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(payload["backtest"]["days"], 90)

    def test_managed_reversal_sizing_counts_filled_and_reserved_exposure(self) -> None:
        strategy = BollingerBandsDynamicBreakout(
            BollingerBandsDynamicBreakoutConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100.0, leverage=1.0, order_fraction=0.3,
                max_total_exposure_fraction=0.6, max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.bollinger_bands_dynamic_breakout.strategy.sizing_snapshot", return_value=(100.0, 30.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 3.0)
        for snapshot in ((100.0, 0.0, 71.0), (100.0, 71.0, 0.0)):
            output = StringIO()
            with (
                patch("strategies.bollinger_bands_dynamic_breakout.strategy.sizing_snapshot", return_value=snapshot),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._position_quantity(10.0))


if __name__ == "__main__":
    unittest.main()
