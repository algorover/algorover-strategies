import inspect
import json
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

import strategies.bollinger_band_breakout as package
from strategies.bollinger_band_breakout.strategy import BollingerBandBreakout
from strategies.bollinger_band_breakout.strategy import BollingerBandBreakoutConfig


class BollingerBandBreakoutTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_band_breakout")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_band_breakout")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [BollingerBandBreakoutConfig])
        self.assertEqual(concrete_strategies, [BollingerBandBreakout])
        self.assertEqual(
            package.__all__,
            ["BollingerBandBreakout", "BollingerBandBreakoutConfig"],
        )

    def test_crosses_above_requires_transition(self) -> None:
        self.assertTrue(BollingerBandBreakout._crosses_above(99.0, 100.0, 102.0, 101.0))
        self.assertTrue(BollingerBandBreakout._crosses_above(100.0, 100.0, 102.0, 101.0))
        self.assertFalse(BollingerBandBreakout._crosses_above(101.0, 100.0, 102.0, 101.0))
        self.assertFalse(BollingerBandBreakout._crosses_above(99.0, 100.0, 101.0, 101.0))

    def test_crosses_below_requires_transition(self) -> None:
        self.assertTrue(BollingerBandBreakout._crosses_below(101.0, 100.0, 98.0, 99.0))
        self.assertTrue(BollingerBandBreakout._crosses_below(100.0, 100.0, 98.0, 99.0))
        self.assertFalse(BollingerBandBreakout._crosses_below(99.0, 100.0, 98.0, 99.0))
        self.assertFalse(BollingerBandBreakout._crosses_below(101.0, 100.0, 99.0, 99.0))

    def test_managed_sizing_uses_current_equity_and_reserved_exposure(self) -> None:
        strategy = BollingerBandBreakout(
            BollingerBandBreakoutConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100.0, leverage=1.0, order_fraction=1.0,
                max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.bollinger_band_breakout.strategy.sizing_snapshot", return_value=(100.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 5.0)
        for snapshot in ((100.0, 101.0, 0.0), (100.0, 0.0, 101.0)):
            output = StringIO()
            with (
                patch("strategies.bollinger_band_breakout.strategy.sizing_snapshot", return_value=snapshot),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._position_quantity(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")


if __name__ == "__main__":
    unittest.main()
