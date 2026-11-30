import inspect
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

import strategies.bollinger_bands_ema_9 as package
from strategies.bollinger_bands_ema_9.strategy import BollingerBandsEma9, BollingerBandsEma9Config


class BollingerBandsEma9Test(unittest.TestCase):
    """Focused tests for exports and the migrated signal comparisons."""

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value is not StrategyConfig
            and issubclass(value, StrategyConfig)
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value is not Strategy
            and issubclass(value, Strategy)
        ]

        self.assertEqual(concrete_configs, [package.BollingerBandsEma9Config])
        self.assertEqual(concrete_strategies, [package.BollingerBandsEma9])

    def test_entry_uses_previous_close_and_current_lower_band(self) -> None:
        self.assertTrue(BollingerBandsEma9._entry_signal(99.0, 100.0))
        self.assertFalse(BollingerBandsEma9._entry_signal(100.0, 100.0))

    def test_exit_is_inclusive_at_ema(self) -> None:
        self.assertTrue(BollingerBandsEma9._exit_signal(100.0, 100.0))
        self.assertTrue(BollingerBandsEma9._exit_signal(101.0, 100.0))
        self.assertFalse(BollingerBandsEma9._exit_signal(99.0, 100.0))

    def test_managed_sizing_uses_explicit_exposure_inputs(self) -> None:
        strategy = BollingerBandsEma9(
            BollingerBandsEma9Config(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100.0, leverage=1.0, order_fraction=0.3,
                max_total_exposure_fraction=0.3, max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.bollinger_bands_ema_9.strategy.sizing_snapshot", return_value=(100.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 3.0)


if __name__ == "__main__":
    unittest.main()
