from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

import strategies.bollinger_band_rsi_dual_line_strategy as package
from strategies.bollinger_band_rsi_dual_line_strategy.strategy import BollingerBandRsiDualLineStrategy
from strategies.bollinger_band_rsi_dual_line_strategy.strategy import BollingerBandRsiDualLineStrategyConfig
from strategies.bollinger_band_rsi_dual_line_strategy.strategy import PineBollingerBands
from strategies.bollinger_band_rsi_dual_line_strategy.strategy import signal_direction


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BollingerBandRsiDualLineStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_concrete_pair(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_band_rsi_dual_line_strategy")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_band_rsi_dual_line_strategy")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(configs, [BollingerBandRsiDualLineStrategyConfig])
        self.assertEqual(strategies, [BollingerBandRsiDualLineStrategy])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("bollinger_band_rsi_dual_line_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, BollingerBandRsiDualLineStrategyConfig)
        self.assertIs(descriptor.strategy_cls, BollingerBandRsiDualLineStrategy)

    def test_default_config_is_a_valid_recommended_preset(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        instantiate_config_class(BollingerBandRsiDualLineStrategyConfig, payload["strategy"])
        self.assertEqual(
            payload["strategy"]["instrument_id"],
            payload["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            payload["strategy"]["bar_type"],
            payload["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(payload["backtest"]["days"], 90)

    def test_bollinger_uses_population_standard_deviation(self) -> None:
        bands = PineBollingerBands(3, 2.0)
        for value in (1.0, 2.0, 3.0):
            bands.update(value)
        deviation = (2.0 / 3.0) ** 0.5
        self.assertAlmostEqual(bands.lower or 0.0, 2.0 - 2.0 * deviation)
        self.assertAlmostEqual(bands.upper or 0.0, 2.0 + 2.0 * deviation)

    def test_long_requires_simultaneous_upward_crosses(self) -> None:
        values = {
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
        self.assertEqual(signal_direction(**values), 1)
        self.assertEqual(signal_direction(**(values | {"previous_rsi": 51.0})), 0)
        self.assertEqual(signal_direction(**(values | {"previous_close": 97.0})), 0)

    def test_short_requires_simultaneous_downward_crosses(self) -> None:
        values = {
            "previous_close": 105.0,
            "close": 103.0,
            "previous_lower": 96.0,
            "lower": 96.5,
            "previous_upper": 104.0,
            "upper": 104.5,
            "previous_rsi": 51.0,
            "rsi": 49.0,
            "rsi_threshold": 50.0,
        }
        self.assertEqual(signal_direction(**values), -1)
        self.assertEqual(signal_direction(**(values | {"previous_rsi": 49.0})), 0)
        self.assertEqual(signal_direction(**(values | {"previous_close": 103.0})), 0)

    def test_crosses_allow_equality_only_on_previous_bar(self) -> None:
        self.assertEqual(
            signal_direction(
                previous_close=96.0,
                close=97.0,
                previous_lower=96.0,
                lower=96.5,
                previous_upper=104.0,
                upper=104.5,
                previous_rsi=50.0,
                rsi=51.0,
                rsi_threshold=50.0,
            ),
            1,
        )

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)

    def test_shared_managed_sizing_rejects_existing_and_reserved_exposure(self) -> None:
        strategy = BollingerBandRsiDualLineStrategy(
            BollingerBandRsiDualLineStrategyConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100.0, leverage=1.0, order_fraction=0.3,
                max_total_exposure_fraction=0.3, max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.bollinger_band_rsi_dual_line_strategy.strategy.sizing_snapshot", return_value=(100.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        for snapshot in ((100.0, 100.0, 0.0), (100.0, 0.0, 100.0)):
            output = StringIO()
            with (
                patch("strategies.bollinger_band_rsi_dual_line_strategy.strategy.sizing_snapshot", return_value=snapshot),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._position_quantity(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")


if __name__ == "__main__":
    unittest.main()
