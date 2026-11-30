from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.model.objects import Quantity

import strategies.bollinger_band_breakout_long as package
from strategies.bollinger_band_breakout_long.strategy import BollingerBandBreakoutLongStrategy
from strategies.bollinger_band_breakout_long.strategy import BollingerBandBreakoutLongStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BollingerBandBreakoutLongStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_band_breakout_long")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_band_breakout_long")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [BollingerBandBreakoutLongStrategyConfig])
        self.assertEqual(concrete_strategies, [BollingerBandBreakoutLongStrategy])

    def test_discovery_and_recommended_preset_are_consistent(self) -> None:
        descriptor = resolve_strategy("bollinger_band_breakout_long", strategies_root=Path(__file__).resolve().parents[2])
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(BollingerBandBreakoutLongStrategyConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertIs(descriptor.strategy_cls, BollingerBandBreakoutLongStrategy)
        self.assertIs(descriptor.config_cls, BollingerBandBreakoutLongStrategyConfig)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.length)
        self.assertIn(config.exit_option, (1, 2))
        self.assertFalse(payload["backtest"]["download"])

    def test_explicit_fmz_defaults_are_representable(self) -> None:
        config = BollingerBandBreakoutLongStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            length=20,
            multiplier=1.5,
            exit_option=1,
            initial_capital=100000.0, leverage=1.0, order_fraction=1.0,
            max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,
            warmup_days=20,
        )

        self.assertEqual(config.length, 20)
        self.assertEqual(config.multiplier, 1.5)
        self.assertEqual(config.exit_option, 1)
        self.assertEqual(config.order_fraction, 1.0)

    def test_managed_sizing_counts_current_gross_and_reserved_exposure(self) -> None:
        strategy = BollingerBandBreakoutLongStrategy(
            BollingerBandBreakoutLongStrategyConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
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
            patch("strategies.bollinger_band_breakout_long.strategy.sizing_snapshot", return_value=(100.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 5.0)
        for snapshot in ((100.0, 101.0, 0.0), (100.0, 0.0, 101.0)):
            output = StringIO()
            with (
                patch("strategies.bollinger_band_breakout_long.strategy.sizing_snapshot", return_value=snapshot),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._position_quantity(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_upper_crossover_enters_long(self) -> None:
        self.assertEqual(
            BollingerBandBreakoutLongStrategy._signals(
                previous_close=100.0,
                close=112.0,
                previous_upper=100.0,
                upper=110.0,
                previous_lower=80.0,
                lower=82.0,
                previous_middle=90.0,
                middle=96.0,
                exit_option=1,
            ),
            (True, False),
        )

    def test_exit_option_one_uses_lower_band_crossunder(self) -> None:
        self.assertEqual(
            BollingerBandBreakoutLongStrategy._signals(
                previous_close=90.0,
                close=79.0,
                previous_upper=110.0,
                upper=108.0,
                previous_lower=90.0,
                lower=80.0,
                previous_middle=100.0,
                middle=94.0,
                exit_option=1,
            ),
            (False, True),
        )

    def test_exit_option_two_uses_moving_average_crossunder(self) -> None:
        self.assertEqual(
            BollingerBandBreakoutLongStrategy._signals(
                previous_close=100.0,
                close=94.0,
                previous_upper=112.0,
                upper=110.0,
                previous_lower=88.0,
                lower=86.0,
                previous_middle=100.0,
                middle=95.0,
                exit_option=2,
            ),
            (False, True),
        )

    def test_crosses_are_strict_on_the_current_bar(self) -> None:
        self.assertEqual(
            BollingerBandBreakoutLongStrategy._signals(
                previous_close=99.0,
                close=110.0,
                previous_upper=100.0,
                upper=110.0,
                previous_lower=80.0,
                lower=81.0,
                previous_middle=90.0,
                middle=95.0,
                exit_option=1,
            ),
            (False, False),
        )

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)


if __name__ == "__main__":
    unittest.main()
