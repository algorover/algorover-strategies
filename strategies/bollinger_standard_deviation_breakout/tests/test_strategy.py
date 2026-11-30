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

import strategies.bollinger_standard_deviation_breakout as package
from strategies.bollinger_standard_deviation_breakout.strategy import BollingerStandardDeviationBreakoutStrategy
from strategies.bollinger_standard_deviation_breakout.strategy import BollingerStandardDeviationBreakoutStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BollingerStandardDeviationBreakoutTest(unittest.TestCase):
    def test_discovery_and_package_exports(self) -> None:
        descriptor = resolve_strategy(
            "bollinger_standard_deviation_breakout",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.strategy_cls, BollingerStandardDeviationBreakoutStrategy)
        self.assertIs(descriptor.config_cls, BollingerStandardDeviationBreakoutStrategyConfig)

        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_standard_deviation_breakout")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_standard_deviation_breakout")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [BollingerStandardDeviationBreakoutStrategyConfig])
        self.assertEqual(concrete_strategies, [BollingerStandardDeviationBreakoutStrategy])

    def test_defaults_preserve_fmz_numeric_inputs_and_bar_spec(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(BollingerStandardDeviationBreakoutStrategyConfig, payload["strategy"])

        self.assertEqual(config.length, 55)
        self.assertEqual(config.multiplier, 1.0)
        self.assertEqual(config.order_fraction, 0.004)
        self.assertEqual(config.max_total_exposure_fraction, 0.008)
        self.assertEqual(config.warmup_days, 1)
        self.assertTrue(str(config.bar_type).endswith("1-MINUTE-LAST-EXTERNAL"))

    def test_regime_changes_only_after_opposite_band_breach(self) -> None:
        next_regime = BollingerStandardDeviationBreakoutStrategy._next_breach_regime

        self.assertEqual(next_regime(current_regime=0, close=111.0, upper=110.0, lower=90.0), 1)
        self.assertEqual(next_regime(current_regime=1, close=112.0, upper=110.0, lower=90.0), 1)
        self.assertEqual(next_regime(current_regime=1, close=100.0, upper=110.0, lower=90.0), 1)
        self.assertEqual(next_regime(current_regime=1, close=89.0, upper=110.0, lower=90.0), -1)
        self.assertEqual(next_regime(current_regime=-1, close=111.0, upper=110.0, lower=90.0), 1)

    def test_band_equality_is_not_a_breach(self) -> None:
        next_regime = BollingerStandardDeviationBreakoutStrategy._next_breach_regime

        self.assertEqual(next_regime(current_regime=0, close=110.0, upper=110.0, lower=90.0), 0)
        self.assertEqual(next_regime(current_regime=0, close=90.0, upper=110.0, lower=90.0), 0)

    def test_managed_sizing_counts_current_and_reserved_exposure(self) -> None:
        config = BollingerStandardDeviationBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("HYPEUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.004,
            max_total_exposure_fraction=0.008,
            max_equivalent_leverage=1.0,
        )
        strategy = BollingerStandardDeviationBreakoutStrategy(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bollinger_standard_deviation_breakout.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0)
        self.assertAlmostEqual(quantity.as_double(), 0.04)
        self.assertEqual(
            json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))["event"],
            "order_sizing.approved",
        )

        for snapshot in ((100.0, 100.0, 0.0), (100.0, 0.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bollinger_standard_deviation_breakout.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._position_quantity(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_average_fill_loss_stop(self) -> None:
        config = BollingerStandardDeviationBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("HYPEUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100.0,
            order_fraction=0.004,
        )
        strategy = BollingerStandardDeviationBreakoutStrategy(config)
        with patch.object(strategy, "_average_entry_price", return_value=100.0):
            self.assertTrue(strategy._loss_exit_hit(91.0, 1))
            self.assertFalse(strategy._loss_exit_hit(93.0, 1))

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
