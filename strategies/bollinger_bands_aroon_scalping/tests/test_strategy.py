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
from nautilus_trader.model.objects import Quantity

import strategies.bollinger_bands_aroon_scalping as package
from strategies.bollinger_bands_aroon_scalping.strategy import BollingerBandsAroonScalpingStrategy
from strategies.bollinger_bands_aroon_scalping.strategy import BollingerBandsAroonScalpingStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BollingerBandsAroonScalpingStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_strategy_and_config(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_aroon_scalping")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_aroon_scalping")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [BollingerBandsAroonScalpingStrategyConfig])
        self.assertEqual(concrete_strategies, [BollingerBandsAroonScalpingStrategy])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("bollinger_bands_aroon_scalping", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, BollingerBandsAroonScalpingStrategy)
        self.assertIs(descriptor.config_cls, BollingerBandsAroonScalpingStrategyConfig)

    def test_defaults_preserve_source_inputs_and_minute_bars(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(BollingerBandsAroonScalpingStrategyConfig, payload["strategy"])

        self.assertEqual(config.bb_length, 25)
        self.assertEqual(config.bb_multiplier, 2.0)
        self.assertEqual(config.aroon_length, 288)
        self.assertEqual(config.confirmation, 126.0)
        self.assertEqual(config.stop, 70.0)
        self.assertEqual(config.order_fraction, 0.3)
        self.assertEqual(config.stop_loss_pct, 8.0)
        self.assertEqual(config.warmup_days, 1)
        self.assertTrue(str(config.bar_type).endswith("1-MINUTE-LAST-EXTERNAL"))

    def test_aroon_uses_length_plus_one_bars_and_most_recent_tie(self) -> None:
        calculate = BollingerBandsAroonScalpingStrategy._aroon_up

        self.assertEqual(calculate((5.0, 4.0, 3.0, 2.0, 1.0), 4), 0.0)
        self.assertEqual(calculate((1.0, 2.0, 3.0, 4.0, 5.0), 4), 100.0)
        self.assertEqual(calculate((1.0, 5.0, 2.0, 5.0, 3.0), 4), 75.0)

    def test_entry_preserves_counterintuitive_middle_crossunder(self) -> None:
        entry, exit_signal = BollingerBandsAroonScalpingStrategy._signals(
            previous_close=101.0,
            close=99.0,
            previous_middle=100.0,
            middle=100.0,
            previous_upper=110.0,
            upper=110.0,
            aroon_up=95.0,
            confirmation=90.0,
            stop=70.0,
        )

        self.assertTrue(entry)
        self.assertFalse(exit_signal)

    def test_confirmation_and_stop_thresholds_are_strict(self) -> None:
        signals = BollingerBandsAroonScalpingStrategy._signals
        common = {
            "previous_close": 101.0,
            "close": 99.0,
            "previous_middle": 100.0,
            "middle": 100.0,
            "previous_upper": 110.0,
            "upper": 110.0,
            "confirmation": 90.0,
            "stop": 70.0,
        }

        self.assertEqual(signals(aroon_up=90.0, **common), (False, False))
        self.assertEqual(signals(aroon_up=70.0, **common), (False, False))
        self.assertEqual(signals(aroon_up=69.0, **common), (False, True))

    def test_upper_crossunder_exits_independently_of_aroon(self) -> None:
        entry, exit_signal = BollingerBandsAroonScalpingStrategy._signals(
            previous_close=111.0,
            close=108.0,
            previous_middle=100.0,
            middle=100.0,
            previous_upper=110.0,
            upper=109.0,
            aroon_up=95.0,
            confirmation=90.0,
            stop=70.0,
        )

        self.assertFalse(entry)
        self.assertTrue(exit_signal)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)

    def test_managed_sizing_rejects_filled_and_reserved_exposure(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs/default.json").read_text())
        config = instantiate_config_class(BollingerBandsAroonScalpingStrategyConfig, payload["strategy"])
        strategy = BollingerBandsAroonScalpingStrategy(config)
        strategy.instrument = SimpleNamespace(
            multiplier=1.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.bollinger_bands_aroon_scalping.strategy.sizing_snapshot", return_value=(100000.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0)
        self.assertEqual(quantity.as_double(), 3000.0)
        for snapshot in ((100000.0, 1000000.0, 0.0), (100000.0, 0.0, 1000000.0)):
            output = StringIO()
            with (
                patch("strategies.bollinger_bands_aroon_scalping.strategy.sizing_snapshot", return_value=snapshot),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._position_quantity(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")


if __name__ == "__main__":
    unittest.main()
