"""Focused tests for the Boll Simple migration."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.objects import Quantity
from strategies.boll_simple.strategy import BollSimple, BollSimpleConfig, direction_from_closes


class BollSimpleTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = BollSimpleConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            period=20,
            stddev_multiplier=2.0,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
            warmup_days=1,
        )
        self.assertEqual(config.period, 20)
        self.assertEqual(config.stddev_multiplier, 2.0)
        self.assertEqual(config.order_fraction, 0.3)
        self.assertEqual(config.stop_loss_pct, 8.0)

    def test_direction_uses_latest_close_and_middle_band(self) -> None:
        self.assertEqual(direction_from_closes([1.0] * 19, 20), 0)
        self.assertEqual(direction_from_closes([1.0] * 19 + [2.0], 20), 1)
        self.assertEqual(direction_from_closes([2.0] * 19 + [1.0], 20), -1)
        self.assertEqual(direction_from_closes([1.0] * 20, 20), 0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).parents[1]
        payload = json.loads((package_dir / "configs/default.json").read_text())
        strategy_values = payload["strategy"]
        config = BollSimpleConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy("boll_simple", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "BollSimple")
        self.assertEqual(descriptor.config_cls.__name__, "BollSimpleConfig")

    def test_managed_quantity_uses_current_and_reserved_exposure(self) -> None:
        config = BollSimpleConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            initial_capital=100.0, leverage=1.0, order_fraction=0.3,
            max_total_exposure_fraction=0.3, max_equivalent_leverage=1.0,
        )
        strategy = BollSimple(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0, min_quantity=None, min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch("strategies.boll_simple.strategy.sizing_snapshot", return_value=(100.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._quantity(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        for snapshot in ((100.0, 100.0, 0.0), (100.0, 0.0, 100.0)):
            output = StringIO()
            with (
                patch("strategies.boll_simple.strategy.sizing_snapshot", return_value=snapshot),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._quantity(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")


if __name__ == "__main__":
    unittest.main()
