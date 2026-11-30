from __future__ import annotations

import json
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.bobcat import Bobcat, BobcatConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BobcatManagedSizingTests(unittest.TestCase):
    def _strategy(self) -> Bobcat:
        strategy = Bobcat(
            BobcatConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100.0,
                leverage=5.0,
                order_fraction=0.2,
                max_total_exposure_fraction=0.2,
                max_equivalent_leverage=5.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_dynamic_leverage_uses_shared_managed_sizing_gate(self) -> None:
        strategy = self._strategy()
        output = StringIO()
        with (
            patch("strategies.bobcat.strategy.sizing_snapshot", return_value=(100.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(10.0, 5.0)
        self.assertEqual(quantity.as_double(), 5.0)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["context"]["target_notional"], 100.0)

        output = StringIO()
        with (
            patch("strategies.bobcat.strategy.sizing_snapshot", return_value=(100.0, 500.0, 0.0)),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._position_quantity(10.0, 5.0))
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_preset_replaces_margin_fraction_with_managed_runtime_fields(self) -> None:
        preset = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertNotIn("margin_pct", preset["strategy"])
        self.assertEqual(preset["strategy"]["order_fraction"], 0.2)
        self.assertEqual(preset["strategy"]["max_equivalent_leverage"], 10.0)
        parameters = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(parameters["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertFalse(parameters["max_total_exposure_fraction"]["editable"])

    def test_all_presets_construct_the_managed_config(self) -> None:
        for preset_name in ("default", "research"):
            with self.subTest(preset=preset_name):
                preset = json.loads(
                    (PACKAGE_ROOT / "configs" / f"{preset_name}.json").read_text(),
                )
                config = BobcatConfig(**preset["strategy"])
                self.assertNotIn("margin_pct", preset["strategy"])
                self.assertGreater(config.order_fraction, 0.0)
                self.assertGreaterEqual(
                    config.max_total_exposure_fraction,
                    config.order_fraction,
                )


if __name__ == "__main__":
    unittest.main()
