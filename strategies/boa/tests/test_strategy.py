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

from strategies.boa import Boa, BoaConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BoaManagedSizingTests(unittest.TestCase):
    def _strategy(self) -> Boa:
        strategy = Boa(
            BoaConfig(
                instrument_id=InstrumentId.from_str("ETH-USDT-SWAP.OKX"),
                bar_type=BarType.from_str("ETH-USDT-SWAP.OKX-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.95,
                max_total_exposure_fraction=0.95,
                max_equivalent_leverage=1.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_shared_managed_sizing_includes_filled_and_reserved_exposure(self) -> None:
        strategy = self._strategy()
        output = StringIO()
        with (
            patch("strategies.boa.strategy.sizing_snapshot", return_value=(100.0, 0.0, 0.0)),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 4.75)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["target_notional"], 95.0)

        for snapshot in ((100.0, 96.0, 0.0), (100.0, 0.0, 96.0)):
            output = StringIO()
            with (
                patch("strategies.boa.strategy.sizing_snapshot", return_value=snapshot),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_preset_and_runtime_declarations(self) -> None:
        preset = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertNotIn("notional_fraction", preset["strategy"])
        self.assertEqual(preset["strategy"]["order_fraction"], 0.95)
        params = {entry["name"]: entry for entry in manifest["parameter_definitions"]}
        self.assertEqual(params["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertEqual(params["max_total_exposure_fraction"]["role"], "strategy_private")
        self.assertFalse(params["max_total_exposure_fraction"]["editable"])


if __name__ == "__main__":
    unittest.main()
