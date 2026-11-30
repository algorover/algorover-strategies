from __future__ import annotations

import json
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.bloodhound.strategy import Bloodhound, BloodhoundConfig
from strategies.bloodhound.scoring import margin_tier_pct


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BloodhoundManagedSizingTests(unittest.TestCase):
    def _strategy(self) -> Bloodhound:
        strategy = Bloodhound(
            BloodhoundConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=1000.0,
                leverage=2.0,
                order_fraction=0.1,
                max_total_exposure_fraction=0.15,
                max_equivalent_leverage=2.0,
            ),
        )
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_score_tier_is_bounded_and_managed_quantity_respects_multiplier(self) -> None:
        self.assertEqual(margin_tier_pct(5.0, 10.0), 10.0)
        self.assertEqual(margin_tier_pct(6.0, 10.0), 12.5)
        self.assertEqual(margin_tier_pct(8.0, 10.0), 15.0)
        strategy = self._strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bloodhound.strategy.sizing_snapshot",
                return_value=(1000.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._position_quantity(100.0, 1.5)
        self.assertEqual(quantity.as_double(), 1.5)
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["target_notional"], 300.0)
        self.assertEqual(event["context"]["strategy_size_multiplier"], 1.5)

    def test_existing_or_reserved_exposure_rejects_another_entry(self) -> None:
        for snapshot in ((1000.0, 2000.0, 0.0), (1000.0, 0.0, 2000.0)):
            strategy = self._strategy()
            output = StringIO()
            with (
                patch(
                    "strategies.bloodhound.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._position_quantity(100.0, 1.5))
            event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")

    def test_minimum_and_precision_errors_keep_shared_codes(self) -> None:
        strategy = self._strategy()
        strategy.instrument.min_quantity = Quantity.from_int(2)
        output = StringIO()
        with (
            patch(
                "strategies.bloodhound.strategy.sizing_snapshot",
                return_value=(1000.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._position_quantity(100.0, 1.5))
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["error"]["code"], "order_size_below_minimum")

        strategy = self._strategy()
        strategy.instrument.make_qty = lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("precision rejected"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bloodhound.strategy.sizing_snapshot",
                return_value=(1000.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._position_quantity(100.0, 1.5))
        event = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(event["error"]["code"], "order_quantity_invalid")

    def test_preset_and_manifest_keep_managed_parameter_roles(self) -> None:
        preset = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertAlmostEqual(preset["strategy"]["order_fraction"] * 1.5, 0.15)
        definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(definitions["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertTrue(definitions["max_equivalent_leverage"]["editable"])
        self.assertEqual(definitions["max_total_exposure_fraction"]["role"], "strategy_private")
        self.assertFalse(definitions["max_total_exposure_fraction"]["editable"])

    def test_all_presets_construct_the_managed_config(self) -> None:
        for preset_name in ("default", "research"):
            with self.subTest(preset=preset_name):
                preset = json.loads(
                    (PACKAGE_ROOT / "configs" / f"{preset_name}.json").read_text(),
                )
                config = BloodhoundConfig(**preset["strategy"])
                self.assertNotIn("margin_pct", preset["strategy"])
                self.assertGreater(config.order_fraction, 0.0)
                self.assertGreaterEqual(
                    config.max_total_exposure_fraction,
                    config.order_fraction,
                )


if __name__ == "__main__":
    unittest.main()
