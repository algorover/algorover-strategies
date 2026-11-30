import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.bb_percent_b_cmo_cross import BbPercentBCmoCross, BbPercentBCmoCrossConfig


class PackageTests(unittest.TestCase):
    def _strategy(self, *, leverage: float = 1.0) -> BbPercentBCmoCross:
        config = BbPercentBCmoCrossConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=leverage,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=leverage,
        )
        strategy = BbPercentBCmoCross(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def _event(self, output: StringIO) -> dict:
        line = output.getvalue().strip()
        self.assertTrue(line.startswith("EDGE_EVENT "))
        self.assertNotIn("secret", line.lower())
        return json.loads(line.removeprefix("EDGE_EVENT "))

    def test_config_constructs(self):
        strategy = self._strategy()
        self.assertEqual(strategy.config.bb_length, 20)

    def test_flat_account_uses_actual_qty_path_and_emits_approval(self):
        strategy = self._strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_cmo_cross.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = self._event(output)
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)
        self.assertEqual(payload["context"]["actual_notional"], 30.0)

    def test_leverage_changes_target_notional_linearly(self):
        strategy = self._strategy(leverage=2.0)
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_cmo_cross.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 3.0)
        self.assertEqual(self._event(output)["context"]["target_notional"], 60.0)

    def _assert_exposure_rejection(self, *, gross: float, reserved: float):
        strategy = self._strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_cmo_cross.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        payload = self._event(output)
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(
            payload["error"]["code"],
            "order_sizing_exposure_limit_exceeded",
        )
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_existing_position_exposure_rejects_another_opening(self):
        self._assert_exposure_rejection(gross=80.0, reserved=0.0)

    def test_reserved_opening_exposure_rejects_another_opening(self):
        self._assert_exposure_rejection(gross=0.0, reserved=80.0)

    def test_rounding_failure_keeps_quantity_error_code(self):
        strategy = self._strategy()

        def _reject_rounding(raw, round_down):
            raise ValueError("sensitive exchange detail")

        strategy.instrument.make_qty = _reject_rounding
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_cmo_cross.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = self._event(output)
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")
        self.assertNotIn("sensitive exchange detail", output.getvalue())

    def test_minimum_notional_rejection_keeps_shared_error_contract(self):
        strategy = self._strategy()
        strategy.instrument.min_notional = SimpleNamespace(as_double=lambda: 40.0)
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_cmo_cross.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        payload = self._event(output)
        self.assertEqual(payload["error"]["code"], "order_size_below_minimum")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_completed_close_loss_exit_handles_long_and_short(self):
        strategy = self._strategy()
        self.assertTrue(
            strategy._loss_exit_hit(
                91.9,
                entry_price=100.0,
                is_long=True,
                is_short=False,
            )
        )
        self.assertTrue(
            strategy._loss_exit_hit(
                108.1,
                entry_price=100.0,
                is_long=False,
                is_short=True,
            )
        )
        self.assertFalse(
            strategy._loss_exit_hit(
                100.0,
                entry_price=None,
                is_long=True,
                is_short=False,
            )
        )


if __name__ == "__main__":
    unittest.main()
