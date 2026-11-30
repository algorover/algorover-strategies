import ast
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_pct_rsi_mfi_fade import BbPctRsiMfiFade, BbPctRsiMfiFadeConfig


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(open_: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 1:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _managed_strategy(self, *, leverage: float = 1.0) -> BbPctRsiMfiFade:
        strategy = BbPctRsiMfiFade(
            BbPctRsiMfiFadeConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100.0,
                leverage=leverage,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=leverage,
            ),
        )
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

    def _assert_rejection(self, output: StringIO, code: str) -> None:
        payload = self._event(output)
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["stage"], "sizing")
        self.assertEqual(payload["error"]["code"], code)
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_config_constructs(self):
        strategy = self._managed_strategy()
        self.assertEqual(strategy.config.bb_stdev_length, 50)
        self.assertEqual(strategy.config.stop_loss_pct, 8.0)

    def test_advance_synthetic_bars(self):
        strategy = self._managed_strategy()
        for i in range(70):
            close = 100.0 + (i % 7) * 0.5
            open_ = close + (0.3 if i % 2 else -0.3)
            strategy._advance(_bar(open_, close, i + 1), trade=False)

    def test_existing_position_exposure_rejects_another_opening(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_pct_rsi_mfi_fade.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        self._assert_rejection(output, "order_sizing_exposure_limit_exceeded")

    def test_reserved_opening_exposure_rejects_another_opening(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_pct_rsi_mfi_fade.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 80.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        self._assert_rejection(output, "order_sizing_exposure_limit_exceeded")

    def test_flat_account_uses_contract_multiplier_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_pct_rsi_mfi_fade.strategy.sizing_snapshot",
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
        strategy = self._managed_strategy(leverage=2.0)
        output = StringIO()
        with (
            patch(
                "strategies.bb_pct_rsi_mfi_fade.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 3.0)
        self.assertEqual(self._event(output)["context"]["target_notional"], 60.0)

    def test_rounding_failure_is_not_mislabeled_as_minimum(self):
        strategy = self._managed_strategy()

        def fail_rounding(raw, round_down):
            raise ValueError("unsafe secret diagnostic")

        strategy.instrument.make_qty = fail_rounding
        output = StringIO()
        with (
            patch(
                "strategies.bb_pct_rsi_mfi_fade.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_quantity_invalid")

    def test_hard_stop_triggers_for_long_and_short(self):
        strategy = self._managed_strategy()
        self.assertTrue(
            strategy._risk_exit_hit(
                91.9,
                entry_price=100.0,
                is_long=True,
                is_short=False,
            )
        )
        self.assertTrue(
            strategy._risk_exit_hit(
                108.1,
                entry_price=100.0,
                is_long=False,
                is_short=True,
            )
        )

    def test_max_hold_triggers_at_configured_bar(self):
        strategy = self._managed_strategy()
        strategy._bars_in_position = int(strategy.config.max_hold_bars)
        self.assertTrue(
            strategy._risk_exit_hit(
                100.0,
                entry_price=None,
                is_long=True,
                is_short=False,
            )
        )

    def test_sizing_call_passes_both_exposure_snapshots(self):
        source = Path(__file__).parents[1].joinpath("strategy.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "capital_fraction_decision"
        ]
        self.assertEqual(len(calls), 1)
        keyword_names = {keyword.arg for keyword in calls[0].keywords}
        self.assertIn("current_gross_exposure", keyword_names)
        self.assertIn("reserved_open_order_exposure", keyword_names)


if __name__ == "__main__":
    unittest.main()
