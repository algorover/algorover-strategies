import ast
import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from datetime import timezone
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.bb_percent_b_long_bracket import BbPercentBLongBracket
from strategies.bb_percent_b_long_bracket import BbPercentBLongBracketConfig


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _managed_strategy(self) -> BbPercentBLongBracket:
        strategy = BbPercentBLongBracket(
            BbPercentBLongBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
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
        self.assertEqual(strategy.config.take_profit_pct, 5.0)
        self.assertEqual(strategy.config.stop_loss_pct, 8.0)

    def test_advance_warmup_path(self):
        strategy = self._managed_strategy()
        closes = [100.0 - i * 0.5 for i in range(30)]
        for index, close in enumerate(closes, start=1):
            strategy._advance(_make_bar(close, index=index), trade=False)
        sig = strategy._advance(_make_bar(85.0, index=31), trade=True)
        self.assertIsInstance(sig, bool)

    def test_actual_qty_path_rounds_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_long_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(11.0)
        self.assertEqual(quantity.as_double(), 1.364)
        payload = self._event(output)
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)
        self.assertAlmostEqual(payload["context"]["actual_notional"], 30.008)

    def test_filled_or_reserved_exposure_rejects_another_opening(self):
        for gross, reserved in ((80.0, 0.0), (0.0, 80.0)):
            with self.subTest(gross=gross, reserved=reserved):
                strategy = self._managed_strategy()
                output = StringIO()
                with (
                    patch(
                        "strategies.bb_percent_b_long_bracket.strategy.sizing_snapshot",
                        return_value=(100.0, gross, reserved),
                    ),
                    redirect_stdout(output),
                ):
                    self.assertIsNone(strategy._qty(10.0))
                self._assert_rejection(output, "order_sizing_exposure_limit_exceeded")

    def test_minimum_rejection_emits_exact_event(self):
        strategy = self._managed_strategy()
        strategy.instrument.min_quantity = SimpleNamespace(as_double=lambda: 2.0)
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_long_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_size_below_minimum")

    def test_rounding_failure_is_not_mislabeled_as_minimum(self):
        strategy = self._managed_strategy()

        def fail_rounding(raw, round_down):
            raise ValueError("unsafe secret diagnostic")

        strategy.instrument.make_qty = fail_rounding
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_long_bracket.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_quantity_invalid")

    def test_loss_stop_is_a_real_bracket_exit(self):
        strategy = self._managed_strategy()
        strategy._stop_price = 92.0
        strategy._take_profit_price = 105.0
        self.assertTrue(strategy._bracket_hit(high=100.0, low=91.9))
        self.assertFalse(strategy._bracket_hit(high=100.0, low=92.1))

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
