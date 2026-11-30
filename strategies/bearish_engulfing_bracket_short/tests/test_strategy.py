import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bearish_engulfing_bracket_short import (
    BearishEngulfingBracketShort,
    BearishEngulfingBracketShortConfig,
)
from strategies.bearish_engulfing_bracket_short.strategy import bearish_engulfing_signal


class PackageTests(unittest.TestCase):
    def test_bearish_engulfing_detection(self) -> None:
        self.assertTrue(
            bearish_engulfing_signal(
                prev_open=100.0,
                prev_close=102.0,
                open_=103.0,
                close=98.0,
                min_body=0.5,
            ),
        )

    def test_advance_numeric_path(self) -> None:
        config = BearishEngulfingBracketShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            order_fraction=0.3,
            min_body_pct=0.00001,
        )
        strategy = BearishEngulfingBracketShort(config)
        bar_type = config.bar_type
        series = [
            (100.0, 101.0, 99.0, 100.5),
            (100.5, 102.0, 100.0, 101.5),
            (103.0, 104.0, 97.0, 98.0),
            (98.0, 99.0, 96.0, 97.0),
            (97.0, 98.0, 95.0, 96.0),
        ]
        for index, (o, h, l, c) in enumerate(series):
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{o:.2f}"),
                high=Price.from_str(f"{h:.2f}"),
                low=Price.from_str(f"{l:.2f}"),
                close=Price.from_str(f"{c:.2f}"),
                volume=Quantity.from_str("1.0000"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)

    def _managed_strategy(self):
        config = BearishEngulfingBracketShortConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=0.3,
            max_equivalent_leverage=1.0,
        )
        strategy = BearishEngulfingBracketShort(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_existing_and_reserved_exposure_reject_opening(self):
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bearish_engulfing_bracket_short.strategy.sizing_snapshot",
                    return_value=(100.0, gross, reserved),
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(self._managed_strategy()._qty(10.0))
            payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(payload["event"], "order_sizing.rejected")
            self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(payload["error"]["effect"], "known_no_effect")
            self.assertFalse(payload["error"]["retry_safe"])
            self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_flat_entry_uses_contract_multiplier_and_emits_approval(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bearish_engulfing_bracket_short.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["actual_notional"], 30.0)


if __name__ == "__main__":
    unittest.main()
