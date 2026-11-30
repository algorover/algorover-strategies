import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.bearish_harami_reversal_short import BearishHaramiReversalShort, BearishHaramiReversalShortConfig
from strategies.bearish_harami_reversal_short.strategy import Candle, exit_reason, is_bearish_harami


class BearishHaramiSignalTests(unittest.TestCase):
    def test_detects_exact_fmz_pattern(self) -> None:
        previous = Candle(open=100.0, high=112.0, low=98.0, close=110.0)
        current = Candle(open=108.0, high=109.0, low=101.0, close=102.0)
        self.assertTrue(is_bearish_harami(previous, current, min_body_pct=3.0))

    def test_rejects_body_below_minimum(self) -> None:
        previous = Candle(open=100.0, high=112.0, low=98.0, close=110.0)
        current = Candle(open=109.5, high=110.0, low=108.0, close=109.0)
        self.assertFalse(is_bearish_harami(previous, current, min_body_pct=3.0))


class BearishHaramiExitTests(unittest.TestCase):
    def test_take_profit_uses_bar_low(self) -> None:
        candle = Candle(open=101.0, high=110.0, low=79.0, close=100.0)
        self.assertEqual(exit_reason(candle, 100.0, 10.0, 20.0), "take_profit")

    def test_stop_loss_uses_bar_high(self) -> None:
        candle = Candle(open=101.0, high=111.0, low=90.0, close=100.0)
        self.assertEqual(exit_reason(candle, 100.0, 10.0, 20.0), "stop_loss")


class BearishHaramiPackageTests(unittest.TestCase):
    def test_exports(self) -> None:
        self.assertEqual(BearishHaramiReversalShortConfig.__name__, "BearishHaramiReversalShortConfig")
        self.assertEqual(BearishHaramiReversalShort.__name__, "BearishHaramiReversalShort")

    def test_default_config(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        config = json.loads((package_dir / "configs" / "default.json").read_text(encoding="utf-8"))
        self.assertEqual(config["strategy"]["take_profit_pct"], 0.029)
        self.assertEqual(config["strategy"]["stop_loss_pct"], 0.014)

    def _managed_strategy(self):
        strategy = BearishHaramiReversalShort(
            BearishHaramiReversalShortConfig(
                instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("HYPEUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
                initial_capital=100.0,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=0.3,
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

    def test_existing_or_reserved_exposure_rejects_opening(self):
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with (
                patch(
                    "strategies.bearish_harami_reversal_short.strategy.sizing_snapshot",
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

    def test_flat_managed_entry_uses_contract_multiplier(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bearish_harami_reversal_short.strategy.sizing_snapshot",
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
