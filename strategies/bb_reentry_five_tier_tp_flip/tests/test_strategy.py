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

from strategies.bb_reentry_five_tier_tp_flip import BbReentryFiveTierTpFlip, BbReentryFiveTierTpFlipConfig
from strategies.bb_reentry_five_tier_tp_flip.strategy import crossed_over, in_session_minutes


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 0.5:.2f}"),
        high=Price.from_str(f"{close + 1.0:.2f}"),
        low=Price.from_str(f"{close - 1.0:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")
        self.config = BbReentryFiveTierTpFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            bb_length=5,
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            warmup_days=5,
        )
        self.strategy = BbReentryFiveTierTpFlip(self.config)

    def _managed_strategy(self, *, leverage: float = 1.0) -> BbReentryFiveTierTpFlip:
        config = BbReentryFiveTierTpFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100.0,
            leverage=leverage,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=leverage,
            bb_length=5,
            warmup_days=5,
        )
        strategy = BbReentryFiveTierTpFlip(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def _assert_rejection(self, output: StringIO, expected_code: str) -> None:
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["stage"], "sizing")
        self.assertEqual(payload["error"]["code"], expected_code)
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_crossed_over(self) -> None:
        self.assertTrue(crossed_over(98.0, 100.0, 101.0, 100.0))

    def test_session_filter(self) -> None:
        # 2023-11-15 12:00:00 UTC → minute 720 within 09:30-16:00 window
        ts = 1_700_044_800_000_000_000
        self.assertTrue(in_session_minutes(ts, 570, 960))

    def test_advance_numeric_path(self) -> None:
        base = 100.0
        for idx in range(30):
            close = base + (idx % 5) - 2.0
            result = self.strategy._advance(
                _bar(self.bar_type, close, (idx + 1) * 300_000_000_000),
                trade=False,
            )
        self.assertIsNotNone(result)

    def test_pending_guard_does_not_block_exit_path(self) -> None:
        source = Path("strategies/bb_reentry_five_tier_tp_flip/strategy.py").read_text()
        marker = "if self._has_pending():"
        idx = source.find(marker)
        self.assertGreater(idx, 0)
        self.assertIn("_manage_exits", source[:idx])

    def test_existing_position_or_reserved_order_blocks_reentry(self) -> None:
        for snapshot in ((100.0, 80.0, 0.0), (100.0, 0.0, 80.0)):
            strategy = self._managed_strategy()
            output = StringIO()
            with (
                patch(
                    "strategies.bb_reentry_five_tier_tp_flip.strategy.sizing_snapshot",
                    return_value=snapshot,
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            self._assert_rejection(output, "order_sizing_exposure_limit_exceeded")

    def test_reentry_sizing_scales_with_leverage_and_multiplier(self) -> None:
        strategy = self._managed_strategy(leverage=2.0)
        output = StringIO()
        with (
            patch(
                "strategies.bb_reentry_five_tier_tp_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 3.0)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 60.0)
        self.assertEqual(payload["context"]["actual_notional"], 60.0)

    def test_rounding_and_minimum_errors_keep_shared_codes(self) -> None:
        strategy = self._managed_strategy()
        strategy.instrument.min_quantity = Quantity.from_str("2.000")
        output = StringIO()
        with (
            patch(
                "strategies.bb_reentry_five_tier_tp_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_size_below_minimum")

        strategy = self._managed_strategy()
        strategy.instrument.make_qty = lambda raw, round_down: (_ for _ in ()).throw(
            ValueError("precision rejected")
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_reentry_five_tier_tp_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        self._assert_rejection(output, "order_quantity_invalid")


if __name__ == "__main__":
    unittest.main()
