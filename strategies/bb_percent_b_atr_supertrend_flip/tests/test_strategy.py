import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_percent_b_atr_supertrend_flip import (
    BbPercentBAtrSupertrendFlip,
    BbPercentBAtrSupertrendFlipConfig,
)

_BAR_TYPE = "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"


def _bar(close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BarType.from_str(_BAR_TYPE),
        open=Price.from_str(f"{close - 8:.2f}"),
        high=Price.from_str(f"{close + 25:.2f}"),
        low=Price.from_str(f"{close - 25:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def _assert_exposure_rejection(self, output: StringIO) -> None:
        line = output.getvalue().strip()
        self.assertTrue(line.startswith("EDGE_EVENT "))
        payload = json.loads(line.removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["schema"], "algorover.runtime-event/v1")
        self.assertEqual(payload["event"], "order_sizing.rejected")
        self.assertEqual(payload["stage"], "sizing")
        self.assertEqual(
            payload["error"]["code"],
            "order_sizing_exposure_limit_exceeded",
        )
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")
        self.assertNotIn("secret", line.lower())

    def _managed_strategy(self) -> BbPercentBAtrSupertrendFlip:
        config = BbPercentBAtrSupertrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(_BAR_TYPE),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbPercentBAtrSupertrendFlip(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_config_constructs(self):
        config = BbPercentBAtrSupertrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(_BAR_TYPE),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbPercentBAtrSupertrendFlip(config)
        self.assertEqual(strategy.config.bb_length, 100)
        self.assertEqual(strategy.config.bb_stdev, 10.0)
        self.assertEqual(strategy.config.warmup_days, 150)

    def test_advance_synthetic_bars(self):
        config = BbPercentBAtrSupertrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(_BAR_TYPE),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbPercentBAtrSupertrendFlip(config)
        price = 50000.0
        for i in range(140):
            price += 30.0 if i % 6 else -12.0
            strategy._advance(_bar(price, i + 1), trade=False)
        self.assertGreaterEqual(len(strategy._close_hist), 100)
        self.assertTrue(strategy._ma_close.initialized)

    def test_existing_position_exposure_rejects_another_opening(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_atr_supertrend_flip.strategy.sizing_snapshot",
                return_value=(100.0, 80.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        self._assert_exposure_rejection(output)

    def test_reserved_opening_exposure_rejects_another_opening(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_atr_supertrend_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 80.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(1.0))
        self._assert_exposure_rejection(output)

    def test_flat_account_uses_contract_multiplier_and_emits_approval(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_atr_supertrend_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        line = output.getvalue().strip()
        self.assertTrue(line.startswith("EDGE_EVENT "))
        payload = json.loads(line.removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["target_notional"], 30.0)
        self.assertEqual(payload["context"]["actual_notional"], 30.0)

    def test_leverage_changes_target_notional_linearly(self) -> None:
        config = BbPercentBAtrSupertrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(_BAR_TYPE),
            initial_capital=100.0,
            leverage=2.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=2.0,
        )
        strategy = BbPercentBAtrSupertrendFlip(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_atr_supertrend_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 3.0)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["context"]["target_notional"], 60.0)

    def test_rounding_failure_keeps_quantity_error_code(self) -> None:
        strategy = self._managed_strategy()

        def _reject_rounding(raw, round_down):
            raise ValueError("sensitive exchange detail")

        strategy.instrument.make_qty = _reject_rounding
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_atr_supertrend_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        line = output.getvalue().strip()
        payload = json.loads(line.removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_quantity_invalid")
        self.assertNotIn("sensitive exchange detail", line)

    def test_minimum_notional_rejection_keeps_shared_error_contract(self) -> None:
        strategy = self._managed_strategy()
        strategy.instrument.min_notional = SimpleNamespace(as_double=lambda: 40.0)
        output = StringIO()
        with (
            patch(
                "strategies.bb_percent_b_atr_supertrend_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            self.assertIsNone(strategy._qty(10.0))
        line = output.getvalue().strip()
        payload = json.loads(line.removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["error"]["code"], "order_size_below_minimum")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_reset_clears_risk_state(self) -> None:
        strategy = self._managed_strategy()
        strategy._bars_in_position = 5
        strategy.on_reset()
        self.assertEqual(strategy._bars_in_position, 0)

    def test_risk_flatten_does_not_duplicate_pending_exit(self) -> None:
        strategy = self._managed_strategy()
        with (
            patch.object(strategy, "_has_pending", return_value=True),
            patch.object(strategy, "close_all_positions") as close_all,
        ):
            self.assertFalse(strategy._flatten_if_no_pending())
        close_all.assert_not_called()

    def test_hard_stop_triggers_for_long_and_short(self) -> None:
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

    def test_max_hold_triggers_at_configured_bar(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
