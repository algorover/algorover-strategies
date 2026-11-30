import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_outside_bar_confirm_flip import (
    BbOutsideBarConfirmFlip,
    BbOutsideBarConfirmFlipConfig,
)


def _bar(close: float, ts: int, spread: float = 20.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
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
        self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
        self.assertEqual(payload["error"]["effect"], "known_no_effect")
        self.assertFalse(payload["error"]["retry_safe"])
        self.assertEqual(payload["error"]["recovery"], "correct_input")
        self.assertNotIn("secret", line.lower())

    def _managed_strategy(self) -> BbOutsideBarConfirmFlip:
        config = BbOutsideBarConfirmFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbOutsideBarConfirmFlip(config)
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_config_constructs(self) -> None:
        config = BbOutsideBarConfirmFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbOutsideBarConfirmFlip(config)
        self.assertEqual(strategy.config.bb_length, 20)
        self.assertEqual(strategy.config.bb_mult, 1.2)

    def test_advance_synthetic_bars(self) -> None:
        config = BbOutsideBarConfirmFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = BbOutsideBarConfirmFlip(config)
        price = 50000.0
        for i in range(30):
            price += 80.0 if i % 5 == 0 else -40.0
            strategy._advance(_bar(price, (i + 1) * 3_600_000_000_000), trade=False)
        self.assertGreaterEqual(len(strategy._closes), 20)
        self.assertIsNotNone(strategy._prev_high)

    def test_existing_position_exposure_rejects_another_opening(self) -> None:
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bb_outside_bar_confirm_flip.strategy.sizing_snapshot",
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
                "strategies.bb_outside_bar_confirm_flip.strategy.sizing_snapshot",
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
                "strategies.bb_outside_bar_confirm_flip.strategy.sizing_snapshot",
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

    def test_hard_stop_triggers_for_long_and_short(self) -> None:
        strategy = self._managed_strategy()
        strategy._entry_price = 100.0
        self.assertTrue(strategy._risk_exit_hit(91.9, is_long=True, is_short=False))
        self.assertTrue(strategy._risk_exit_hit(108.1, is_long=False, is_short=True))

    def test_max_hold_triggers_at_configured_bar(self) -> None:
        strategy = self._managed_strategy()
        strategy._entry_price = 100.0
        strategy._bars_in_position = int(strategy.config.max_hold_bars)
        self.assertTrue(strategy._risk_exit_hit(100.0, is_long=True, is_short=False))


if __name__ == "__main__":
    unittest.main()
