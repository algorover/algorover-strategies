import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bear_power_stance_flip import BearPowerStanceFlip, BearPowerStanceFlipConfig


def _bar(
    bar_type: BarType,
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    ts: int,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_price:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = BearPowerStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        self.strategy = BearPowerStanceFlip(self.config)

    def test_config_defaults(self) -> None:
        self.assertEqual(self.config.sell_level, 10.0)

    def test_advance_numeric_path(self) -> None:
        bars = [
            (100.0, 105.0, 95.0, 98.0),
            (98.0, 102.0, 96.0, 97.0),
            (97.0, 99.0, 90.0, 91.0),
            (91.0, 93.0, 88.0, 89.0),
            (89.0, 95.0, 88.0, 94.0),
        ]
        for index, (o, h, l, c) in enumerate(bars):
            result = self.strategy._advance(
                _bar(self.bar_type, open_price=o, high=h, low=l, close=c, ts=index),
                trade=False,
            )
            if index == 0:
                self.assertIsNone(result)

    def _managed_strategy(self):
        strategy = BearPowerStanceFlip(
            BearPowerStanceFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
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

    def test_existing_and_reserved_exposure_reject_opening(self):
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            strategy = self._managed_strategy()
            output = StringIO()
            with (
                patch(
                    "strategies.bear_power_stance_flip.strategy.sizing_snapshot",
                    return_value=(100.0, gross, reserved),
                ),
                redirect_stdout(output),
            ):
                self.assertIsNone(strategy._qty(10.0))
            payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
            self.assertEqual(payload["event"], "order_sizing.rejected")
            self.assertEqual(payload["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(payload["error"]["effect"], "known_no_effect")
            self.assertFalse(payload["error"]["retry_safe"])
            self.assertEqual(payload["error"]["recovery"], "correct_input")

    def test_flat_entry_uses_contract_multiplier(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with (
            patch(
                "strategies.bear_power_stance_flip.strategy.sizing_snapshot",
                return_value=(100.0, 0.0, 0.0),
            ),
            redirect_stdout(output),
        ):
            quantity = strategy._qty(10.0)
        self.assertEqual(quantity.as_double(), 1.5)
        payload = json.loads(output.getvalue().strip().removeprefix("EDGE_EVENT "))
        self.assertEqual(payload["event"], "order_sizing.approved")
        self.assertEqual(payload["context"]["actual_notional"], 30.0)

    def test_reversal_closes_before_sizing_new_target(self):
        strategy = self._managed_strategy()
        flat = {"value": False}
        portfolio = SimpleNamespace(
            is_net_long=lambda instrument_id: not flat["value"],
            is_net_short=lambda instrument_id: False,
        )
        first_bar = _bar(self.bar_type, open_price=100, high=101, low=99, close=100, ts=1)
        next_bar = _bar(self.bar_type, open_price=100, high=101, low=99, close=100, ts=2)
        with (
            patch.object(
                BearPowerStanceFlip,
                "portfolio",
                new_callable=PropertyMock,
                return_value=portfolio,
            ),
            patch.object(
                BearPowerStanceFlip,
                "cache",
                new_callable=PropertyMock,
                return_value=SimpleNamespace(positions_open=lambda **kwargs: []),
            ),
            patch.object(strategy, "_advance", side_effect=[-1, 1]),
            patch.object(strategy, "_has_pending", return_value=False),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_enter") as enter,
        ):
            strategy.on_bar(first_bar)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            enter.assert_not_called()
            self.assertEqual(strategy._pending_reversal_side, OrderSide.SELL)
            flat["value"] = True
            strategy.on_bar(next_bar)
        enter.assert_called_once_with(OrderSide.SELL, 100.0)
        self.assertIsNone(strategy._pending_reversal_side)


if __name__ == "__main__":
    unittest.main()
