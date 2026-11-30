import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.cmo_rmi_thrsi_combo_flip import CmoRmiThrsiComboFlip, CmoRmiThrsiComboFlipConfig


class PackageTests(unittest.TestCase):
    def test_one_bar_flip_waits_for_flat_without_losing_signal(self):
        held = {"short": True}
        pending = {"value": False}
        signals = iter([(True, False), None, None])
        close = Mock()
        enter = Mock(return_value=True)
        state = SimpleNamespace(
            signal_bar_type="bar", instrument=object(),
            config=SimpleNamespace(instrument_id="market"),
            _pending_flip=None, _advance=lambda _bar, trade: next(signals),
            _cancel_conflicting_orders=lambda _: pending["value"],
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: held["short"]),
            close_all_positions=close, _enter=enter,
        )
        bar = SimpleNamespace(bar_type="bar", close=SimpleNamespace(as_double=lambda: 100.0))
        CmoRmiThrsiComboFlip.on_bar(state, bar)
        close.assert_called_once_with("market", reduce_only=True)
        enter.assert_not_called()
        self.assertEqual(state._pending_flip, 1)
        pending["value"] = True
        CmoRmiThrsiComboFlip.on_bar(state, bar)
        enter.assert_not_called()
        pending["value"] = False
        held["short"] = False
        CmoRmiThrsiComboFlip.on_bar(state, bar)
        enter.assert_called_once()
        self.assertIsNone(state._pending_flip)

    def test_opposite_opening_is_cancelled_before_exit(self):
        opening = SimpleNamespace(
            is_reduce_only=False, side=OrderSide.BUY,
            is_pending_cancel=False, is_inflight=False, is_closed=False,
        )
        exit_order = SimpleNamespace(is_reduce_only=True)
        orders = [opening, exit_order]
        cancel = Mock()
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id="market"), id="strategy",
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            cache=SimpleNamespace(orders_open=lambda **_: orders, orders_inflight=lambda **_: []),
            cancel_order=cancel,
        )
        self.assertTrue(CmoRmiThrsiComboFlip._cancel_conflicting_orders(state, -1))
        cancel.assert_called_once_with(opening)
        orders.clear()
        self.assertFalse(CmoRmiThrsiComboFlip._cancel_conflicting_orders(state, -1))
        opening.is_inflight = True  # SUBMITTED/PENDING_UPDATE 仍可撤销。
        orders.append(opening)
        cancel.reset_mock()
        self.assertTrue(CmoRmiThrsiComboFlip._cancel_conflicting_orders(state, -1))
        cancel.assert_called_once_with(opening)
        opening.is_closed = True
        cancel.reset_mock()
        self.assertTrue(CmoRmiThrsiComboFlip._cancel_conflicting_orders(state, -1))
        cancel.assert_not_called()

    def test_config_constructs(self):
        CmoRmiThrsiComboFlip(
            CmoRmiThrsiComboFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100000,
                order_fraction=0.3,
            )
        )

    def test_advance_path(self):
        strategy = CmoRmiThrsiComboFlip(
            CmoRmiThrsiComboFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                initial_capital=100000,
                order_fraction=0.3,
            )
        )
        bar_type = strategy.config.bar_type
        for i in range(120):
            close = 100.0 + (i % 7) - 3.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.5:.2f}"),
                high=Price.from_str(f"{close + 2.0:.2f}"),
                low=Price.from_str(f"{close - 2.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            result = strategy._advance(bar, trade=False)
            if result is not None:
                long_sig, short_sig = result
                self.assertIsInstance(long_sig, bool)
                self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()
