from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.combo_2_20_ema_bandpass_filter import ComboEmaBandpass, ComboEmaBandpassConfig
from strategies.combo_2_20_ema_bandpass_filter.strategy import BandpassFilter
from strategies.combo_2_20_ema_bandpass_filter.strategy import combined_signal
from strategies.combo_2_20_ema_bandpass_filter.strategy import ema_position


class EmaPositionTest(unittest.TestCase):
    def test_returns_long_when_selected_range_is_below_previous_close(self) -> None:
        result = ema_position(
            high=101.0,
            previous_high=100.0,
            low=98.0,
            previous_low=99.0,
            previous_close=102.0,
            ema=100.0,
            previous_position=-1,
        )
        self.assertEqual(result, 1)

    def test_returns_short_when_selected_range_is_above_previous_close(self) -> None:
        result = ema_position(
            high=104.0,
            previous_high=103.0,
            low=102.0,
            previous_low=101.0,
            previous_close=100.0,
            ema=100.0,
            previous_position=1,
        )
        self.assertEqual(result, -1)

    def test_preserves_previous_direction_on_equality(self) -> None:
        result = ema_position(
            high=103.0,
            previous_high=102.0,
            low=100.0,
            previous_low=101.0,
            previous_close=103.0,
            ema=101.0,
            previous_position=-1,
        )
        self.assertEqual(result, -1)


class BandpassFilterTest(unittest.TestCase):
    def test_matches_first_representable_recursive_update(self) -> None:
        indicator = BandpassFilter(20, 0.5, 5.0, -5.0)
        indicator.update_raw(100.0)
        indicator.update_raw(102.0)
        indicator.update_raw(110.0)

        gamma = 1.0 / math.cos(3.14 * (720.0 * 0.5 / 20.0) / 180.0)
        alpha = gamma - math.sqrt(gamma * gamma - 1.0)
        expected = 0.5 * (1.0 - alpha) * 10.0
        self.assertAlmostEqual(indicator.value, expected)
        self.assertEqual(indicator.position, 0)

    def test_zone_direction_persists_between_thresholds(self) -> None:
        indicator = BandpassFilter(20, 0.5, 0.1, -0.1)
        indicator.update_raw(100.0)
        indicator.update_raw(100.0)
        indicator.update_raw(110.0)
        self.assertEqual(indicator.position, 1)

        indicator.sell_zone = 1000.0
        indicator.buy_zone = -1000.0
        indicator.update_raw(110.0)
        self.assertEqual(indicator.position, 1)


class CombinedSignalTest(unittest.TestCase):
    def test_requires_matching_component_directions(self) -> None:
        self.assertEqual(combined_signal(1, 1, False), 1)
        self.assertEqual(combined_signal(-1, -1, False), -1)
        self.assertEqual(combined_signal(1, -1, False), 0)

    def test_reverses_only_the_combined_nonzero_signal(self) -> None:
        self.assertEqual(combined_signal(1, 1, True), -1)
        self.assertEqual(combined_signal(-1, -1, True), 1)
        self.assertEqual(combined_signal(0, 0, True), 0)


class ManagedBehaviorTest(unittest.TestCase):
    def _strategy(self):
        return ComboEmaBandpass(ComboEmaBandpassConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.0165855,
        ))

    def test_first_order_and_second_order_cap(self):
        strategy=self._strategy()
        strategy.instrument=SimpleNamespace(
            multiplier=1.0, min_quantity=Quantity.from_str("0.001"), min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        with patch("strategies.combo_2_20_ema_bandpass_filter.strategy.sizing_snapshot", return_value=(100000,0,0)):
            self.assertEqual(strategy._qty(1658.55).as_double(),1.0)
        for gross,reserved in ((99000,0),(0,99000)):
            with patch("strategies.combo_2_20_ema_bandpass_filter.strategy.sizing_snapshot",return_value=(100000,gross,reserved)), \
                 patch("strategies.combo_2_20_ema_bandpass_filter.strategy.emit_order_sizing_rejection") as rejected:
                self.assertIsNone(strategy._qty(1658.55))
            self.assertEqual(rejected.call_args.kwargs['error'].code.value,'ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED')

    def test_async_reversal_cancel_close_and_flat_entry(self):
        strategy=self._strategy(); strategy.instrument=object()
        stale=SimpleNamespace(is_reduce_only=False,is_pending_cancel=False,side=OrderSide.SELL)
        state={'short':True,'orders':[stale]}
        cache=SimpleNamespace(orders_open=lambda **_:state['orders'],orders_inflight=lambda **_:[])
        portfolio=SimpleNamespace(is_net_long=lambda _:False,is_net_short=lambda _:state['short'])
        with patch.object(type(strategy),'cache',new_callable=PropertyMock,return_value=cache), \
             patch.object(type(strategy),'portfolio',new_callable=PropertyMock,return_value=portfolio), \
             patch.object(strategy,'cancel_order') as cancel, \
             patch.object(strategy,'close_all_positions') as close, \
             patch.object(strategy,'_enter',return_value=True) as enter:
            strategy._apply_signal(1,1658.55)
            cancel.assert_called_once_with(stale); close.assert_not_called(); enter.assert_not_called()
            stale.is_pending_cancel=True
            strategy._apply_signal(1,1658.55)
            cancel.assert_called_once()
            state['orders']=[]
            strategy._apply_signal(1,1658.55)
            close.assert_called_once_with(strategy.config.instrument_id,reduce_only=True)
            strategy._apply_signal(1,1658.55)
            self.assertEqual(close.call_count,2)  # 旧仓仍在时撤拒后继续只平仓。
            enter.assert_not_called()
            state['short']=False
            strategy._apply_signal(1,1658.55)
            enter.assert_called_once_with(OrderSide.BUY,1658.55)

    def test_flat_signal_exit_and_sizing_rejection_wait_for_signal_change(self):
        strategy=self._strategy(); strategy.instrument=object()
        cache=SimpleNamespace(orders_open=lambda **_:[],orders_inflight=lambda **_:[])
        state={'long':True}
        portfolio=SimpleNamespace(is_net_long=lambda _:state['long'],is_net_short=lambda _:False)
        with patch.object(type(strategy),'cache',new_callable=PropertyMock,return_value=cache), \
             patch.object(type(strategy),'portfolio',new_callable=PropertyMock,return_value=portfolio), \
             patch.object(strategy,'close_all_positions') as close, \
             patch.object(strategy,'_enter',return_value=False) as enter:
            strategy._apply_signal(0,1658.55)
            close.assert_called_once_with(strategy.config.instrument_id,reduce_only=True)
            state['long']=False
            strategy._apply_signal(1,1658.55)
            self.assertEqual(strategy._rejected_signal,1)
            strategy._apply_signal(1,1658.55)
            enter.assert_called_once()

    def test_snapshot_fault_does_not_lock_persistent_signal(self):
        strategy=self._strategy()
        strategy.instrument=SimpleNamespace(
            multiplier=1.0,min_quantity=Quantity.from_str('0.001'),min_notional=None,
            make_qty=lambda raw,round_down:Quantity.from_str(f'{raw:.3f}'),
        )
        cache=SimpleNamespace(orders_open=lambda **_:[],orders_inflight=lambda **_:[])
        portfolio=SimpleNamespace(is_net_long=lambda _:False,is_net_short=lambda _:False)
        with patch.object(type(strategy),'cache',new_callable=PropertyMock,return_value=cache), \
             patch.object(type(strategy),'portfolio',new_callable=PropertyMock,return_value=portfolio), \
             patch.object(type(strategy),'order_factory',new_callable=PropertyMock) as factory, \
             patch.object(strategy,'submit_order') as submit, \
             patch('strategies.combo_2_20_ema_bandpass_filter.strategy.sizing_snapshot',side_effect=[RuntimeError('snapshot unavailable'),(100000,0,0)]) as snapshot:
            factory.return_value.market.return_value=object()
            strategy._apply_signal(1,1658.55)
            self.assertIsNone(strategy._rejected_signal)
            submit.assert_not_called()
            strategy._apply_signal(1,1658.55)
            submit.assert_called_once()
            self.assertEqual(snapshot.call_count,2)


if __name__ == "__main__":
    unittest.main()
