import unittest
from unittest.mock import MagicMock

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.delayed_rsi_atr_bracket_flip import (
    DelayedRsiAtrBracketFlip,
    DelayedRsiAtrBracketFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 5:.2f}"),
        low=Price.from_str(f"{close - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DelayedRsiAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DelayedRsiAtrBracketFlip(config)
        self.assertEqual(strategy.config.rsi_length, 21)
        self.assertTrue(strategy.config.reverse_trades)
        self.assertEqual(strategy.config.entry_delay, 15)

    def test_advance_synthetic_bars(self) -> None:
        config = DelayedRsiAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DelayedRsiAtrBracketFlip(config)
        for i in range(50):
            strategy._advance(_bar(100.0 + i, i + 1))

    def test_rsi_cross_50_is_cross_over_only(self) -> None:
        config = DelayedRsiAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DelayedRsiAtrBracketFlip(config)
        strategy._rsi = MagicMock()
        strategy._rsi.initialized = True
        strategy._atr = MagicMock()
        strategy._atr.initialized = True
        strategy._atr.value = 1.0
        strategy._rsi_value = 49.0
        strategy._rsi.value = 0.51
        cross_up = strategy._advance(_bar(105.0, 50))
        self.assertIsNotNone(cross_up)
        assert cross_up is not None
        self.assertTrue(cross_up["rsi_cross_50"])
        strategy._rsi_value = 55.0
        strategy._rsi.value = 0.49
        cross_down = strategy._advance(_bar(104.0, 51))
        self.assertIsNotNone(cross_down)
        assert cross_down is not None
        self.assertFalse(cross_down["rsi_cross_50"])


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from nautilus_trader.model.enums import OrderSide


def _handler(long=True, state=None, stop_enabled=True):
    scalar = lambda v: SimpleNamespace(as_double=lambda: v)
    obj = SimpleNamespace(instrument=object(), signal_bar_type='bar',
        config=SimpleNamespace(instrument_id='id', use_stop_loss=stop_enabled,
            use_trailing_stop=False, use_strategy_close=False, max_hold_bars=30,
            reverse_trades=True,direction=0,allow_direct_reverse=True),
        portfolio=SimpleNamespace(is_net_long=lambda _:long,is_net_short=lambda _:not long),
        _advance=lambda _:state, _held_bars=0, _exit_pending=False, _reverse_side=None,
        _stop_price=95 if long else 105, _take_profit_price=110 if long else 90,
        _has_pending=lambda:True, cancel_all_orders=Mock(),close_all_positions=Mock(),
        _clear_bracket=Mock(),_enter=Mock(return_value=True))
    bar=SimpleNamespace(bar_type='bar',high=scalar(106),low=scalar(94))
    return obj,bar


@pytest.mark.parametrize('long',[True,False])
def test_exit_retries_before_pending_without_ready_rsi(long):
    obj,bar=_handler(long)
    DelayedRsiAtrBracketFlip.on_bar(obj,bar)
    assert obj._exit_pending
    old_stop=obj._stop_price
    bar.high.as_double=lambda:101
    bar.low.as_double=lambda:99
    DelayedRsiAtrBracketFlip.on_bar(obj,bar)
    assert obj.close_all_positions.call_count==2
    assert obj._stop_price==old_stop
    obj._clear_bracket.assert_not_called()
    obj._enter.assert_not_called()


def test_stop_disabled_still_has_independent_holding_exit():
    obj,bar=_handler(stop_enabled=False)
    obj._held_bars=29
    DelayedRsiAtrBracketFlip.on_bar(obj,bar)
    obj.close_all_positions.assert_called_once_with('id',reduce_only=True)


def test_direct_reverse_waits_for_actual_flat_then_reprices():
    state={'buy':True,'sell':False,'rsi_cross_50':False,'close':100}
    obj,bar=_handler(state=state,stop_enabled=False)
    obj._has_pending=lambda:False
    DelayedRsiAtrBracketFlip.on_bar(obj,bar)
    assert obj._reverse_side==OrderSide.SELL and obj._exit_pending
    obj._enter.assert_not_called()
    obj.portfolio.is_net_long=lambda _:False
    state.update(buy=False,close=102)
    DelayedRsiAtrBracketFlip.on_bar(obj,bar)
    obj._enter.assert_called_once_with(OrderSide.SELL,state)
    assert obj._reverse_side is None


def test_quantity_rejection_does_not_arm_bracket():
    obj=SimpleNamespace(_qty=lambda _:None,_arm_bracket=Mock(),submit_order=Mock())
    assert not DelayedRsiAtrBracketFlip._enter(obj,OrderSide.BUY,{'close':100})
    obj._arm_bracket.assert_not_called()
    obj.submit_order.assert_not_called()


@pytest.mark.parametrize('long',[True,False])
@pytest.mark.parametrize('atr',[0,1,100])
def test_atr_bracket_requires_valid_protective_prices(long,atr):
    obj=SimpleNamespace(config=SimpleNamespace(use_stop_loss=True,stop_type='ATR Stop',
        take_profit_rr=2,atr_multiple=3), _atr=SimpleNamespace(initialized=True,value=atr),
        _clear_bracket=Mock())
    ok=DelayedRsiAtrBracketFlip._arm_bracket(obj,{'close':100,'ohlc4':100,'high':105,'low':95},long=long)
    assert ok==(atr==1)
    if ok:
        assert obj._stop_price==(97 if long else 103)
        assert obj._take_profit_price==(106 if long else 94)
