import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_pivot_pp_breakout_long import (
    DailyPivotPpBreakoutLong,
    DailyPivotPpBreakoutLongConfig,
)


def _bar(bar_type: BarType, open_px: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hour_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.day_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = DailyPivotPpBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.hour_type,
        )
        self.strategy = DailyPivotPpBreakoutLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.trade_level, "PP")
        self.assertEqual(self.config.max_loss_factor, 0.5)

    def test_advance_numeric_path(self) -> None:
        day_ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        self.strategy._on_daily(_bar(self.day_type, 100.0, 110.0, 90.0, 105.0, day_ts))
        self.strategy._on_daily(_bar(self.day_type, 105.0, 115.0, 95.0, 110.0, day_ts + 1))
        hour_ts = int(datetime(2026, 1, 3, 6, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        for offset in range(5):
            self.strategy._advance(
                _bar(self.hour_type, 100.0 + offset, 112.0, 99.0, 108.0 + offset, hour_ts + offset),
                trade=False,
            )


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
from datetime import datetime, timezone
import pytest
from nautilus_trader.model.enums import OrderSide


@pytest.mark.parametrize('long', [True, False])
@pytest.mark.parametrize('session_end', [True, False])
def test_stop_and_session_exit_precede_pending(long, session_end):
    scalar = lambda v: SimpleNamespace(as_double=lambda: v)
    strategy = SimpleNamespace(config=SimpleNamespace(instrument_id='id', session_close_hour_utc=10),
        portfolio=SimpleNamespace(is_net_long=lambda _: long, is_net_short=lambda _: not long),
        _trade_level=lambda: None, _stop_price=95 if long else 105, _exit_pending=False,
        _has_pending=lambda: True, cancel_all_orders=Mock(), close_all_positions=Mock(), _enter=Mock())
    hour = 11 if session_end else 7
    bar = SimpleNamespace(open=scalar(100), close=scalar(100),
        high=scalar(101 if session_end else 110), low=scalar(99 if session_end else 90),
        ts_event=int(datetime(2026,1,1,hour,tzinfo=timezone.utc).timestamp()*1e9))
    DailyPivotPpBreakoutLong._advance(strategy, bar, trade=True)
    assert strategy._exit_pending
    assert strategy._stop_price == (95 if long else 105)
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.close_all_positions.assert_called_once_with('id', reduce_only=True)
    strategy._enter.assert_not_called()


def test_rejected_sizing_does_not_set_protection():
    strategy = SimpleNamespace(_prev_day_close=100, config=SimpleNamespace(max_loss_factor=.5),
        _qty=Mock(return_value=None), _stop_price=0, submit_order=Mock())
    DailyPivotPpBreakoutLong._enter(strategy, OrderSide.BUY, 100)
    assert strategy._stop_price == 0
    strategy.submit_order.assert_not_called()
    strategy._qty.reset_mock()
    DailyPivotPpBreakoutLong._enter(strategy, OrderSide.BUY, 40)
    strategy._qty.assert_not_called()
