import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_pivot_sr_flip import DailyPivotSrFlip, DailyPivotSrFlipConfig


def _bar(close: float, high: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{close - 1:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyPivotSrFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DailyPivotSrFlip(config)
        self.assertEqual(strategy.config.pivot_left, 7)

    def test_daily_pivot_tracker_warms(self):
        config = DailyPivotSrFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            pivot_left=2,
            pivot_right=2,
        )
        strategy = DailyPivotSrFlip(config)
        import math

        for i in range(30):
            close = 100.0 + 10.0 * math.sin(i / 2.0)
            strategy._pivots.update(close)
        for i in range(10):
            close = 100.0 + 10.0 * math.sin(i / 2.0)
            strategy._on_signal_bar(_bar(close, close + 1.0, i + 1), trade=False)
        self.assertTrue(
            strategy._pivots.support is not None or strategy._pivots.resistance is not None
        )


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace, MethodType
from unittest.mock import Mock


def test_holding_exit_before_missing_pivots_and_pending():
    strategy = SimpleNamespace(config=SimpleNamespace(instrument_id='id', max_hold_bars=168),
        portfolio=SimpleNamespace(is_flat=lambda _: False), _held_bars=167,
        _pivots=SimpleNamespace(support=None, resistance=None), _prev_high=None,
        _has_pending=lambda: True, cancel_all_orders=Mock(), close_all_positions=Mock())
    strategy._holding_limit_reached = MethodType(DailyPivotSrFlip._holding_limit_reached, strategy)
    bar = SimpleNamespace(high=SimpleNamespace(as_double=lambda: 101), close=SimpleNamespace(as_double=lambda: 100))
    DailyPivotSrFlip._on_signal_bar(strategy, bar, trade=True)
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.close_all_positions.assert_called_once_with('id', reduce_only=True)
    assert strategy._prev_high == 101


def test_overlapping_conditions_preserve_long_then_short():
    from nautilus_trader.model.enums import OrderSide
    strategy = SimpleNamespace(config=SimpleNamespace(instrument_id='id'),
        portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
        _pivots=SimpleNamespace(support=110, resistance=90), _prev_high=105,
        _has_pending=lambda: False, _holding_limit_reached=lambda: False,
        close_all_positions=Mock(), _enter=Mock())
    bar = SimpleNamespace(high=SimpleNamespace(as_double=lambda: 102), close=SimpleNamespace(as_double=lambda: 100))
    DailyPivotSrFlip._on_signal_bar(strategy, bar, trade=True)
    assert [c.args for c in strategy._enter.call_args_list] == [(OrderSide.BUY,100),(OrderSide.SELL,100)]
    strategy.close_all_positions.assert_called_once_with('id', reduce_only=True)
