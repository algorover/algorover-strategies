import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dema_oc_cross_trail_flip import DemaOcCrossTrailFlip, DemaOcCrossTrailFlipConfig


def _bar(close: float, ts: int, *, open_: float | None = None) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    open_px = close if open_ is None else open_
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{max(open_px, close) + 5:.2f}"),
        low=Price.from_str(f"{min(open_px, close) - 5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DemaOcCrossTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = DemaOcCrossTrailFlip(config)
        self.assertEqual(strategy.config.ma_period, 14)
        self.assertAlmostEqual(strategy.config.trail_activation_pct, 0.5)

    def test_advance_synthetic_bars(self) -> None:
        config = DemaOcCrossTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = DemaOcCrossTrailFlip(config)
        for i in range(50):
            strategy._advance(_bar(100.0 + i, i, open_=99.0 + i * 0.5), trade=True)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


@pytest.mark.parametrize('long',[True,False])
def test_trailing_exit_remains_latched_until_actual_flat(long):
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',use_trailing_stop=True,max_hold_bars=84),
        signal_bar_type='bar',instrument=object(),_advance=lambda *a,**k:(True,False),
        portfolio=SimpleNamespace(is_net_long=lambda _:long,is_net_short=lambda _:not long),
        _trail_hit_long=Mock(return_value=True),_trail_hit_short=Mock(return_value=True),_exit_pending=False,
        _held_bars=0,_reverse_side=None,_entry_price=100,_reset_trail=Mock(),_has_pending=lambda:False,
        cancel_all_orders=Mock(),close_all_positions=Mock(),_enter=Mock())
    bar=SimpleNamespace(bar_type='bar',high=scalar(105),low=scalar(95),close=scalar(100))
    DemaOcCrossTrailFlip.on_bar(strategy,bar)
    strategy._trail_hit_long.return_value=False
    strategy._trail_hit_short.return_value=False
    DemaOcCrossTrailFlip.on_bar(strategy,bar)
    assert strategy._exit_pending and strategy.close_all_positions.call_count==2
    strategy._reset_trail.assert_not_called()
    strategy._enter.assert_not_called()
    strategy.portfolio.is_net_long=lambda _:False
    strategy.portfolio.is_net_short=lambda _:False
    DemaOcCrossTrailFlip.on_bar(strategy,bar)
    assert not strategy._exit_pending
    strategy._reset_trail.assert_called_once()
    strategy._enter.assert_not_called()


def test_unactivated_trail_has_holding_exit():
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',use_trailing_stop=True,max_hold_bars=84),
        signal_bar_type='bar',instrument=object(),_advance=lambda *a,**k:(False,False),
        portfolio=SimpleNamespace(is_net_long=lambda _:True,is_net_short=lambda _:False),
        _trail_hit_long=lambda *a:False,_held_bars=83,_exit_pending=False,
        _has_pending=lambda:True,cancel_all_orders=Mock(),close_all_positions=Mock(),_enter=Mock())
    bar=SimpleNamespace(bar_type='bar',high=scalar(99),low=scalar(90),close=scalar(95))
    DemaOcCrossTrailFlip.on_bar(strategy,bar)
    assert strategy._exit_pending
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._enter.assert_not_called()
