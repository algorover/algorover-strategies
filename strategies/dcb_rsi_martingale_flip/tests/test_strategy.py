import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dcb_rsi_martingale_flip import DcbRsiMartingaleFlip, DcbRsiMartingaleFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DcbRsiMartingaleFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
        )
        DcbRsiMartingaleFlip(config)

    def test_advance_path(self):
        config = DcbRsiMartingaleFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            dist_avg_length=5,
            rsi_period=3,
        )
        strategy = DcbRsiMartingaleFlip(config)
        bar_type = config.bar_type
        price = 100.0
        for i in range(20):
            drift = 0.4 if i % 2 == 0 else -0.3
            price += drift
            open_ = price - drift
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{open_:.2f}"),
                high=Price.from_str(f"{max(open_, price) + 0.2:.2f}"),
                low=Price.from_str(f"{min(open_, price) - 0.2:.2f}"),
                close=Price.from_str(f"{price:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            long_sig, short_sig = strategy._advance(bar, trade=True)
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_delayed_close_does_not_double_martingale_twice():
    from strategies.dcb_rsi_martingale_flip import DcbRsiMartingaleFlip
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    strategy=SimpleNamespace(instrument=object(),signal_bar_type='bar',config=SimpleNamespace(instrument_id='id',use_martingale=True,max_martingale_mult=8,max_hold_bars=480),
        portfolio=SimpleNamespace(is_net_long=lambda _:True,is_net_short=lambda _:False),
        _advance=lambda *a,**kw:(False,False),_avg_entry_price=lambda:110,
        _martingale_mult=1,_last_profit=0,_exit_pending=False,_held_bars=0,
        cancel_all_orders=Mock(),close_all_positions=Mock(),_has_pending=lambda:True)
    bar=SimpleNamespace(bar_type='bar',open=scalar(99),close=scalar(100))
    DcbRsiMartingaleFlip.on_bar(strategy,bar)
    assert strategy._martingale_mult==2 and strategy._exit_pending
    DcbRsiMartingaleFlip.on_bar(strategy,bar)
    assert strategy._martingale_mult==2
    assert strategy.close_all_positions.call_count==2


def test_timeout_without_favorable_color():
    from strategies.dcb_rsi_martingale_flip import DcbRsiMartingaleFlip
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    strategy=SimpleNamespace(instrument=object(),signal_bar_type='bar',config=SimpleNamespace(instrument_id='id',max_hold_bars=480),
        portfolio=SimpleNamespace(is_net_long=lambda _:True,is_net_short=lambda _:False),
        _advance=lambda *a,**kw:(False,False),_exit_pending=False,_held_bars=479,
        cancel_all_orders=Mock(),close_all_positions=Mock())
    DcbRsiMartingaleFlip.on_bar(strategy,SimpleNamespace(bar_type='bar',open=scalar(100),close=scalar(90)))
    assert strategy._exit_pending
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)


def test_max_martingale_is_included_in_sizing():
    from unittest.mock import patch
    from strategies.dcb_rsi_martingale_flip import strategy as module
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',initial_capital=100000,leverage=1,
        order_fraction=.3,max_equivalent_leverage=4.8,max_total_exposure_fraction=4.8,use_martingale=True),
        _martingale_mult=8,portfolio=object(),cache=object(),instrument=SimpleNamespace(multiplier=1,
            min_quantity=None,min_notional=None,make_qty=lambda v,round_down:v))
    with patch.object(module,'account_exposure_snapshot',return_value=SimpleNamespace(current_equity=100000,current_gross_exposure=250000,reserved_open_order_exposure=0)):
        assert module.DcbRsiMartingaleFlip._qty(strategy,100) is None
