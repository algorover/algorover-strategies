import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.diff_sum_wma_reversal_long import DiffSumWmaReversalLong, DiffSumWmaReversalLongConfig
from strategies.diff_sum_wma_reversal_long.strategy import wma_value


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DiffSumWmaReversalLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DiffSumWmaReversalLong(config)
        self.assertEqual(strategy.config.sum_length, 5)

    def test_wma_value(self):
        values = (1.0, 2.0, 3.0)
        self.assertAlmostEqual(wma_value(values, 3), (1 * 1 + 2 * 2 + 3 * 3) / 6)

    def test_advance_smoke(self):
        config = DiffSumWmaReversalLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            sum_length=5,
            signal_wma_length=3,
        )
        strategy = DiffSumWmaReversalLong(config)
        bar_type = config.bar_type
        px = 40000.0
        for i in range(20):
            px += (-1.0) ** i * 50.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{px:.1f}"),
                high=Price.from_str(f"{px + 10:.1f}"),
                low=Price.from_str(f"{px - 10:.1f}"),
                close=Price.from_str(f"{px:.1f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_bracket_exit_stays_latched_before_pending_and_reentry():
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    obj=SimpleNamespace(config=SimpleNamespace(instrument_id='id',take_profit_pct=.095,stop_loss_pct=.095),
        signal_bar_type='bar',instrument=object(),_advance=lambda *a,**k:(True,False),
        portfolio=SimpleNamespace(is_net_long=lambda _:True),_entry_price=100,_exit_pending=False,
        cancel_all_orders=Mock(),close_all_positions=Mock(),_has_pending=lambda:True,_enter=Mock())
    bar=SimpleNamespace(bar_type='bar',high=scalar(105),low=scalar(90),close=scalar(95))
    DiffSumWmaReversalLong.on_bar(obj,bar)
    bar.low=scalar(99)
    DiffSumWmaReversalLong.on_bar(obj,bar)
    assert obj._exit_pending and obj._entry_price==100 and obj.close_all_positions.call_count==2
    obj._enter.assert_not_called()


def test_nonpositive_stop_price_configuration_rejected():
    config=DiffSumWmaReversalLongConfig(
        instrument_id=InstrumentId.from_str('ETHUSDT-PERP.BINANCE'),
        bar_type=BarType.from_str('ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL'),stop_loss_pct=1.0)
    with __import__('pytest').raises(ValueError,match='stop_loss_pct'):
        DiffSumWmaReversalLong(config)
