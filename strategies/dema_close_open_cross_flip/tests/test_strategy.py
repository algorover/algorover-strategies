import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dema_close_open_cross_flip import DemaCloseOpenCrossFlip, DemaCloseOpenCrossFlipConfig


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DemaCloseOpenCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ma_period=3,
        )
        self.strategy = DemaCloseOpenCrossFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.ma_period, 3)

    def test_advance_numeric_path(self) -> None:
        bar_type = self.config.bar_type
        close = 70000.0
        for index in range(20):
            close += 200.0 if index % 2 == 0 else -100.0
            open_price = close - 50.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{open_price:.2f}"),
                high=Price.from_str(f"{close + 100:.2f}"),
                low=Price.from_str(f"{close - 100:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=index,
                ts_init=index,
            )
            long_sig, short_sig = self.strategy._advance(bar, trade=True)
            if index < 4:
                self.assertFalse(long_sig)
                self.assertFalse(short_sig)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_holding_limit_closes_without_cross_despite_pending():
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=30),
        signal_bar_type='bar',instrument=object(),_advance=Mock(return_value=(False,False)),_held_bars=29,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_enter=Mock())
    strategy._holding_limit_reached=lambda:DemaCloseOpenCrossFlip._holding_limit_reached(strategy)
    bar=SimpleNamespace(bar_type='bar')
    DemaCloseOpenCrossFlip.on_bar(strategy,bar)
    strategy._advance.assert_called_once_with(bar,trade=True)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._enter.assert_not_called()
