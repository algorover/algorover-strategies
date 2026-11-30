import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dema_open_close_hull_stance_flip import (
    DemaOpenCloseHullStanceFlip,
    DemaOpenCloseHullStanceFlipConfig,
)


def _bar(close: float, ts: int, *, open_price: float | None = None) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
    op = open_price if open_price is not None else close - 1.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{op:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DemaOpenCloseHullStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = DemaOpenCloseHullStanceFlip(config)
        self.assertEqual(strategy.config.dema_length, 4)

    def test_advance_synthetic_bars(self) -> None:
        config = DemaOpenCloseHullStanceFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = DemaOpenCloseHullStanceFlip(config)
        price = 50000.0
        for i in range(20):
            price += 30.0
            long_sig, short_sig = strategy._advance(_bar(price, i + 1), trade=False)
            self.assertFalse(long_sig)
            self.assertFalse(short_sig)
        long_sig, short_sig = strategy._advance(_bar(price + 10.0, 25), trade=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_holding_limit_closes_without_cross_despite_pending():
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=42),
        signal_bar_type='bar',instrument=object(),_advance=Mock(return_value=(False,False)),_held_bars=41,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_enter=Mock())
    strategy._holding_limit_reached=lambda:DemaOpenCloseHullStanceFlip._holding_limit_reached(strategy)
    bar=SimpleNamespace(bar_type='bar')
    DemaOpenCloseHullStanceFlip.on_bar(strategy,bar)
    strategy._advance.assert_called_once_with(bar,trade=True)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._enter.assert_not_called()
