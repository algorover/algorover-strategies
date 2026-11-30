import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dema_open_turn_flip import DemaOpenTurnFlip, DemaOpenTurnFlipConfig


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
        config = DemaOpenTurnFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = DemaOpenTurnFlip(config)
        self.assertEqual(strategy.config.ma_period, 14)

    def test_advance_synthetic_bars(self) -> None:
        config = DemaOpenTurnFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = DemaOpenTurnFlip(config)
        for i in range(50):
            strategy._advance(_bar(100.0 + i, i, open_=98.0 + i * 0.8), trade=True)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_holding_limit_closes_without_cross_despite_pending():
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=84),
        signal_bar_type='bar',instrument=object(),_advance=Mock(return_value=(False,False)),_held_bars=83,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_enter=Mock())
    strategy._holding_limit_reached=lambda:DemaOpenTurnFlip._holding_limit_reached(strategy)
    bar=SimpleNamespace(bar_type='bar')
    DemaOpenTurnFlip.on_bar(strategy,bar)
    strategy._advance.assert_called_once_with(bar,trade=True)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._enter.assert_not_called()
