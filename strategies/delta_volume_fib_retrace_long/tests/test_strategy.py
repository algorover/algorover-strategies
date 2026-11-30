import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.delta_volume_fib_retrace_long import DeltaVolumeFibRetraceLong, DeltaVolumeFibRetraceLongConfig


def _bar(bar_type: BarType, open_px: float, close: float, ts: int) -> Bar:
    high = max(open_px, close) + 5.0
    low = min(open_px, close) - 5.0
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
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = DeltaVolumeFibRetraceLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            delta_period=5,
            fib_lookback=5,
        )
        self.strategy = DeltaVolumeFibRetraceLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.fib_entry_ratio, 0.786)

    def test_advance_numeric_path(self) -> None:
        close = 60000.0
        for index in range(10):
            close += 200.0
            result = self.strategy._advance(
                _bar(self.bar_type, close - 50.0, close, index),
                trade=False,
            )
            if index >= 4:
                self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_holding_limit_closes_despite_pending_before_signal_work():
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=30),
        signal_bar_type='bar',instrument=object(),_advance=Mock(),_held_bars=29,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_enter=Mock())
    strategy._holding_limit_reached=lambda:DeltaVolumeFibRetraceLong._holding_limit_reached(strategy)
    DeltaVolumeFibRetraceLong.on_bar(strategy,SimpleNamespace(bar_type='bar'))
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._advance.assert_not_called()
    strategy._enter.assert_not_called()
