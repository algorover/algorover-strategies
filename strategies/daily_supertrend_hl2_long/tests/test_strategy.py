import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_supertrend_hl2_long import DailySupertrendHl2Long, DailySupertrendHl2LongConfig


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = DailySupertrendHl2LongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
        )
        self.strategy = DailySupertrendHl2Long(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.atr_multiplier, 3.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += 1200.0 if index % 2 else -600.0
            bar = _bar(
                self.bar_type,
                high=close + 800.0,
                low=close - 800.0,
                close=close,
                ts=index,
            )
            self.strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace, MethodType
from unittest.mock import Mock


def test_holding_exit_precedes_missing_signal_and_pending():
    strategy=SimpleNamespace(signal_bar_type='bar',instrument=object(),
        config=SimpleNamespace(instrument_id='id',max_hold_bars=30),
        portfolio=SimpleNamespace(is_flat=lambda _:False),_held_bars=29,
        _advance=Mock(return_value=None),_has_pending=lambda:True,
        cancel_all_orders=Mock(),close_all_positions=Mock())
    strategy._holding_limit_reached=MethodType(DailySupertrendHl2Long._holding_limit_reached,strategy)
    bar=SimpleNamespace(bar_type='bar')
    DailySupertrendHl2Long.on_bar(strategy,bar)
    strategy._advance.assert_called_once_with(bar,trade=True)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy.cancel_all_orders.assert_called_once_with('id')
