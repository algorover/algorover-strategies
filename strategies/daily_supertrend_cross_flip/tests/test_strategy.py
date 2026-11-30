import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_supertrend_cross_flip import (
    DailySupertrendCrossFlip,
    DailySupertrendCrossFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailySupertrendCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DailySupertrendCrossFlip(config)
        self.assertEqual(strategy.config.atr_period, 10)

    def test_advance_synthetic_bars(self):
        config = DailySupertrendCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DailySupertrendCrossFlip(config)
        for i in range(25):
            strategy._advance(_bar(50000.0 + i * 10.0, i + 1), trade=False)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace, MethodType
from unittest.mock import Mock


def test_holding_exit_without_ready_signal_precedes_pending():
    strategy=SimpleNamespace(signal_bar_type='bar',instrument=object(),
        config=SimpleNamespace(instrument_id='id',max_hold_bars=30),
        portfolio=SimpleNamespace(is_flat=lambda _:False),_held_bars=29,
        _advance=Mock(return_value=None),_has_pending=lambda:True,
        cancel_all_orders=Mock(),close_all_positions=Mock())
    strategy._holding_limit_reached=MethodType(DailySupertrendCrossFlip._holding_limit_reached,strategy)
    bar=SimpleNamespace(bar_type='bar')
    DailySupertrendCrossFlip.on_bar(strategy,bar)
    strategy._advance.assert_called_once_with(bar,trade=True)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy.cancel_all_orders.assert_called_once_with('id')
