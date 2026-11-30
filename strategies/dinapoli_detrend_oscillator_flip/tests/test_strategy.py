import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dinapoli_detrend_oscillator_flip import (
    DinapoliDetrendOscillatorFlip,
    DinapoliDetrendOscillatorFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
        self.config = DinapoliDetrendOscillatorFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            length=5,
        )
        self.strategy = DinapoliDetrendOscillatorFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertTrue(self.config.trade_reverse)

    def test_advance_numeric_path(self) -> None:
        close = 100.0
        for index in range(20):
            close += 1.0
            self.strategy._advance(close, trade=False)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_holding_exit_precedes_unchanged_stance_and_pending():
    obj=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=84),
        signal_bar_type='bar',instrument=object(),_advance=lambda *a,**k:1,_desired=1,_held_bars=83,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_rebalance=Mock())
    obj._holding_limit_reached=lambda:DinapoliDetrendOscillatorFlip._holding_limit_reached(obj)
    DinapoliDetrendOscillatorFlip.on_bar(obj,SimpleNamespace(bar_type='bar',close=SimpleNamespace(as_double=lambda:100)))
    obj.close_all_positions.assert_called_once_with('id',reduce_only=True)
    obj._rebalance.assert_not_called()
    assert obj._desired==1
