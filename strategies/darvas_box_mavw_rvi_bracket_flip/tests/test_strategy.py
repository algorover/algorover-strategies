import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.darvas_box_mavw_rvi_bracket_flip import DarvasBoxMavwRviBracketFlip, DarvasBoxMavwRviBracketFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, spread: float = 1.0) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DarvasBoxMavwRviBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DarvasBoxMavwRviBracketFlip(config)
        self.assertEqual(strategy.config.order_fraction, 0.30)

    def test_advance_warmup_path(self):
        config = DarvasBoxMavwRviBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DarvasBoxMavwRviBracketFlip(config)
        for index in range(1, 120):
            strategy._advance(_make_bar(100.0 + index * 0.05, index=index), trade=False)
        result = strategy._advance(_make_bar(110.0, index=9999), trade=True)
        self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


@pytest.mark.parametrize('long', [True,False])
@pytest.mark.parametrize('rvi', [True,False])
def test_exit_preserves_protection_and_precedes_pending(long,rvi):
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    strategy=SimpleNamespace(instrument=object(),signal_bar_type='bar',config=SimpleNamespace(instrument_id='id'),
        portfolio=SimpleNamespace(is_net_long=lambda _:long,is_net_short=lambda _:not long),
        _stop_price=95 if long else 105,_entry_price=100,_exit_pending=False,
        _advance=Mock(return_value=(True,True,rvi and long,rvi and not long)),
        _has_pending=lambda:True,cancel_all_orders=Mock(),close_all_positions=Mock())
    bar=SimpleNamespace(bar_type='bar',low=scalar(99 if rvi else 90),high=scalar(101 if rvi else 110))
    DarvasBoxMavwRviBracketFlip.on_bar(strategy,bar)
    assert strategy._exit_pending and strategy._entry_price==100
    assert strategy._stop_price==(95 if long else 105)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
