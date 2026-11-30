import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.darvas_box_breakout_rr5_long import DarvasBoxBreakoutRr5Long, DarvasBoxBreakoutRr5LongConfig


def _bar(close: float, high: float, low: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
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
    def test_config_constructs(self) -> None:
        config = DarvasBoxBreakoutRr5LongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DarvasBoxBreakoutRr5Long(config)
        self.assertEqual(strategy.config.reward_risk_multiple, 5.0)

    def test_advance_numeric_path(self) -> None:
        config = DarvasBoxBreakoutRr5LongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            box_length=5,
        )
        strategy = DarvasBoxBreakoutRr5Long(config)
        close = 100.0
        for index in range(20):
            close += 1.0
            strategy._advance(_bar(close, close + 2, close - 2, index), trade=False)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


@pytest.mark.parametrize('target', [True, False])
def test_exit_retains_levels_and_never_reopens(target):
    from strategies.darvas_box_breakout_rr5_long import DarvasBoxBreakoutRr5Long
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    strategy=SimpleNamespace(instrument=object(),signal_bar_type='bar',config=SimpleNamespace(instrument_id='id'),
        portfolio=SimpleNamespace(is_net_long=lambda _:True),_stop_price=95,_take_profit_price=125,
        _exit_pending=False,_advance=Mock(return_value=True),_has_pending=lambda:True,
        cancel_all_orders=Mock(),close_all_positions=Mock())
    strategy._bracket_hit=lambda **kw:DarvasBoxBreakoutRr5Long._bracket_hit(strategy,**kw)
    bar=SimpleNamespace(bar_type='bar',high=scalar(126 if target else 101),low=scalar(99 if target else 94))
    DarvasBoxBreakoutRr5Long.on_bar(strategy,bar)
    assert strategy._exit_pending and strategy._stop_price==95 and strategy._take_profit_price==125
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._advance.assert_called_once_with(bar,trade=True)
