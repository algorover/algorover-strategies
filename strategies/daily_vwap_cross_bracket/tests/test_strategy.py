import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.daily_vwap_cross_bracket import DailyVwapCrossBracket, DailyVwapCrossBracketConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyVwapCrossBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DailyVwapCrossBracket(config)
        self.assertEqual(strategy.config.take_profit_pct, 0.3)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


@pytest.mark.parametrize('long', [True, False])
@pytest.mark.parametrize('target', [True, False])
def test_bracket_exit_precedes_pending_and_reentry(long, target):
    scalar = lambda v: SimpleNamespace(as_double=lambda: v)
    stop, tp = (95, 105) if long else (105, 95)
    high, low = ((106, 99) if long else (101, 94)) if target else ((101, 94) if long else (106, 99))
    strategy = SimpleNamespace(instrument=object(), signal_bar_type='bar', config=SimpleNamespace(instrument_id='id'),
        _prev_close=100, _prev_low=99, _prev_high=101, _prev_vwap=100,
        vwap=SimpleNamespace(value=100,initialized=True), _update_vwap=Mock(), _stop_price=stop, _take_profit_price=tp, _exit_pending=False,
        portfolio=SimpleNamespace(is_net_long=lambda _: long,is_net_short=lambda _: not long),
        _stash_bar=Mock(), _has_pending=lambda: True, _enter=Mock(),
        cancel_all_orders=Mock(),close_all_positions=Mock())
    bar=SimpleNamespace(bar_type='bar',high=scalar(high),low=scalar(low),close=scalar(100))
    DailyVwapCrossBracket.on_bar(strategy,bar)
    assert strategy._exit_pending and strategy._stop_price == stop and strategy._take_profit_price == tp
    strategy._stash_bar.assert_called_once_with(bar)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._enter.assert_not_called()
