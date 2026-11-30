import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.daily_macd_rsi_stoch_flip import DailyMacdRsiStochFlip, DailyMacdRsiStochFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DailyMacdRsiStochFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DailyMacdRsiStochFlip(config)
        self.assertEqual(strategy.config.macd_signal_threshold, -2.0)


if __name__ == "__main__":
    unittest.main()

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock
import pytest


def scalar(value):
    return SimpleNamespace(as_double=lambda: value)


@pytest.mark.parametrize('long', [True, False])
@pytest.mark.parametrize('pending', [True, False])
def test_stop_keeps_exit_latched_and_never_reopens(long, pending):
    strategy = SimpleNamespace(
        signal_bar_type='bar', instrument=object(), config=SimpleNamespace(instrument_id='id'),
        portfolio=SimpleNamespace(is_net_long=lambda _: long, is_net_short=lambda _: not long),
        _stop_price=95 if long else 105, _exit_pending=False,
        _advance=Mock(return_value=(True, True)), _has_pending=lambda: pending,
        close_all_positions=Mock(), _enter=Mock(),
    )
    bar = SimpleNamespace(bar_type='bar', close=scalar(100), low=scalar(90), high=scalar(110))
    DailyMacdRsiStochFlip.on_bar(strategy, bar)
    assert strategy._exit_pending
    assert strategy._stop_price == (95 if long else 105)
    strategy._enter.assert_not_called()
    if pending:
        strategy.close_all_positions.assert_not_called()
    else:
        strategy.close_all_positions.assert_called_once_with('id', reduce_only=True)
    strategy.close_all_positions.reset_mock()
    strategy._has_pending = lambda: False
    strategy._advance.return_value = (False, False)
    bar.low, bar.high = scalar(99), scalar(101)
    DailyMacdRsiStochFlip.on_bar(strategy, bar)
    strategy.close_all_positions.assert_called_once_with('id', reduce_only=True)


def test_rsi_threshold_uses_percent_units():
    indicator = lambda value: SimpleNamespace(value=value, initialized=True, update_raw=lambda _: None)
    strategy = SimpleNamespace(
        config=SimpleNamespace(stoch_rsi_length=3, stoch_rsi_smooth=1,
            macd_signal_threshold=-2, rsi_threshold=30, stoch_sell_threshold=57, dma_signal_threshold=-1),
        _prev_delta=0, _prev_rs=20, _prev_threshold=0,
        _macd_fast=indicator(100), _macd_slow=indicator(100), _macd_signal=indicator(0),
        _rsi=indicator(.4), _rsi_hist=deque([0, 100], maxlen=3),
        _stoch_k_hist=deque(maxlen=1), _norm=indicator(100),
    )
    bar = SimpleNamespace(close=scalar(100), open=scalar(100), low=scalar(99), high=scalar(101))
    assert DailyMacdRsiStochFlip._advance(strategy, bar, trade=True) == (True, False)
    assert strategy._prev_rs == 40


def test_smoothing_window_above_four_can_initialize():
    config = DailyMacdRsiStochFlipConfig(
        instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'),
        bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'),
        stoch_rsi_smooth=6, rsi_length=2, stoch_rsi_length=2,
        macd_fast=2, macd_slow=3, macd_signal=2, norm_sma_length=2,
    )
    strategy = DailyMacdRsiStochFlip(config)
    result = None
    for i in range(30):
        bar = SimpleNamespace(close=scalar(100+i), open=scalar(100+i), low=scalar(99+i), high=scalar(101+i))
        result = strategy._advance(bar, trade=True)
    assert result is not None
    assert len(strategy._stoch_k_hist) == 6
