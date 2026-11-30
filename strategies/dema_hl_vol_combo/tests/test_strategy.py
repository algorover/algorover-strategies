import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dema_hl_vol_combo import DemaHlVolCombo, DemaHlVolComboConfig
from strategies.dema_hl_vol_combo.strategy import HlchTracker, reversal_position


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DemaHlVolComboConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DemaHlVolCombo(config)
        self.assertEqual(strategy.config.ema_length, 14)

    def test_hlch_tracker_returns_valid_stance(self) -> None:
        tracker = HlchTracker(barsback=2, sma_length=3, use_percent=False)
        for high, low, close in [(110.0, 100.0, 100.0), (108.0, 102.0, 105.0), (106.0, 104.0, 105.0), (105.0, 104.0, 105.0)]:
            pos = tracker.update(high=high, low=low, close=close)
        self.assertIn(pos, {-1, 0, 1})

    def test_reversal_position_is_available_inside_strategy_package(self) -> None:
        self.assertEqual(
            reversal_position(
                high=110.0,
                low=105.0,
                previous_high=108.0,
                previous_low=104.0,
                ema=100.0,
                previous_close=103.0,
                previous_position=0,
            ),
            -1,
        )


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


def test_holding_limit_precedes_unready_signal_and_pending():
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=168),
        signal_bar_type='bar',instrument=object(),_advance=Mock(return_value=None),_held_bars=167,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_apply_signal=Mock())
    strategy._holding_limit_reached=lambda:DemaHlVolCombo._holding_limit_reached(strategy)
    bar=SimpleNamespace(bar_type='bar')
    DemaHlVolCombo.on_bar(strategy,bar)
    strategy._advance.assert_called_once_with(bar=bar,trade=True)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._apply_signal.assert_not_called()


@pytest.mark.parametrize('stance,long',[(0,True),(0,False),(-1,True),(1,False)])
def test_disagreement_and_reversal_close_actual_position_reduce_only(stance,long):
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id'),
        portfolio=SimpleNamespace(is_net_long=lambda _:long,is_net_short=lambda _:not long),
        close_all_positions=Mock(),_enter=Mock())
    DemaHlVolCombo._apply_signal(strategy,stance,100)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    assert strategy._enter.call_count==(0 if stance==0 else 1)
