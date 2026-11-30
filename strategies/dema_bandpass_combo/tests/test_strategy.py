import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dema_bandpass_combo import DemaBandpassCombo, DemaBandpassComboConfig
from strategies.dema_bandpass_combo.strategy import BandpassTracker, reversal_position


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DemaBandpassComboConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DemaBandpassCombo(config)
        self.assertEqual(strategy.config.bpf_length, 20)

    def test_bandpass_tracker_initializes(self) -> None:
        tracker = BandpassTracker(length=20, delta=0.5, sell_zone=5.0, buy_zone=-5.0)
        for high, low in [(100.0, 98.0), (101.0, 99.0), (102.0, 100.0)]:
            tracker.update(high=high, low=low)
        self.assertIn(tracker.update(high=103.0, low=101.0), {-1, 0, 1})

    def test_bandpass_tracker_uses_two_bar_hl2_lag(self) -> None:
        tracker = BandpassTracker(length=20, delta=0.5, sell_zone=5.0, buy_zone=-5.0)
        tracker.update(high=100.0, low=98.0)
        tracker.update(high=102.0, low=100.0)
        self.assertEqual(tracker._hl2_prev1, 101.0)
        self.assertEqual(tracker._hl2_prev2, 99.0)
        tracker.update(high=104.0, low=102.0)
        self.assertEqual(tracker._hl2_prev1, 103.0)
        self.assertEqual(tracker._hl2_prev2, 101.0)

    def test_reversal_position_is_packaged_locally(self) -> None:
        self.assertEqual(
            reversal_position(
                high=110.0,
                low=105.0,
                previous_high=108.0,
                previous_low=104.0,
                ema=100.0,
                previous_close=106.0,
                previous_position=0,
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


def test_holding_limit_precedes_unready_signal_and_pending():
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=30),
        signal_bar_type='bar',instrument=object(),_advance=Mock(return_value=None),_held_bars=29,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_apply_signal=Mock())
    strategy._holding_limit_reached=lambda:DemaBandpassCombo._holding_limit_reached(strategy)
    bar=SimpleNamespace(bar_type='bar')
    DemaBandpassCombo.on_bar(strategy,bar)
    strategy._advance.assert_called_once_with(bar=bar,trade=True)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._apply_signal.assert_not_called()


@pytest.mark.parametrize('stance,long',[(0,True),(0,False),(-1,True),(1,False)])
def test_disagreement_and_reversal_close_actual_position_reduce_only(stance,long):
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id'),
        portfolio=SimpleNamespace(is_net_long=lambda _:long,is_net_short=lambda _:not long),
        close_all_positions=Mock(),_enter=Mock())
    DemaBandpassCombo._apply_signal(strategy,stance,100)
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    assert strategy._enter.call_count==(0 if stance==0 else 1)
