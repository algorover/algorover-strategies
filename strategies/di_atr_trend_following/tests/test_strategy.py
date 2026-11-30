from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.di_atr_trend_following.strategy import DiAtrTrendFollowing
from strategies.di_atr_trend_following.strategy import DiAtrTrendFollowingConfig
from strategies.di_atr_trend_following.strategy import WilderDirectionalMovement
from strategies.di_atr_trend_following.strategy import touched_exit
from strategies.di_atr_trend_following.strategy import trend_signal


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DiAtrTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            di_length=14,
            adx_smoothing=14,
            trend_filter_length=20,
            strength_threshold=20.0,
            atr_length=14,
            atr_stop_multiplier=1.5,
            atr_take_profit_multiplier=2.5,
        )
        self.assertIsInstance(DiAtrTrendFollowing(config), DiAtrTrendFollowing)

    def test_trend_signal_preserves_direction_and_strict_threshold(self):
        self.assertEqual(
            trend_signal(
                di_plus=45.0,
                di_minus=20.0,
                close=110.0,
                trend_ma=100.0,
                strength_threshold=20.0,
            ),
            1,
        )
        self.assertEqual(
            trend_signal(
                di_plus=20.0,
                di_minus=45.0,
                close=90.0,
                trend_ma=100.0,
                strength_threshold=20.0,
            ),
            -1,
        )
        self.assertEqual(
            trend_signal(
                di_plus=40.0,
                di_minus=20.0,
                close=110.0,
                trend_ma=100.0,
                strength_threshold=20.0,
            ),
            0,
        )

    def test_wilder_directional_movement_tracks_one_way_rise(self):
        dmi = WilderDirectionalMovement(3)
        for high, low, close in [(10.0, 8.0, 9.0), (12.0, 9.0, 11.0), (14.0, 10.0, 13.0)]:
            dmi.update(high, low, close)
        self.assertTrue(dmi.initialized)
        self.assertGreater(dmi.di_plus, 0.0)
        self.assertEqual(dmi.di_minus, 0.0)

    def test_exit_levels_use_bar_extremes_for_both_sides(self):
        self.assertTrue(
            touched_exit(
                high=108.0,
                low=94.0,
                is_long=True,
                stop_price=95.0,
                take_profit_price=110.0,
            )
        )
        self.assertTrue(
            touched_exit(
                high=106.0,
                low=92.0,
                is_long=False,
                stop_price=105.0,
                take_profit_price=90.0,
            )
        )

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        config = DiAtrTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy.pop("instrument_id")),
            bar_type=BarType.from_str(strategy.pop("bar_type")),
            **strategy,
        )
        self.assertIsInstance(config, DiAtrTrendFollowingConfig)

    def test_local_discovery(self):
        descriptor = resolve_strategy("di_atr_trend_following", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DiAtrTrendFollowing)
        self.assertIs(descriptor.config_cls, DiAtrTrendFollowingConfig)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


@pytest.mark.parametrize('long',[True,False])
def test_exit_keeps_levels_until_closed_despite_pending_and_unready(long):
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    obj=SimpleNamespace(config=SimpleNamespace(instrument_id='id'),signal_bar_type='bar',instrument=object(),
        _update=Mock(),dmi=SimpleNamespace(initialized=False),
        portfolio=SimpleNamespace(is_net_long=lambda _:long,is_net_short=lambda _:not long),
        _stop_price=95 if long else 105,_take_profit_price=110 if long else 90,_exit_pending=False,
        _has_pending=lambda:True,cancel_all_orders=Mock(),close_all_positions=Mock(),_clear_exit_levels=Mock())
    bar=SimpleNamespace(bar_type='bar',high=scalar(106),low=scalar(94),close=scalar(100))
    DiAtrTrendFollowing.on_bar(obj,bar)
    bar.high=scalar(101);bar.low=scalar(99)
    DiAtrTrendFollowing.on_bar(obj,bar)
    assert obj._exit_pending and obj.close_all_positions.call_count==2
    obj._clear_exit_levels.assert_not_called()


@pytest.mark.parametrize('long,stop,target',[(True,0,2),(True,100,2),(False,2,100),(False,2,0)])
def test_invalid_atr_levels_preserve_existing_protection(long,stop,target):
    obj=SimpleNamespace(_stop_price=95,_take_profit_price=110)
    assert not DiAtrTrendFollowing._set_exit_levels(obj,100,stop,target,is_long=long)
    assert (obj._stop_price,obj._take_profit_price)==(95,110)


def test_quantity_rejection_does_not_clear_protection():
    obj=SimpleNamespace(_quantity=lambda _:None,_set_exit_levels=Mock(),submit_order=Mock())
    DiAtrTrendFollowing._enter(obj,None,100,2,3)
    obj._set_exit_levels.assert_not_called()
    obj.submit_order.assert_not_called()
