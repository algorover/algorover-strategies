import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dema_trend_oscillator import DemaTrendOscillator
from strategies.dema_trend_oscillator import DemaTrendOscillatorConfig


class DemaTrendOscillatorTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DemaTrendOscillatorConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            dema_length=40,
            base_length=20,
            long_threshold=55.0,
            short_threshold=45.0,
            risk_reward_ratio=1.5,
            trail_atr_multiplier=2.0,
            order_fraction=1.0,
            warmup_days=7,
        )
        strategy = DemaTrendOscillator(config)
        self.assertEqual(strategy.config.dema_length, 40)
        self.assertEqual(strategy.config.base_length, 20)
        self.assertEqual(strategy.config.long_threshold, 55.0)
        self.assertEqual(strategy.config.short_threshold, 45.0)
        self.assertEqual(strategy.config.risk_reward_ratio, 1.5)
        self.assertEqual(strategy.config.trail_atr_multiplier, 2.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        values = dict(document["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DemaTrendOscillatorConfig(**values)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, 98)

    def test_entry_levels_preserve_source_risk_geometry(self):
        long_levels = DemaTrendOscillator._entry_levels(110.0, 100.0, 4.0, 1.5, 2.0, long=True)
        short_levels = DemaTrendOscillator._entry_levels(90.0, 100.0, 4.0, 1.5, 2.0, long=False)
        self.assertEqual(long_levels, (100.0, 125.0, 8.0))
        self.assertEqual(short_levels, (100.0, 75.0, 8.0))

    def test_trailing_stop_activates_after_one_offset(self):
        config = DemaTrendOscillatorConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DemaTrendOscillator(config)
        strategy._entry_price = 100.0
        strategy._fixed_stop = 90.0
        strategy._take_profit = 130.0
        strategy._trail_distance = 5.0
        strategy._best_price = 100.0
        strategy._update_trail(high=104.0, low=99.0, long=True)
        self.assertIsNone(strategy._trail_stop)
        strategy._update_trail(high=108.0, low=103.0, long=True)
        self.assertEqual(strategy._trail_stop, 103.0)
        self.assertTrue(strategy._exit_hit(high=104.0, low=102.0, long=True))

    def test_discovery_resolves_package(self):
        resolved = resolve_strategy("dema_trend_oscillator", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


@pytest.mark.parametrize('long',[True,False])
def test_exit_intent_survives_delayed_close_and_unready_indicator(long):
    scalar=lambda v:SimpleNamespace(as_double=lambda:v)
    obj=SimpleNamespace(config=SimpleNamespace(instrument_id='id'),instrument=object(),signal_bar_type='bar',
        _advance=lambda _:None,portfolio=SimpleNamespace(is_net_long=lambda _:long,is_net_short=lambda _:not long),
        _entry_price=100,_exit_pending=False,_update_trail=Mock(),_exit_hit=Mock(return_value=True),
        _has_pending=lambda:True,_clear_exit=Mock(),cancel_all_orders=Mock(),close_all_positions=Mock())
    bar=SimpleNamespace(bar_type='bar',high=scalar(105),low=scalar(95))
    DemaTrendOscillator.on_bar(obj,bar)
    obj._exit_hit.return_value=False
    DemaTrendOscillator.on_bar(obj,bar)
    assert obj._exit_pending and obj.close_all_positions.call_count==2
    obj._clear_exit.assert_not_called()


def test_reverse_request_preserves_old_protection_until_flat():
    obj=SimpleNamespace(config=SimpleNamespace(instrument_id='id'),_reverse_long=None,_exit_pending=False,
        _entry_price=100,_fixed_stop=105,cancel_all_orders=Mock(),close_all_positions=Mock(),_quantity=Mock())
    DemaTrendOscillator._reverse_or_enter(obj,None,{},long=True,close_existing=True)
    assert obj._reverse_long is True and obj._exit_pending
    assert obj._entry_price==100 and obj._fixed_stop==105
    obj._quantity.assert_not_called()
    obj.close_all_positions.assert_called_once_with('id',reduce_only=True)


@pytest.mark.parametrize('long,band',[(True,110),(False,90),(True,-1),(False,200)])
def test_invalid_band_or_target_does_not_submit(long,band):
    obj=SimpleNamespace(config=SimpleNamespace(risk_reward_ratio=1.5,trail_atr_multiplier=2),
        _entry_levels=DemaTrendOscillator._entry_levels,_quantity=Mock(),submit_order=Mock())
    DemaTrendOscillator._reverse_or_enter(obj,None,{'close':100,'upper':band,'lower':band,'atr':2},long=long,close_existing=False)
    obj._quantity.assert_not_called()
    obj.submit_order.assert_not_called()
