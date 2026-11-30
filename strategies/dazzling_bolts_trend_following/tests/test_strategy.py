import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dazzling_bolts_trend_following import DazzlingBoltsTrendFollowing
from strategies.dazzling_bolts_trend_following import DazzlingBoltsTrendFollowingConfig
from strategies.dazzling_bolts_trend_following.strategy import _PineEma
from strategies.dazzling_bolts_trend_following.strategy import _RollingSma
from strategies.dazzling_bolts_trend_following.strategy import _WilderAverage
from strategies.dazzling_bolts_trend_following.strategy import _bounce_signals
from strategies.dazzling_bolts_trend_following.strategy import _crossed_over
from strategies.dazzling_bolts_trend_following.strategy import _crossed_under


class IndicatorTests(unittest.TestCase):
    def test_sma_ema_and_smma_seed_from_complete_sma(self):
        sma = _RollingSma(3)
        ema = _PineEma(3)
        smma = _WilderAverage(3)
        for value in (1.0, 2.0, 3.0):
            sma.update(value)
            ema.update(value)
            smma.update(value)
        self.assertEqual(sma.value, 2.0)
        self.assertEqual(ema.value, 2.0)
        self.assertEqual(smma.value, 2.0)
        self.assertEqual(ema.update(4.0), 3.0)
        self.assertAlmostEqual(smma.update(4.0), 8.0 / 3.0)

    def test_cross_helpers_match_pine_strict_crosses(self):
        self.assertTrue(_crossed_over(1.0, 1.0, 2.0, 1.0))
        self.assertTrue(_crossed_under(1.0, 1.0, 0.0, 1.0))
        self.assertFalse(_crossed_over(2.0, 1.0, 3.0, 1.0))
        self.assertFalse(_crossed_under(0.0, 1.0, -1.0, 1.0))


class SignalTests(unittest.TestCase):
    def test_bull_and_bear_conditions_preserve_source_direction(self):
        bull, bear = _bounce_signals(
            120.0, 110.0, 100.0, 115.0, 105.0, 125.0, 115.0, 112.0, 108.0, True,
        )
        self.assertTrue(bull)
        self.assertFalse(bear)
        bull, bear = _bounce_signals(
            80.0, 90.0, 100.0, 85.0, 95.0, 85.0, 95.0, 88.0, 92.0, True,
        )
        self.assertFalse(bull)
        self.assertTrue(bear)

    def test_force_filter_can_be_disabled(self):
        bull, _ = _bounce_signals(
            120.0, 110.0, 100.0, 115.0, 105.0, 125.0, 115.0, 112.0, 99.0, False,
        )
        self.assertTrue(bull)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DazzlingBoltsTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            smma_period=10,
            ema_period=55,
            sma_period=110,
            force_ema_trend=True,
            ema_offset=6,
            enable_longs=True,
            enable_shorts=True,
            atr_period=12,
            atr_multiplier=2.0,
            initial_capital=50000.0,
        )
        strategy = DazzlingBoltsTrendFollowing(config)
        self.assertEqual(strategy.config.smma_period, 10)
        self.assertEqual(strategy.config.ema_period, 55)
        self.assertEqual(strategy.config.sma_period, 110)
        self.assertEqual(strategy.config.atr_period, 12)
        self.assertEqual(strategy.config.atr_multiplier, 2.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(preset["strategy"])
        config = DazzlingBoltsTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        DazzlingBoltsTrendFollowing(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(preset["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy("dazzling_bolts_trend_following", strategies_root=__import__("pathlib").Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DazzlingBoltsTrendFollowing)
        self.assertIs(descriptor.config_cls, DazzlingBoltsTrendFollowingConfig)

    def test_marketplace_manifest_keeps_assigned_identity(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["slug"], "dazzling-bolts-trend-following")


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
import pytest


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.dazzling_bolts_trend_following.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)


@pytest.mark.parametrize('long', [True,False])
def test_native_bracket_has_reduce_only_children(long):
    from strategies.dazzling_bolts_trend_following import DazzlingBoltsTrendFollowing
    from nautilus_trader.common.factories import OrderFactory
    from nautilus_trader.common.component import TestClock
    from nautilus_trader.model.identifiers import TraderId,StrategyId,InstrumentId
    from nautilus_trader.model.objects import Price,Quantity
    from nautilus_trader.model.enums import OrderSide
    orders=[]
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id=InstrumentId.from_str('SOLUSDT-PERP.BINANCE'),atr_multiplier=2.),
        instrument=SimpleNamespace(make_price=lambda x:Price.from_str(f'{x:.2f}')),_qty=lambda p:Quantity.from_str('2.00'),
        order_factory=OrderFactory(TraderId('TEST-001'),StrategyId('TEST-001'),TestClock()),submit_order_list=orders.append)
    DazzlingBoltsTrendFollowing._enter_with_bracket(strategy,OrderSide.BUY if long else OrderSide.SELL,100.,5.)
    entry,stop,tp=orders[0].orders
    assert not entry.is_reduce_only and stop.is_reduce_only and tp.is_reduce_only
    assert stop.parent_order_id==entry.client_order_id==tp.parent_order_id
    assert float(stop.trigger_price)==(90 if long else 110)
    assert float(tp.price)==(110 if long else 90)
