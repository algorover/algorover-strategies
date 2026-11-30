import inspect
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.crude_oil_adx_trend_following as package
from strategies.crude_oil_adx_trend_following import (
    CrudeOilAdxTrendFollowing,
    CrudeOilAdxTrendFollowingConfig,
)
from strategies.crude_oil_adx_trend_following.strategy import (
    _PineAdx,
    _breakout_cross,
    _exit_prices,
)


class CrudeOilAdxTrendFollowingTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = CrudeOilAdxTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            adx_smoothing=14,
            di_length=14,
            adx_threshold=10.0,
            breakout_lookback=65,
            take_profit_ticks=450,
            stop_loss_ticks=300,
            order_fraction=0.1,
            warmup_days=4,
        )
        strategy = CrudeOilAdxTrendFollowing(config)
        self.assertEqual(strategy.config.breakout_lookback, 65)
        self.assertEqual(strategy.config.take_profit_ticks, 450)
        self.assertEqual(strategy.config.stop_loss_ticks, 300)

    def test_breakout_cross_preserves_strict_direction(self):
        lookback = 2
        self.assertEqual(_breakout_cross([10.0, 8.0, 9.0, 11.0], lookback), 1)
        self.assertEqual(_breakout_cross([10.0, 12.0, 11.0, 9.0], lookback), -1)
        self.assertEqual(_breakout_cross([10.0, 10.0, 10.0, 11.0], lookback), 0)

    def test_adx_initializes_after_both_wilder_windows(self):
        adx = _PineAdx(di_length=3, adx_smoothing=2)
        for index in range(6):
            value = float(index + 1)
            adx.update(value + 1.0, value, value + 0.5)
        self.assertTrue(adx.initialized)
        self.assertEqual(adx.value, 100.0)

    def test_tick_exit_prices_are_symmetric(self):
        self.assertEqual(
            _exit_prices(100.0, 0.01, OrderSide.BUY, 450, 300),
            (104.5, 97.0),
        )
        self.assertEqual(
            _exit_prices(100.0, 0.01, OrderSide.SELL, 450, 300),
            (95.5, 103.0),
        )

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = CrudeOilAdxTrendFollowingConfig(
            **values,
        )
        self.assertEqual(config.instrument_id, payload["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(config.bar_type, payload["backtest"]["markets"][0]["bar_type"])
        self.assertGreater(config.warmup_days * 24, config.breakout_lookback + 1)

        marketplace = json.loads(
            (Path(__file__).parents[1] / "marketplace.json").read_text(encoding="utf-8"),
        )
        self.assertEqual(marketplace["slug"], "crude-oil-adx-trend-following")

    def test_package_exports_exactly_one_concrete_pair(self):
        config_classes = {
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        }
        strategy_classes = {
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and issubclass(value, Strategy)
            and value is not Strategy
        }
        self.assertEqual(config_classes, {CrudeOilAdxTrendFollowingConfig})
        self.assertEqual(strategy_classes, {CrudeOilAdxTrendFollowing})



class ProtectionLifecycleTests(unittest.TestCase):
    def _double(self, *, closed=True):
        from types import SimpleNamespace, MethodType
        from unittest.mock import Mock
        strategy = SimpleNamespace(
            config=SimpleNamespace(instrument_id='TEST', take_profit_ticks=450, stop_loss_ticks=300),
            _halt_entries=False, _entry_order_ids={'entry'}, _exit_order_ids=set(),
            cache=SimpleNamespace(order=lambda ident: SimpleNamespace(is_closed=closed)),
            cancel_all_orders=Mock(), close_all_positions=Mock(),
            _place_exits=Mock(), _cancel_exits=Mock(),
        )
        strategy._emergency_close=MethodType(CrudeOilAdxTrendFollowing._emergency_close,strategy)
        return strategy

    def test_partial_entry_halts_and_flattens_instead_of_losing_remaining_fill(self):
        from types import SimpleNamespace
        strategy=self._double(closed=False)
        CrudeOilAdxTrendFollowing.on_order_filled(strategy,SimpleNamespace(client_order_id='entry'))
        self.assertTrue(strategy._halt_entries)
        self.assertIn('entry',strategy._entry_order_ids)
        strategy.cancel_all_orders.assert_called_once_with('TEST')
        strategy.close_all_positions.assert_called_once_with('TEST',reduce_only=True)
        strategy._place_exits.assert_not_called()
        # A later entry fill while halted is flattened; it never re-arms a new target.
        CrudeOilAdxTrendFollowing.on_order_filled(strategy,SimpleNamespace(client_order_id='entry'))
        self.assertEqual(strategy.close_all_positions.call_count,2)
        strategy._place_exits.assert_not_called()

    def test_complete_entry_arms_protection(self):
        from types import SimpleNamespace
        strategy=self._double()
        event=SimpleNamespace(client_order_id='entry')
        CrudeOilAdxTrendFollowing.on_order_filled(strategy,event)
        strategy._place_exits.assert_called_once_with(event)
        self.assertNotIn('entry',strategy._entry_order_ids)

    def test_protection_rejection_and_partial_exit_halt(self):
        from types import SimpleNamespace
        for partial in (False,True):
            strategy=self._double(closed=not partial)
            strategy._exit_order_ids={'stop','take-profit'}
            event=SimpleNamespace(client_order_id='stop')
            method=CrudeOilAdxTrendFollowing.on_order_filled if partial else CrudeOilAdxTrendFollowing.on_order_rejected
            method(strategy,event)
            self.assertTrue(strategy._halt_entries)
            self.assertEqual(strategy._exit_order_ids,set())
            strategy.close_all_positions.assert_called_once_with('TEST',reduce_only=True)

    def test_exit_orders_use_filled_quantity_and_reduce_only(self):
        from types import SimpleNamespace
        strategy=self._double()
        submitted=[]
        def order(**kwargs):
            return SimpleNamespace(client_order_id=str(len(submitted))+str(kwargs),**kwargs)
        strategy.instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda:.01),make_price=lambda value:value)
        strategy.order_factory=SimpleNamespace(limit=order,stop_market=order)
        strategy.submit_order=submitted.append
        quantity=object()
        event=SimpleNamespace(last_px=SimpleNamespace(as_double=lambda:100.),order_side=OrderSide.BUY,last_qty=quantity)
        CrudeOilAdxTrendFollowing._place_exits(strategy,event)
        self.assertEqual(len(submitted),2)
        self.assertTrue(all(item.quantity is quantity and item.reduce_only for item in submitted))
        self.assertEqual(submitted[0].price,104.5)
        self.assertEqual(submitted[1].trigger_price,97.)

    def test_cancel_ack_does_not_forget_late_fill_after_emergency(self):
        from types import SimpleNamespace
        strategy = self._double(closed=False)
        event = SimpleNamespace(client_order_id='entry')
        CrudeOilAdxTrendFollowing.on_order_filled(strategy, event)
        CrudeOilAdxTrendFollowing.on_order_canceled(strategy, event)
        CrudeOilAdxTrendFollowing.on_order_filled(strategy, event)
        self.assertEqual(strategy.close_all_positions.call_count, 2)

    def test_unexpected_protection_cancel_flattens(self):
        from types import SimpleNamespace
        strategy = self._double()
        strategy._exit_order_ids = {'stop'}
        CrudeOilAdxTrendFollowing.on_order_canceled(strategy, SimpleNamespace(client_order_id='stop'))
        self.assertTrue(strategy._halt_entries)
        strategy.close_all_positions.assert_called_once_with('TEST', reduce_only=True)

    def test_invalid_protection_price_flattens(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        strategy = self._double()
        strategy.instrument = SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: .01),
            make_price=Mock(side_effect=ValueError('invalid price')))
        strategy.order_factory = SimpleNamespace(limit=Mock(), stop_market=Mock())
        strategy.submit_order = Mock()
        event = SimpleNamespace(last_px=SimpleNamespace(as_double=lambda: 1.),
            order_side=OrderSide.BUY, last_qty=1)
        CrudeOilAdxTrendFollowing._place_exits(strategy, event)
        strategy.submit_order.assert_not_called()
        strategy.close_all_positions.assert_called_once_with('TEST', reduce_only=True)


if __name__ == "__main__":
    unittest.main()
