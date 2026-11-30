import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import AccountId, ClientOrderId, InstrumentId, TraderId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.model.orders import MarketOrder
from nautilus_trader.model.events import OrderPendingUpdate, OrderSubmitted
from nautilus_trader.core.uuid import UUID4

from strategies.cmo_oscillator_trading_strategy import (
    CmoOscillatorTradingStrategy,
    CmoOscillatorTradingStrategyConfig,
)
from strategies.cmo_oscillator_trading_strategy.strategy import (
    cmo_absolute_average,
    cmo_regime,
    regime_side,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct(self):
        config = CmoOscillatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
            length1=5,
            length2=10,
            length3=20,
            top_band=58.0,
            low_band=5.0,
            trade_reverse=False,
        )
        strategy = CmoOscillatorTradingStrategy(config)
        self.assertEqual(strategy.config.length1, 5)
        self.assertEqual(strategy.config.length2, 10)
        self.assertEqual(strategy.config.length3, 20)
        self.assertEqual(strategy.config.top_band, 58.0)
        self.assertEqual(strategy.config.low_band, 5.0)
        self.assertFalse(strategy.config.trade_reverse)

    def test_cmo_matches_source_formula(self):
        closes = [float(value) for value in range(1, 22)]
        self.assertEqual(cmo_absolute_average(closes, (5, 10, 20)), 100.0)
        alternating = [100.0 + (index % 2) for index in range(21)]
        self.assertEqual(cmo_absolute_average(alternating, (5, 10, 20)), 100.0 / 15.0)

    def test_cmo_requires_history_and_nonzero_denominators(self):
        self.assertIsNone(cmo_absolute_average([1.0] * 20, (5, 10, 20)))
        self.assertIsNone(cmo_absolute_average([1.0] * 21, (5, 10, 20)))

    def test_regime_preserves_source_direction_and_sticky_state(self):
        self.assertEqual(cmo_regime(0, 58.1, 58.0, 5.0), 1)
        self.assertEqual(cmo_regime(1, 30.0, 58.0, 5.0), 1)
        self.assertEqual(cmo_regime(1, 4.9, 58.0, 5.0), -1)
        self.assertEqual(cmo_regime(-1, None, 58.0, 5.0), -1)
        self.assertEqual(regime_side(1, False), OrderSide.BUY)
        self.assertEqual(regime_side(-1, False), OrderSide.SELL)

    def test_reverse_input_flips_both_source_sides(self):
        self.assertEqual(regime_side(1, True), OrderSide.SELL)
        self.assertEqual(regime_side(-1, True), OrderSide.BUY)
        self.assertIsNone(regime_side(0, True))

    def test_thresholds_are_strict(self):
        self.assertEqual(cmo_regime(-1, 58.0, 58.0, 5.0), -1)
        self.assertEqual(cmo_regime(1, 5.0, 58.0, 5.0), 1)

    def test_invalid_threshold_order_is_rejected(self):
        config = CmoOscillatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
            top_band=5.0,
            low_band=5.0,
        )
        with self.assertRaisesRegex(ValueError, "low_band must be below top_band"):
            CmoOscillatorTradingStrategy(config)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = CmoOscillatorTradingStrategyConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            }
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        bars_per_day = 48
        self.assertGreaterEqual(config.warmup_days * bars_per_day, max(
            int(config.length1), int(config.length2), int(config.length3)
        ) + 1)

    def test_marketplace_version_matches_assignment(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "cmo-oscillator-trading-strategy")

    def test_sizing_rejected_fill_does_not_retry_same_regime(self):
        config = CmoOscillatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CmoOscillatorTradingStrategy(config)
        strategy._regime = 1
        strategy._pending_reversal = OrderSide.BUY
        strategy._reversal_price = 100.0
        event = SimpleNamespace(last_px=Price.from_str("101.0"))
        portfolio = SimpleNamespace(is_flat=lambda instrument_id: True)
        strategy._sizing_rejected_side = OrderSide.BUY
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), patch.object(
            strategy, "_enter"
        ) as enter, patch.object(strategy, "_has_pending_orders", return_value=False):
            strategy.on_order_filled(event)
        enter.assert_not_called()
        self.assertIsNone(strategy._pending_reversal)
        self.assertIsNone(strategy._reversal_price)

    def test_sizing_rejected_regime_waits_for_change(self):
        config = CmoOscillatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CmoOscillatorTradingStrategy(config)
        strategy.instrument = object()
        strategy._regime = 1
        strategy._sizing_rejected_side = OrderSide.BUY
        bar = SimpleNamespace(close=SimpleNamespace(as_double=lambda: 100.0))
        portfolio = SimpleNamespace(is_flat=lambda _: True, is_net_long=lambda _: False, is_net_short=lambda _: False)
        with patch("strategies.cmo_oscillator_trading_strategy.strategy.cmo_regime", side_effect=[1, -1]), \
             patch("strategies.cmo_oscillator_trading_strategy.strategy.cmo_absolute_average", return_value=10.0), \
             patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_has_pending_orders", return_value=False), \
             patch.object(strategy, "_enter", return_value=True) as enter:
            strategy._advance(bar, trade=True)
            enter.assert_not_called()
            strategy._advance(bar, trade=True)
        enter.assert_called_once_with(OrderSide.SELL, 100.0)

    def test_failed_quantity_blocks_sticky_regime(self):
        config = CmoOscillatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CmoOscillatorTradingStrategy(config)
        with patch.object(strategy, "_qty", return_value=None):
            self.assertFalse(strategy._enter(OrderSide.BUY, 100.0))
        self.assertEqual(strategy._sizing_rejected_side, OrderSide.BUY)

    def test_sizing_block_does_not_block_opposite_position_exit(self):
        config = CmoOscillatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CmoOscillatorTradingStrategy(config)
        strategy.instrument = object()
        strategy._regime = 1
        strategy._sizing_rejected_side = OrderSide.BUY
        bar = SimpleNamespace(close=SimpleNamespace(as_double=lambda: 100.0))
        portfolio = SimpleNamespace(is_flat=lambda _: False, is_net_long=lambda _: False, is_net_short=lambda _: True)
        with patch("strategies.cmo_oscillator_trading_strategy.strategy.cmo_regime", return_value=1), \
             patch("strategies.cmo_oscillator_trading_strategy.strategy.cmo_absolute_average", return_value=10.0), \
             patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_has_pending_orders", return_value=False), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter") as enter:
            strategy._advance(bar, trade=True)
        close.assert_called_once_with(config.instrument_id, reduce_only=True)
        enter.assert_not_called()

    def test_pending_close_uses_new_regime_on_later_fill(self):
        config = CmoOscillatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CmoOscillatorTradingStrategy(config)
        strategy.instrument = object()
        strategy._regime = 1
        strategy._pending_reversal = OrderSide.BUY
        strategy._reversal_price = 100.0
        bar = SimpleNamespace(close=SimpleNamespace(as_double=lambda: 102.0))
        event = SimpleNamespace(last_px=Price.from_str("102.0"))
        portfolio = SimpleNamespace(is_flat=lambda _: True, is_net_long=lambda _: False, is_net_short=lambda _: False)
        with patch("strategies.cmo_oscillator_trading_strategy.strategy.cmo_regime", return_value=-1), \
             patch("strategies.cmo_oscillator_trading_strategy.strategy.cmo_absolute_average", return_value=-10.0), \
             patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_has_pending_orders", side_effect=[True, False]), \
             patch.object(strategy, "_enter", return_value=True) as enter:
            strategy._advance(bar, trade=True)
            self.assertEqual(strategy._pending_reversal, OrderSide.SELL)
            strategy.on_order_filled(event)
        enter.assert_called_once_with(OrderSide.SELL, 102.0)
        self.assertIsNone(strategy._pending_reversal)

    def test_zero_regime_discards_old_reversal(self):
        config = CmoOscillatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CmoOscillatorTradingStrategy(config)
        strategy._pending_reversal = OrderSide.BUY
        strategy._regime = 0
        event = SimpleNamespace(last_px=Price.from_str("102.0"))
        with patch.object(strategy, "_enter") as enter:
            strategy.on_order_filled(event)
        self.assertIsNone(strategy._pending_reversal)
        enter.assert_not_called()

    def test_stale_opening_cancels_once_and_keeps_reduce_only_exit(self):
        config = CmoOscillatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CmoOscillatorTradingStrategy(config)
        opening = SimpleNamespace(is_reduce_only=False, side=OrderSide.BUY, is_pending_cancel=False, is_inflight=False)
        exit_order = SimpleNamespace(is_reduce_only=True, side=OrderSide.BUY, is_pending_cancel=False, is_inflight=False)
        cache = SimpleNamespace(orders_open=lambda **_: [opening, exit_order], orders_inflight=lambda **_: [opening])
        portfolio = SimpleNamespace(is_flat=lambda _: False)
        with patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=cache), \
             patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "cancel_order") as cancel:
            self.assertTrue(strategy._has_pending_orders(OrderSide.SELL))
        cancel.assert_called_once_with(opening)

    def test_submitted_and_pending_update_openings_are_cancelable(self):
        config = CmoOscillatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CmoOscillatorTradingStrategy(config)
        ids = dict(trader_id=TraderId("TRADER-001"), strategy_id=strategy.id,
                   instrument_id=config.instrument_id, client_order_id=ClientOrderId("O-001"))
        order = MarketOrder(**ids, order_side=OrderSide.BUY, quantity=Quantity.from_str("1"),
                            init_id=UUID4(), ts_init=1)
        account = AccountId("BINANCE-001")
        cache = SimpleNamespace(orders_open=lambda **_: [order], orders_inflight=lambda **_: [order])
        portfolio = SimpleNamespace(is_flat=lambda _: True)
        with patch.object(type(strategy), "cache", new_callable=PropertyMock, return_value=cache), \
             patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "cancel_order") as cancel:
            order.apply(OrderSubmitted(**ids, account_id=account, event_id=UUID4(), ts_event=2, ts_init=2))
            self.assertTrue(order.is_inflight)
            self.assertTrue(strategy._has_pending_orders(OrderSide.SELL))
            order.apply(OrderPendingUpdate(**ids, venue_order_id=None, account_id=account,
                                           event_id=UUID4(), ts_event=3, ts_init=3))
            self.assertTrue(order.is_inflight)
            self.assertTrue(strategy._has_pending_orders(OrderSide.SELL))
        self.assertEqual(cancel.call_count, 2)


if __name__ == "__main__":
    unittest.main()
