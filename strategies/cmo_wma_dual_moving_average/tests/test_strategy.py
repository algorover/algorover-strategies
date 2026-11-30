from __future__ import annotations

import json
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderStatus
from nautilus_trader.model.events import OrderPendingUpdate, OrderSubmitted
from nautilus_trader.model.identifiers import AccountId, ClientOrderId, StrategyId, TraderId
from nautilus_trader.model.objects import Quantity
from nautilus_trader.model.orders import MarketOrder
from nautilus_trader.core.uuid import UUID4

from strategies.cmo_wma_dual_moving_average.strategy import CmoWmaDualMovingAverageConfig
from strategies.cmo_wma_dual_moving_average.strategy import CmoWmaDualMovingAverage
from strategies.cmo_wma_dual_moving_average.strategy import CmoWmaSignal
from strategies.cmo_wma_dual_moving_average.strategy import normalized_momentum
from strategies.cmo_wma_dual_moving_average.strategy import weighted_moving_average


class IndicatorTest(unittest.TestCase):
    def test_normalized_momentum_matches_source_formula(self) -> None:
        self.assertEqual(normalized_momentum([1.0, 2.0, 3.0, 4.0], 3), 100.0)
        self.assertEqual(normalized_momentum([4.0, 3.0, 2.0, 1.0], 3), -100.0)
        self.assertIsNone(normalized_momentum([1.0, 1.0, 1.0, 1.0], 3))

    def test_weighted_moving_average_weights_newest_value_most(self) -> None:
        self.assertAlmostEqual(weighted_moving_average([1.0, 2.0, 3.0], 3), 14.0 / 6.0)
        self.assertIsNone(weighted_moving_average([1.0, None, 3.0], 3))


class SignalTest(unittest.TestCase):
    def test_reversal_closes_reduce_only_then_opens_after_flat(self) -> None:
        held = {"short": True}
        close = Mock()
        submit = Mock()
        state = SimpleNamespace(
            instrument=object(), config=SimpleNamespace(instrument_id="market"),
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: held["short"]),
            close_all_positions=close, _qty=Mock(return_value="quantity"),
            order_factory=SimpleNamespace(market=Mock(return_value="opening")), submit_order=submit,
        )
        CmoWmaDualMovingAverage._enter(state, "LONG", 100.0)
        close.assert_called_once_with("market", reduce_only=True)
        state._qty.assert_not_called()
        submit.assert_not_called()
        held["short"] = False
        CmoWmaDualMovingAverage._enter(state, "LONG", 101.0)
        state._qty.assert_called_once_with(101.0)
        state.order_factory.market.assert_called_once_with(
            instrument_id="market", order_side=OrderSide.BUY, quantity="quantity",
        )
        submit.assert_called_once_with("opening")

    def test_reverse_signal_cancels_old_opening_before_rebalance(self) -> None:
        entry = SimpleNamespace(
            is_reduce_only=False, side=OrderSide.BUY,
            is_pending_cancel=False, is_inflight=False, is_closed=False,
        )
        orders = [entry]
        cancel = Mock()
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id="market"), id="strategy",
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            cache=SimpleNamespace(orders_open=lambda **_: orders, orders_inflight=lambda **_: []),
            cancel_order=cancel,
        )
        self.assertTrue(CmoWmaDualMovingAverage._cancel_conflicting_orders(state, "SHORT"))
        cancel.assert_called_once_with(entry)
        orders.clear()
        self.assertFalse(CmoWmaDualMovingAverage._cancel_conflicting_orders(state, "SHORT"))
        entry.is_inflight = True  # SUBMITTED/PENDING_UPDATE 仍需撤销。
        orders.append(entry)
        cancel.reset_mock()
        self.assertTrue(CmoWmaDualMovingAverage._cancel_conflicting_orders(state, "SHORT"))
        cancel.assert_called_once_with(entry)
        entry.is_closed = True
        cancel.reset_mock()
        self.assertTrue(CmoWmaDualMovingAverage._cancel_conflicting_orders(state, "SHORT"))
        cancel.assert_not_called()

    def test_process_bar_waits_for_cancel_before_reversal(self) -> None:
        pending = {"value": True}
        enter = Mock()
        state = SimpleNamespace(
            signal=SimpleNamespace(update=lambda _: "SHORT"),
            _cancel_conflicting_orders=lambda _: pending["value"],
            _enter=enter,
        )
        bar = SimpleNamespace(close=SimpleNamespace(as_double=lambda: 101.0))
        CmoWmaDualMovingAverage._process_bar(state, bar, allow_orders=True)
        enter.assert_not_called()
        pending["value"] = False
        CmoWmaDualMovingAverage._process_bar(state, bar, allow_orders=True)
        enter.assert_called_once_with("SHORT", 101.0)

    def test_real_submitted_and_pending_update_orders_are_cancelled(self) -> None:
        trader = TraderId("T-001")
        strategy = StrategyId("S-001")
        instrument = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        client = ClientOrderId("O-001")
        account = AccountId("BINANCE-001")
        opening = MarketOrder(trader, strategy, instrument, client, OrderSide.BUY, Quantity.from_str("1"), UUID4(), 1)
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id=instrument), id=strategy,
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            cache=SimpleNamespace(orders_open=lambda **_: [], orders_inflight=lambda **_: [opening]),
            cancel_order=Mock(),
        )
        opening.apply(OrderSubmitted(trader, strategy, instrument, client, account, UUID4(), 2, 2))
        self.assertEqual(opening.status, OrderStatus.SUBMITTED)
        self.assertTrue(opening.is_inflight)
        self.assertTrue(CmoWmaDualMovingAverage._cancel_conflicting_orders(state, "SHORT"))
        state.cancel_order.assert_called_once_with(opening)
        state.cancel_order.reset_mock()
        opening.apply(OrderPendingUpdate(trader, strategy, instrument, client, None, account, UUID4(), 3, 3))
        self.assertEqual(opening.status, OrderStatus.PENDING_UPDATE)
        self.assertTrue(opening.is_inflight)
        self.assertTrue(CmoWmaDualMovingAverage._cancel_conflicting_orders(state, "SHORT"))
        state.cancel_order.assert_called_once_with(opening)

    def test_zone_signal_persists_until_opposite_zone(self) -> None:
        signal = CmoWmaSignal(
            length=2,
            length_wma=2,
            buy_zone=60.0,
            sell_zone=-60.0,
            reverse=False,
        )
        sides = [signal.update(close) for close in [1.0, 2.0, 3.0, 3.0, 3.0, 2.0, 1.0]]
        self.assertEqual(sides[3], "LONG")
        self.assertEqual(sides[4], "LONG")
        self.assertEqual(sides[-1], "SHORT")

    def test_reverse_flips_the_source_position(self) -> None:
        signal = CmoWmaSignal(
            length=1,
            length_wma=1,
            buy_zone=60.0,
            sell_zone=-60.0,
            reverse=True,
        )
        self.assertIsNone(signal.update(1.0))
        self.assertEqual(signal.update(2.0), "SHORT")
        self.assertEqual(signal.update(1.0), "LONG")


class ConfigurationTest(unittest.TestCase):
    def test_config_class_defaults_match_fmz_source(self) -> None:
        config = CmoWmaDualMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        self.assertEqual(config.length, 9)
        self.assertEqual(config.length_wma, 9)
        self.assertEqual(config.buy_zone, 60.0)
        self.assertEqual(config.sell_zone, -60.0)
        self.assertFalse(config.reverse)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = CmoWmaDualMovingAverageConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        self.assertEqual(config.bar_type.spec.timedelta, requested.spec.timedelta)
        self.assertLess(config.sell_zone, config.buy_zone)
        self.assertGreaterEqual(config.warmup_days * 24, config.length + config.length_wma)


if __name__ == "__main__":
    unittest.main()
