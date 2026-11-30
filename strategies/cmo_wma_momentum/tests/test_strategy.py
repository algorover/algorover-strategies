import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.cmo_wma_momentum import CmoWmaMomentum, CmoWmaMomentumConfig
from strategies.cmo_wma_momentum.strategy import CmoWmaSignalState, cmo_value
from strategies.cmo_wma_momentum.strategy import weighted_moving_average


class CmoWmaMomentumTests(unittest.TestCase):
    def test_flip_waits_for_flat_and_pending_orders(self):
        held = {"short": True}
        pending = {"value": False}
        close = Mock()
        enter = Mock(return_value=True)
        state = SimpleNamespace(
            signal_bar_type="bar", instrument=object(),
            config=SimpleNamespace(instrument_id="market"),
            _pending_flip=None,
            _signals=SimpleNamespace(update=lambda _: 1),
            _cancel_conflicting_orders=lambda _: pending["value"],
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: held["short"]),
            close_all_positions=close, _enter=enter,
        )
        bar = SimpleNamespace(bar_type="bar", close=SimpleNamespace(as_double=lambda: 100.0))
        CmoWmaMomentum.on_bar(state, bar)
        close.assert_called_once_with("market", reduce_only=True)
        enter.assert_not_called()
        pending["value"] = True
        CmoWmaMomentum.on_bar(state, bar)
        enter.assert_not_called()
        pending["value"] = False
        held["short"] = False
        CmoWmaMomentum.on_bar(state, bar)
        enter.assert_called_once()
        self.assertIsNone(state._pending_flip)

    def test_opposite_opening_is_cancelled_before_exit(self):
        opening = SimpleNamespace(
            is_reduce_only=False, side=OrderSide.BUY,
            is_pending_cancel=False, is_inflight=False, is_closed=False,
        )
        exit_order = SimpleNamespace(is_reduce_only=True)
        orders = [opening, exit_order]
        cancel = Mock()
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id="market"), id="strategy",
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            cache=SimpleNamespace(orders_open=lambda **_: orders, orders_inflight=lambda **_: []),
            cancel_order=cancel,
        )
        self.assertTrue(CmoWmaMomentum._cancel_conflicting_orders(state, -1))
        cancel.assert_called_once_with(opening)
        orders.clear()
        self.assertFalse(CmoWmaMomentum._cancel_conflicting_orders(state, -1))
        opening.is_inflight = True  # SUBMITTED/PENDING_UPDATE 仍可撤销。
        orders.append(opening)
        cancel.reset_mock()
        self.assertTrue(CmoWmaMomentum._cancel_conflicting_orders(state, -1))
        cancel.assert_called_once_with(opening)
        opening.is_closed = True
        cancel.reset_mock()
        self.assertTrue(CmoWmaMomentum._cancel_conflicting_orders(state, -1))
        cancel.assert_not_called()

    def test_source_defaults_construct_explicitly(self):
        config = CmoWmaMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
            cmo_length=9,
            wma_length=9,
            reverse=False,
        )
        strategy = CmoWmaMomentum(config)
        self.assertEqual(strategy.config.cmo_length, 9)
        self.assertEqual(strategy.config.wma_length, 9)
        self.assertFalse(strategy.config.reverse)

    def test_cmo_matches_source_normalization(self):
        self.assertEqual(cmo_value((1.0, 2.0, 4.0), 2), 100.0)
        self.assertAlmostEqual(cmo_value((4.0, 2.0, 3.0), 2), -100.0 / 3.0)
        self.assertIsNone(cmo_value((2.0, 2.0, 2.0), 2))

    def test_wma_assigns_largest_weight_to_newest_value(self):
        self.assertAlmostEqual(weighted_moving_average((1.0, 2.0, 4.0)), 17.0 / 6.0)

    def test_signal_uses_short_for_equality_and_supports_reverse(self):
        normal = CmoWmaSignalState(cmo_length=1, wma_length=1)
        reverse = CmoWmaSignalState(cmo_length=1, wma_length=1, reverse=True)
        self.assertIsNone(normal.update(1.0))
        self.assertEqual(normal.update(2.0), -1)
        self.assertIsNone(reverse.update(1.0))
        self.assertEqual(reverse.update(2.0), 1)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = CmoWmaMomentumConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            initial_capital=100000,
            order_fraction=0.3,
            cmo_length=strategy_data["cmo_length"],
            wma_length=strategy_data["wma_length"],
            reverse=strategy_data["reverse"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertGreaterEqual(config.warmup_days, config.cmo_length + config.wma_length)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("cmo_wma_momentum", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, CmoWmaMomentum)
        self.assertIs(descriptor.config_cls, CmoWmaMomentumConfig)


if __name__ == "__main__":
    unittest.main()
