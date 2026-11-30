from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from strategies.combo_123_reversal_atr_trailing_stop import __all__
from strategies.combo_123_reversal_atr_trailing_stop.strategy import ComboReversalAtrConfig
from strategies.combo_123_reversal_atr_trailing_stop.strategy import ComboReversalAtrStrategy
from strategies.combo_123_reversal_atr_trailing_stop.strategy import RollingSma
from strategies.combo_123_reversal_atr_trailing_stop.strategy import combine_positions
from strategies.combo_123_reversal_atr_trailing_stop.strategy import reversal_transition
from strategies.combo_123_reversal_atr_trailing_stop.strategy import trailing_stop_transition


class SignalTest(unittest.TestCase):
    def test_rolling_sma_waits_for_a_complete_window(self) -> None:
        indicator = RollingSma(3)
        self.assertIsNone(indicator.update(3.0))
        self.assertIsNone(indicator.update(6.0))
        self.assertEqual(indicator.update(9.0), 6.0)

    def test_reversal_defaults_preserve_source_direction(self) -> None:
        long_side = reversal_transition(0, 9.0, 10.0, 11.0, 60.0, 70.0, 50.0)
        short_side = reversal_transition(0, 11.0, 10.0, 9.0, 40.0, 30.0, 50.0)
        self.assertEqual(long_side, 1)
        self.assertEqual(short_side, -1)

    def test_reversal_state_persists_without_a_new_signal(self) -> None:
        side = reversal_transition(1, 10.0, 10.0, 10.0, 50.0, 50.0, 50.0)
        self.assertEqual(side, 1)

    def test_trailing_stop_crosses_and_moves_recursively(self) -> None:
        side, stop = trailing_stop_transition(0, 95.0, 105.0, 100.0, 5.0)
        self.assertEqual((side, stop), (1, 100.0))
        side, stop = trailing_stop_transition(side, 105.0, 110.0, stop, 5.0)
        self.assertEqual((side, stop), (1, 105.0))
        side, stop = trailing_stop_transition(side, 110.0, 100.0, stop, 5.0)
        self.assertEqual((side, stop), (-1, 105.0))

    def test_combination_flattens_disagreement_and_can_reverse(self) -> None:
        self.assertEqual(combine_positions(1, 1, False), 1)
        self.assertEqual(combine_positions(1, -1, False), 0)
        self.assertEqual(combine_positions(1, 1, True), -1)


class PackageTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = ComboReversalAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            initial_capital=100000,
            order_fraction=0.3,
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            atr_period=5,
            atr_multiplier=3.5,
            reverse=False,
            warmup_days=2,
            trade_start_ns=1779408000000000000,
        )
        self.assertEqual(config.length, 14)
        self.assertEqual(config.k_smoothing, 1)
        self.assertEqual(config.d_length, 3)
        self.assertEqual(config.level, 50.0)
        self.assertEqual(config.atr_period, 5)
        self.assertEqual(config.atr_multiplier, 3.5)
        self.assertFalse(config.reverse)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = ComboReversalAtrConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            initial_capital=100000,
            order_fraction=0.3,
            length=strategy["length"],
            k_smoothing=strategy["k_smoothing"],
            d_length=strategy["d_length"],
            level=strategy["level"],
            atr_period=strategy["atr_period"],
            atr_multiplier=strategy["atr_multiplier"],
            reverse=strategy["reverse"],
            warmup_days=strategy["warmup_days"],
            trade_start_ns=strategy["trade_start_ns"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            strategy["bar_type"],
        )
        self.assertGreaterEqual(config.warmup_days * 24, config.length + config.d_length)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["ComboReversalAtrConfig", "ComboReversalAtrStrategy"])

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("combo_123_reversal_atr_trailing_stop", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(resolved.strategy_cls.__name__, "ComboReversalAtrStrategy")
        self.assertEqual(resolved.config_cls.__name__, "ComboReversalAtrConfig")

    def test_atr_exit_survives_unavailable_sizing_snapshot(self) -> None:
        instrument_id = "SOLUSDT-PERP.BINANCE"
        close_positions = Mock()
        cache = SimpleNamespace(orders_open=Mock(return_value=[]), orders_inflight=Mock(return_value=[]))
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id=instrument_id),
            id="strategy",
            signals=SimpleNamespace(update=Mock(return_value=0)),
            _current_side=Mock(return_value=1),
            cache=cache,
            close_all_positions=close_positions,
            cancel_order=Mock(),
            _has_pending_orders=lambda price: ComboReversalAtrStrategy._has_pending_orders(state, price),
            _target_quantity=Mock(),
            _submit_market_order=Mock(),
        )
        bar = SimpleNamespace(
            high=SimpleNamespace(as_double=lambda: 110.0),
            low=SimpleNamespace(as_double=lambda: 90.0),
            close=SimpleNamespace(as_double=lambda: 95.0),
        )
        with patch(
            "strategies.combo_123_reversal_atr_trailing_stop.strategy.sizing_snapshot",
            side_effect=RuntimeError("snapshot unavailable"),
        ) as snapshot:
            self.assertTrue(ComboReversalAtrStrategy._has_pending_orders(state, 95.0))
            ComboReversalAtrStrategy._process_bar(state, bar, allow_orders=True)
        close_positions.assert_called_once_with(instrument_id, reduce_only=True)
        snapshot.assert_called_once_with(state, 95.0)
        state._target_quantity.assert_not_called()

    def test_pending_exit_prevents_duplicate_and_pending_entry_is_cancelled(self) -> None:
        entry = SimpleNamespace(is_reduce_only=False, side=OrderSide.BUY, is_pending_cancel=False, is_inflight=False, is_closed=False)
        exit_order = SimpleNamespace(is_reduce_only=True)
        cache = SimpleNamespace(orders_open=Mock(return_value=[entry]), orders_inflight=Mock(return_value=[exit_order]))
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id="SOLUSDT-PERP.BINANCE"),
            id="strategy",
            signals=SimpleNamespace(update=Mock(return_value=-1)),
            _current_side=Mock(return_value=1),
            cache=cache,
            close_all_positions=Mock(),
            cancel_order=Mock(),
        )
        price = SimpleNamespace(as_double=lambda: 95.0)
        bar = SimpleNamespace(high=price, low=price, close=price)
        ComboReversalAtrStrategy._process_bar(state, bar, allow_orders=True)
        state.cancel_order.assert_called_once_with(entry)
        state.close_all_positions.assert_not_called()

        cache.orders_inflight.return_value = []
        state.cancel_order.reset_mock()
        ComboReversalAtrStrategy._process_bar(state, bar, allow_orders=True)
        state.cancel_order.assert_called_once_with(entry)
        state.close_all_positions.assert_not_called()

        cache.orders_open.return_value = []
        ComboReversalAtrStrategy._process_bar(state, bar, allow_orders=True)
        state.close_all_positions.assert_called_once_with("SOLUSDT-PERP.BINANCE", reduce_only=True)

    def test_zero_target_cancels_flat_pending_opening(self) -> None:
        opening = SimpleNamespace(is_reduce_only=False, side=OrderSide.BUY, is_pending_cancel=False, is_inflight=False, is_closed=False)
        orders = [opening]
        state = SimpleNamespace(
            config=SimpleNamespace(instrument_id="SOLUSDT-PERP.BINANCE"), id="strategy",
            signals=SimpleNamespace(update=Mock(return_value=0)), _current_side=Mock(return_value=0),
            cache=SimpleNamespace(orders_open=lambda **_: orders, orders_inflight=lambda **_: []),
            cancel_order=Mock(), close_all_positions=Mock(), _target_quantity=Mock(),
        )
        price = SimpleNamespace(as_double=lambda: 95.0)
        bar = SimpleNamespace(high=price, low=price, close=price)
        ComboReversalAtrStrategy._process_bar(state, bar, allow_orders=True)
        state.cancel_order.assert_called_once_with(opening)
        state._target_quantity.assert_not_called()
        opening.is_inflight = True  # SUBMITTED/PENDING_UPDATE 不能被当成不可撤。
        state.cancel_order.reset_mock()
        ComboReversalAtrStrategy._process_bar(state, bar, allow_orders=True)
        state.cancel_order.assert_called_once_with(opening)
        opening.is_closed = True
        state.cancel_order.reset_mock()
        ComboReversalAtrStrategy._process_bar(state, bar, allow_orders=True)
        state.cancel_order.assert_not_called()
        orders.clear()
        ComboReversalAtrStrategy._process_bar(state, bar, allow_orders=True)
        state.close_all_positions.assert_not_called()


if __name__ == "__main__":
    unittest.main()
