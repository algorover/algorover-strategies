from __future__ import annotations

import json
import unittest
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.squeeze_momentum.strategy import SqueezeMomentum
from strategies.squeeze_momentum.strategy import SqueezeMomentumConfig
from strategies.squeeze_momentum.strategy import SqueezeMomentumState
from strategies.squeeze_momentum.strategy import trade_action
from strategies.squeeze_momentum.strategy import linear_regression_last
from strategies.squeeze_momentum.strategy import next_trailing_stop
from strategies.squeeze_momentum.strategy import risk_size_multiplier
from strategies.squeeze_momentum.strategy import signal_direction
from strategies.squeeze_momentum.strategy import squeeze_on
from strategies.squeeze_momentum.strategy import squeeze_released


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
MINUTE_BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
STRATEGY_ROOT = Path(__file__).resolve().parents[1]
STRATEGIES_ROOT = Path(__file__).resolve().parents[2]


class FakeBar:
    def __init__(
        self,
        bar_type: BarType,
        *,
        open_price: float = 99.0,
        high: float = 101.0,
        low: float = 98.0,
        close: float = 100.0,
        ts_event: int = 1,
    ) -> None:
        self.bar_type = bar_type
        self.open = SimpleNamespace(as_double=Mock(return_value=open_price))
        self.high = SimpleNamespace(as_double=Mock(return_value=high))
        self.low = SimpleNamespace(as_double=Mock(return_value=low))
        self.close = SimpleNamespace(as_double=Mock(return_value=close))
        self.ts_event = ts_event


def make_config(**overrides) -> SqueezeMomentumConfig:
    values = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    values.update(overrides)
    return SqueezeMomentumConfig(**values)


class AdapterConfigTests(unittest.TestCase):
    def test_default_preset_json_contract(self) -> None:
        preset = json.loads(
            (STRATEGY_ROOT / "configs" / "default.json").read_text(encoding="utf-8"),
        )
        self.assertEqual(
            preset["strategy"],
            {
                "instrument_id": "ETHUSDT-PERP.BINANCE",
                "bar_type": "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
                "signal_bar_spec": "1-HOUR-LAST-INTERNAL",
                "bollinger_period": 20,
                "bollinger_k": 2.0,
                "keltner_period": 20,
                "keltner_k": 1.5,
                "momentum_period": 20,
                "trend_ema_period": 100,
                "atr_period": 14,
                "atr_multiple": 2.0,
                "risk_fraction": 0.01,
                "allow_long": True,
                "allow_short": True,
                "warmup_days": 6,
                "initial_capital": 10000.0,
                "leverage": 1.0,
                "order_fraction": 0.95,
                "max_equivalent_leverage": 10.0,
                "max_total_exposure_fraction": 1.0,
            },
        )
        backtest = preset["backtest"]
        self.assertEqual(
            backtest["markets"],
            [
                {
                    "instrument_id": "ETHUSDT-PERP.BINANCE",
                    "bar_type": "ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
                    "venue": "BINANCE",
                    "data_type": "bars",
                },
            ],
        )
        self.assertEqual(
            backtest["venues"]["BINANCE"],
            {
                "starting_balance": 10_000,
                "base_currency": "USDT",
                "account_type": "USDT_FUTURES",
                "oms_type": "NETTING",
                "default_leverage": 1.0,
                # 5 bps market fee plus 2 bps slippage stress, expressed as 7 bps.
                "maker_fee_bps": 7.0,
                "taker_fee_bps": 7.0,
            },
        )
        self.assertTrue(backtest["download"])
        self.assertTrue(backtest["export_artifacts"])

    def test_marketplace_manifest_contract(self) -> None:
        manifest = json.loads(
            (STRATEGY_ROOT / "marketplace.json").read_text(encoding="utf-8"),
        )
        # Version, benchmark and capacity are owned by publication/replay; only identity is pinned.
        self.assertEqual(manifest["slug"], "squeeze-momentum")
        self.assertEqual(manifest["name"], "Squeeze Momentum")
        self.assertIn("BB/KC compression release", manifest["summary"])
        self.assertIn("linear-regression momentum", manifest["summary"])
        # Catalog copy names no benchmark window (doc/strategy-onboarding-standard.md 4.6).
        self.assertIn("locked benchmark run", manifest["description"])
        self.assertEqual(manifest["markets"]["assets"], ["ETH"])
        self.assertEqual(manifest["markets"]["venues"], ["BINANCE"])
        self.assertEqual(manifest["markets"]["data_types"], ["bars"])
        self.assertEqual(manifest["markets"]["timeframes"], ["1-hour"])

    def test_defaults_and_frozen_contract(self) -> None:
        config = make_config()
        self.assertEqual(config.signal_bar_spec, "1-HOUR-LAST-INTERNAL")
        self.assertEqual(
            (
                config.bollinger_period,
                config.bollinger_k,
                config.keltner_period,
                config.keltner_k,
                config.momentum_period,
                config.trend_ema_period,
                config.atr_period,
                config.atr_multiple,
                config.risk_fraction,
                config.allow_long,
                config.allow_short,
                config.warmup_days,
            ),
            (20, 2.0, 20, 1.5, 20, 100, 14, 2.0, 0.01, True, True, 6),
        )
        with self.assertRaises(Exception):
            config.risk_fraction = 0.5  # type: ignore[misc]
        self.assertIsInstance(SqueezeMomentum(config), SqueezeMomentum)

    def test_positive_fields_are_rejected_at_strategy_boundary(self) -> None:
        fields = (
            "bollinger_period",
            "bollinger_k",
            "keltner_period",
            "keltner_k",
            "momentum_period",
            "trend_ema_period",
            "atr_period",
            "atr_multiple",
            "risk_fraction",
            "warmup_days",
        )
        for field in fields:
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    SqueezeMomentum(make_config(**{field: 0}))

    def test_cross_field_constraints_are_rejected_by_strategy(self) -> None:
        invalid = (
            ({"risk_fraction": 1.01}, "risk_fraction"),
            ({"allow_long": False, "allow_short": False}, "allow_long"),
            ({"warmup_days": 4}, "warmup_days"),
        )
        for overrides, message in invalid:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    SqueezeMomentum(make_config(**overrides))

    def test_non_finite_multipliers_and_risk_are_rejected(self) -> None:
        fields = ("bollinger_k", "keltner_k", "atr_multiple", "risk_fraction")
        for field in fields:
            for value in (float("nan"), float("inf")):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        SqueezeMomentum(make_config(**{field: value}))


class AdapterStateTests(unittest.TestCase):
    def test_state_uses_bounded_windows_recursive_ema_and_sma_atr(self) -> None:
        state = SqueezeMomentumState(
            bollinger_period=2,
            bollinger_k=2.0,
            keltner_period=2,
            keltner_k=1.5,
            momentum_period=2,
            trend_ema_period=2,
            atr_period=2,
        )
        self.assertIn("open_price", signature(state.update).parameters)
        self.assertTrue(
            state.update(open_price=9.5, high=11.0, low=9.0, close=10.0, bar_key=1),
        )
        self.assertFalse(
            state.update(open_price=9.5, high=11.0, low=9.0, close=10.0, bar_key=1),
        )
        state.update(open_price=10.0, high=13.0, low=10.0, close=12.0, bar_key=2)
        state.update(open_price=12.0, high=14.0, low=12.0, close=13.0, bar_key=3)
        self.assertEqual(list(state.opens), [10.0, 12.0])
        self.assertTrue(
            all(len(window) == 2 for window in (state.opens, state.highs, state.lows, state.closes)),
        )
        self.assertAlmostEqual(state.trend_ema, 12.444444444444445)
        self.assertAlmostEqual(state.atr, 2.5)

    def test_first_valid_momentum_has_no_previous_value_or_entry_signal(self) -> None:
        state = SqueezeMomentumState(
            bollinger_period=2,
            bollinger_k=2.0,
            keltner_period=2,
            keltner_k=1.5,
            momentum_period=2,
            trend_ema_period=2,
            atr_period=1,
        )
        for key, close in enumerate((10.0, 12.0, 14.0), 1):
            state.update(
                open_price=close - 0.5,
                high=close + 1.0,
                low=close - 1.0,
                close=close,
                bar_key=key,
            )
        state.released = True

        self.assertIsNone(state.previous_momentum)
        self.assertIsNone(
            state.entry_direction(close=14.0, allow_long=True, allow_short=True),
        )
        state.update(open_price=15.5, high=17.0, low=15.0, close=16.0, bar_key=4)
        state.released = True
        self.assertEqual(
            state.entry_direction(close=16.0, allow_long=True, allow_short=True),
            "LONG",
        )

    def test_trade_action_blocks_entries_and_maps_sides(self) -> None:
        common = {
            "close": 100.0,
            "bar_high": 101.0,
            "bar_low": 99.0,
            "stop_price": None,
            "momentum": 2.0,
            "entry_direction": "LONG",
        }
        self.assertIsNone(trade_action(position="FLAT", pending_orders=True, **common))
        self.assertEqual(trade_action(position="FLAT", pending_orders=False, **common), "BUY")
        self.assertEqual(
            trade_action(
                position="FLAT",
                pending_orders=False,
                **(common | {"entry_direction": "SHORT", "momentum": -2.0}),
            ),
            "SELL",
        )

    def test_trade_action_exits_on_stop_or_momentum_zero_cross(self) -> None:
        self.assertEqual(
            trade_action(
                position="LONG",
                pending_orders=False,
                close=95.0,
                bar_high=100.0,
                bar_low=95.0,
                stop_price=96.0,
                momentum=1.0,
                entry_direction=None,
            ),
            "EXIT",
        )
        self.assertEqual(
            trade_action(
                position="LONG",
                pending_orders=False,
                close=100.0,
                bar_high=101.0,
                bar_low=99.0,
                stop_price=96.0,
                momentum=-0.01,
                entry_direction=None,
            ),
            "EXIT",
        )
        self.assertEqual(
            trade_action(
                position="SHORT",
                pending_orders=False,
                close=105.0,
                bar_high=105.0,
                bar_low=100.0,
                stop_price=104.0,
                momentum=-1.0,
                entry_direction=None,
            ),
            "EXIT",
        )

    def test_on_bar_initializes_missing_stop_and_reduces_existing_position(self) -> None:
        price = SimpleNamespace(as_double=Mock(return_value=100.0))
        bar = SimpleNamespace(bar_type=BAR_TYPE, close=price, high=price, low=price)
        state = SimpleNamespace(
            ready=True,
            atr=2.0,
            momentum=-0.01,
            entry_direction=Mock(return_value=None),
        )
        adapter = SimpleNamespace(
            config=make_config(),
            signal_bar_type=BAR_TYPE,
            composite_bar_type=None,
            instrument=object(),
            _indicator_state=state,
            _stop_price=None,
            _update_state=Mock(return_value=True),
            cache=SimpleNamespace(
                orders_open=Mock(return_value=[]),
                orders_inflight=Mock(return_value=[]),
                positions_open=Mock(return_value=[SimpleNamespace(avg_px_open=100.0)]),
            ),
            portfolio=SimpleNamespace(
                is_net_long=Mock(return_value=True),
                is_net_short=Mock(return_value=False),
            ),
            id=object(),
            close_all_positions=Mock(),
            _enter=Mock(),
        )

        SqueezeMomentum.on_bar(adapter, bar)

        adapter.close_all_positions.assert_called_once_with(INSTRUMENT, reduce_only=True)

    def test_on_bar_exits_long_and_short_on_intrabar_old_stop_breach(self) -> None:
        scenarios = (
            ("LONG", 96.0, FakeBar(BAR_TYPE, high=101.0, low=95.0, close=100.0), 1.0),
            ("SHORT", 104.0, FakeBar(BAR_TYPE, high=105.0, low=99.0, close=100.0), -1.0),
        )
        for position, stop, bar, momentum in scenarios:
            with self.subTest(position=position):
                adapter = SimpleNamespace(
                    config=make_config(),
                    signal_bar_type=BAR_TYPE,
                    composite_bar_type=None,
                    instrument=object(),
                    _indicator_state=SimpleNamespace(
                        ready=True,
                        atr=2.0,
                        momentum=momentum,
                        entry_direction=Mock(return_value=None),
                    ),
                    _stop_price=stop,
                    _update_state=Mock(return_value=True),
                    cache=SimpleNamespace(
                        orders_open=Mock(return_value=[]),
                        orders_inflight=Mock(return_value=[]),
                    ),
                    portfolio=SimpleNamespace(
                        is_net_long=Mock(return_value=position == "LONG"),
                        is_net_short=Mock(return_value=position == "SHORT"),
                    ),
                    id=object(),
                    close_all_positions=Mock(),
                    _enter=Mock(),
                )

                SqueezeMomentum.on_bar(adapter, bar)

                adapter.close_all_positions.assert_called_once_with(INSTRUMENT, reduce_only=True)

    def test_new_trailing_stop_does_not_apply_retroactively_to_current_bar(self) -> None:
        adapter = SimpleNamespace(
            config=make_config(),
            signal_bar_type=BAR_TYPE,
            composite_bar_type=None,
            instrument=object(),
            _indicator_state=SimpleNamespace(
                ready=True,
                atr=5.0,
                momentum=1.0,
                entry_direction=Mock(return_value=None),
            ),
            _stop_price=90.0,
            _update_state=Mock(return_value=True),
            cache=SimpleNamespace(
                orders_open=Mock(return_value=[]),
                orders_inflight=Mock(return_value=[]),
            ),
            portfolio=SimpleNamespace(
                is_net_long=Mock(return_value=True),
                is_net_short=Mock(return_value=False),
            ),
            id=object(),
            close_all_positions=Mock(),
            _enter=Mock(),
        )

        SqueezeMomentum.on_bar(
            adapter,
            FakeBar(BAR_TYPE, high=110.0, low=95.0, close=99.0),
        )

        adapter.close_all_positions.assert_not_called()
        self.assertEqual(adapter._stop_price, 100.0)

    def test_partial_entry_pending_does_not_block_stop_exit_or_repeat_it(self) -> None:
        scenarios = (
            ("LONG", 96.0, FakeBar(BAR_TYPE, high=101.0, low=95.0, close=100.0), 1.0),
            ("SHORT", 104.0, FakeBar(BAR_TYPE, high=105.0, low=99.0, close=100.0), -1.0),
        )
        for position, stop, bar, momentum in scenarios:
            with self.subTest(position=position):
                adapter = SimpleNamespace(
                    config=make_config(),
                    signal_bar_type=BAR_TYPE,
                    composite_bar_type=None,
                    instrument=object(),
                    _indicator_state=SimpleNamespace(
                        ready=True,
                        atr=2.0,
                        momentum=momentum,
                        entry_direction=Mock(return_value=None),
                    ),
                    _stop_price=stop,
                    _entry_order_id="ENTRY",
                    _entry_fill_qty=1.0,
                    _exit_pending=False,
                    _update_state=Mock(return_value=True),
                    cache=SimpleNamespace(
                        orders_open=Mock(return_value=[object()]),
                        orders_inflight=Mock(return_value=[]),
                    ),
                    portfolio=SimpleNamespace(
                        is_net_long=Mock(return_value=position == "LONG"),
                        is_net_short=Mock(return_value=position == "SHORT"),
                    ),
                    id=object(),
                    cancel_all_orders=Mock(),
                    close_all_positions=Mock(),
                    _enter=Mock(),
                )

                SqueezeMomentum.on_bar(adapter, bar)
                SqueezeMomentum.on_bar(adapter, bar)

                adapter.cancel_all_orders.assert_called_once_with(INSTRUMENT)
                adapter.close_all_positions.assert_called_once_with(INSTRUMENT, reduce_only=True)
                self.assertTrue(adapter._exit_pending)

    def test_general_pending_does_not_block_first_exit_but_exit_pending_deduplicates(self) -> None:
        adapter = SimpleNamespace(
            config=make_config(),
            signal_bar_type=BAR_TYPE,
            composite_bar_type=None,
            instrument=object(),
            _indicator_state=SimpleNamespace(
                ready=True,
                atr=2.0,
                momentum=1.0,
                entry_direction=Mock(return_value=None),
            ),
            _stop_price=96.0,
            _entry_order_id=None,
            _entry_fill_qty=0.0,
            _exit_pending=False,
            _update_state=Mock(return_value=True),
            cache=SimpleNamespace(
                orders_open=Mock(return_value=[object()]),
                orders_inflight=Mock(return_value=[]),
            ),
            portfolio=SimpleNamespace(
                is_net_long=Mock(return_value=True),
                is_net_short=Mock(return_value=False),
            ),
            id=object(),
            cancel_all_orders=Mock(),
            close_all_positions=Mock(),
            _enter=Mock(),
        )
        bar = FakeBar(BAR_TYPE, high=101.0, low=95.0, close=100.0)

        SqueezeMomentum.on_bar(adapter, bar)
        SqueezeMomentum.on_bar(adapter, bar)

        adapter.cancel_all_orders.assert_not_called()
        adapter.close_all_positions.assert_called_once_with(INSTRUMENT, reduce_only=True)

    def test_interrupted_exit_retries_when_position_remains_without_pending_order(self) -> None:
        for interruption in ("rejected", "canceled", "partial_residual"):
            with self.subTest(interruption=interruption):
                adapter = SimpleNamespace(
                    config=make_config(),
                    signal_bar_type=BAR_TYPE,
                    composite_bar_type=None,
                    instrument=object(),
                    _indicator_state=SimpleNamespace(
                        ready=True,
                        atr=2.0,
                        momentum=1.0,
                        entry_direction=Mock(return_value=None),
                    ),
                    _stop_price=90.0,
                    _entry_order_id=None,
                    _entry_fill_qty=0.0,
                    _exit_pending=True,
                    _update_state=Mock(return_value=True),
                    cache=SimpleNamespace(
                        orders_open=Mock(return_value=[]),
                        orders_inflight=Mock(return_value=[]),
                    ),
                    portfolio=SimpleNamespace(
                        is_net_long=Mock(return_value=True),
                        is_net_short=Mock(return_value=False),
                    ),
                    id=object(),
                    cancel_all_orders=Mock(),
                    close_all_positions=Mock(),
                    _enter=Mock(),
                )

                SqueezeMomentum.on_bar(
                    adapter,
                    FakeBar(BAR_TYPE, high=100.0, low=95.0, close=99.0),
                )

                adapter.close_all_positions.assert_called_once_with(
                    INSTRUMENT,
                    reduce_only=True,
                )
                self.assertTrue(adapter._exit_pending)

    def test_flat_without_pending_clears_entry_and_exit_tracking(self) -> None:
        adapter = SimpleNamespace(
            config=make_config(),
            signal_bar_type=BAR_TYPE,
            composite_bar_type=None,
            instrument=object(),
            _indicator_state=SimpleNamespace(
                ready=True,
                atr=2.0,
                momentum=1.0,
                entry_direction=Mock(return_value=None),
            ),
            _stop_price=96.0,
            _entry_order_id="ENTRY",
            _entry_side=OrderSide.BUY,
            _entry_atr=2.0,
            _entry_fill_qty=1.0,
            _entry_fill_value=100.0,
            _entry_avg_fill=100.0,
            _entry_equity_basis=1_000.0,
            _exit_pending=True,
            _update_state=Mock(return_value=True),
            cache=SimpleNamespace(
                orders_open=Mock(return_value=[]),
                orders_inflight=Mock(return_value=[]),
            ),
            portfolio=SimpleNamespace(
                is_net_long=Mock(return_value=False),
                is_net_short=Mock(return_value=False),
            ),
            id=object(),
            cancel_all_orders=Mock(),
            close_all_positions=Mock(),
            _enter=Mock(),
        )

        SqueezeMomentum.on_bar(adapter, FakeBar(BAR_TYPE))

        self.assertIsNone(adapter._entry_order_id)
        self.assertIsNone(adapter._entry_side)
        self.assertEqual(adapter._entry_fill_qty, 0.0)
        self.assertEqual(adapter._entry_equity_basis, 0.0)
        self.assertFalse(adapter._exit_pending)


class AdapterLifecycleTests(unittest.TestCase):
    def _flat_adapter(self, *, direction: str | None = "LONG") -> SimpleNamespace:
        indicator_state = SimpleNamespace(
            ready=True,
            atr=2.0,
            momentum=1.0,
            entry_direction=Mock(return_value=direction),
        )
        return SimpleNamespace(
            config=make_config(),
            signal_bar_type=BAR_TYPE,
            composite_bar_type=None,
            instrument=object(),
            _indicator_state=indicator_state,
            _stop_price=None,
            _update_state=Mock(return_value=True),
            cache=SimpleNamespace(
                orders_open=Mock(return_value=[]),
                orders_inflight=Mock(return_value=[]),
            ),
            portfolio=SimpleNamespace(
                is_net_long=Mock(return_value=False),
                is_net_short=Mock(return_value=False),
            ),
            id=object(),
            close_all_positions=Mock(),
            _enter=Mock(),
        )

    def test_composite_callbacks_update_the_logical_signal_bar(self) -> None:
        strategy = SqueezeMomentum(make_config(bar_type=MINUTE_BAR_TYPE))
        self.assertIsNotNone(strategy.composite_bar_type)
        bar = FakeBar(strategy.signal_bar_type)
        strategy.instrument = object()  # type: ignore[assignment]
        strategy._update_state = Mock(return_value=True)  # type: ignore[method-assign]

        with patch("strategies.squeeze_momentum.strategy.Bar", FakeBar):
            strategy.on_historical_data(bar)
        strategy.on_bar(bar)

        self.assertEqual(strategy._update_state.call_count, 2)

    def test_open_or_inflight_orders_gate_real_on_bar_entries(self) -> None:
        for pending_method in ("orders_open", "orders_inflight"):
            with self.subTest(pending_method=pending_method):
                adapter = self._flat_adapter()
                getattr(adapter.cache, pending_method).return_value = [object()]

                SqueezeMomentum.on_bar(adapter, FakeBar(BAR_TYPE))

                adapter._enter.assert_not_called()

    def test_on_bar_maps_long_and_short_entries_to_market_order_sides(self) -> None:
        for direction, expected_side in (("LONG", OrderSide.BUY), ("SHORT", OrderSide.SELL)):
            with self.subTest(direction=direction):
                adapter = self._flat_adapter(direction=direction)
                SqueezeMomentum.on_bar(adapter, FakeBar(BAR_TYPE))
                adapter._enter.assert_called_once_with(expected_side, 100.0)

                order = SimpleNamespace(client_order_id="ENTRY")
                entry_adapter = SimpleNamespace(
                    config=make_config(),
                    _indicator_state=SimpleNamespace(atr=2.0),
                    _position_quantity=Mock(return_value="QTY"),
                    order_factory=SimpleNamespace(market=Mock(return_value=order)),
                    submit_order=Mock(),
                    _stop_price=None,
                )
                SqueezeMomentum._enter(entry_adapter, expected_side, 100.0)
                entry_adapter.order_factory.market.assert_called_once_with(
                    instrument_id=INSTRUMENT,
                    order_side=expected_side,
                    quantity="QTY",
                )
                entry_adapter.submit_order.assert_called_once_with(order)
                self.assertIsNone(entry_adapter._stop_price)

    def test_entry_fills_use_weighted_price_and_atr_snapshot_for_stop(self) -> None:
        self.assertIn("on_order_filled", SqueezeMomentum.__dict__)
        order = SimpleNamespace(client_order_id="ENTRY")
        adapter = SimpleNamespace(
            config=make_config(),
            instrument=SimpleNamespace(multiplier=1.0),
            _indicator_state=SimpleNamespace(atr=2.0),
            _position_quantity=Mock(return_value="QTY"),
            order_factory=SimpleNamespace(market=Mock(return_value=order)),
            submit_order=Mock(),
            close_all_positions=Mock(),
            cancel_all_orders=Mock(),
            log=SimpleNamespace(error=Mock()),
            _stop_price=None,
            _entry_equity_basis=1_000.0,
        )
        SqueezeMomentum._enter(adapter, OrderSide.BUY, 95.0)
        first_fill = SimpleNamespace(
            instrument_id=INSTRUMENT,
            client_order_id="ENTRY",
            order_side=OrderSide.BUY,
            last_qty=SimpleNamespace(as_double=Mock(return_value=1.0)),
            last_px=SimpleNamespace(as_double=Mock(return_value=100.0)),
        )
        second_fill = SimpleNamespace(
            instrument_id=INSTRUMENT,
            client_order_id="ENTRY",
            order_side=OrderSide.BUY,
            last_qty=SimpleNamespace(as_double=Mock(return_value=3.0)),
            last_px=SimpleNamespace(as_double=Mock(return_value=104.0)),
        )

        SqueezeMomentum.on_order_filled(adapter, first_fill)
        SqueezeMomentum.on_order_filled(adapter, second_fill)

        self.assertEqual(adapter._entry_fill_qty, 4.0)
        self.assertEqual(adapter._entry_avg_fill, 103.0)
        self.assertEqual(adapter._stop_price, 99.0)
        adapter.close_all_positions.assert_not_called()

    def test_adverse_fill_notional_breach_forces_reduce_only_exit(self) -> None:
        order = SimpleNamespace(client_order_id="ENTRY")
        adapter = SimpleNamespace(
            config=make_config(),
            instrument=SimpleNamespace(multiplier=1.0),
            _indicator_state=SimpleNamespace(atr=2.0),
            _position_quantity=Mock(return_value="QTY"),
            order_factory=SimpleNamespace(market=Mock(return_value=order)),
            submit_order=Mock(),
            close_all_positions=Mock(),
            cancel_all_orders=Mock(),
            log=SimpleNamespace(error=Mock()),
            _stop_price=None,
            _entry_equity_basis=100.0,
        )
        SqueezeMomentum._enter(adapter, OrderSide.BUY, 50.0)
        fill = SimpleNamespace(
            instrument_id=INSTRUMENT,
            client_order_id="ENTRY",
            order_side=OrderSide.BUY,
            last_qty=SimpleNamespace(as_double=Mock(return_value=2.0)),
            last_px=SimpleNamespace(as_double=Mock(return_value=60.0)),
        )

        SqueezeMomentum.on_order_filled(adapter, fill)

        self.assertEqual(adapter._stop_price, 56.0)
        adapter.cancel_all_orders.assert_called_once_with(INSTRUMENT)
        adapter.close_all_positions.assert_called_once_with(INSTRUMENT, reduce_only=True)

    def test_exit_fill_is_not_counted_as_entry_fill(self) -> None:
        adapter = SimpleNamespace(
            config=make_config(),
            instrument=SimpleNamespace(multiplier=1.0),
            _entry_order_id="ENTRY",
            _entry_side=OrderSide.BUY,
            _entry_atr=2.0,
            _entry_fill_qty=1.0,
            _entry_fill_value=100.0,
            _entry_avg_fill=100.0,
            _entry_equity_basis=1_000.0,
            _exit_pending=True,
            _stop_price=96.0,
            close_all_positions=Mock(),
            cancel_all_orders=Mock(),
            log=SimpleNamespace(error=Mock()),
        )
        exit_fill = SimpleNamespace(
            instrument_id=INSTRUMENT,
            client_order_id="EXIT",
            order_side=OrderSide.SELL,
            last_qty=SimpleNamespace(as_double=Mock(return_value=1.0)),
            last_px=SimpleNamespace(as_double=Mock(return_value=110.0)),
        )

        SqueezeMomentum.on_order_filled(adapter, exit_fill)

        self.assertEqual(adapter._entry_fill_qty, 1.0)
        self.assertEqual(adapter._entry_avg_fill, 100.0)

    def test_late_entry_fill_during_exit_recancels_and_covers_latest_position(self) -> None:
        adapter = SimpleNamespace(
            config=make_config(),
            instrument=SimpleNamespace(multiplier=1.0),
            _entry_order_id="ENTRY",
            _entry_side=OrderSide.BUY,
            _entry_atr=2.0,
            _entry_fill_qty=1.0,
            _entry_fill_value=100.0,
            _entry_avg_fill=100.0,
            _entry_equity_basis=1_000.0,
            _exit_pending=True,
            _stop_price=96.0,
            close_all_positions=Mock(),
            cancel_all_orders=Mock(),
            log=SimpleNamespace(error=Mock()),
        )
        late_fill = SimpleNamespace(
            instrument_id=INSTRUMENT,
            client_order_id="ENTRY",
            order_side=OrderSide.BUY,
            last_qty=SimpleNamespace(as_double=Mock(return_value=1.0)),
            last_px=SimpleNamespace(as_double=Mock(return_value=102.0)),
        )

        SqueezeMomentum.on_order_filled(adapter, late_fill)

        self.assertEqual(adapter._entry_fill_qty, 2.0)
        self.assertEqual(adapter._entry_avg_fill, 101.0)
        self.assertEqual(adapter._stop_price, 97.0)
        adapter.cancel_all_orders.assert_called_once_with(INSTRUMENT)
        adapter.close_all_positions.assert_called_once_with(INSTRUMENT, reduce_only=True)

    def test_position_quantity_uses_managed_budget_times_atr_multiplier(self) -> None:
        instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=Mock(return_value=0.5),
        )
        adapter = SimpleNamespace(
            instrument=instrument,
            config=make_config(),
            portfolio=object(),
            cache=object(),
            _indicator_state=SimpleNamespace(atr=50.0),
            log=SimpleNamespace(error=Mock(), warning=Mock()),
        )
        snapshot = SimpleNamespace(
            current_equity=10_000.0, current_gross_exposure=0.0, reserved_open_order_exposure=0.0,
        )

        with patch(
            "strategies.squeeze_momentum.strategy.account_exposure_snapshot",
            return_value=snapshot,
        ):
            quantity = SqueezeMomentum._position_quantity(adapter, 2_000.0, 0.2)

        self.assertEqual(quantity, 0.5)
        # 10_000 x 1 x 1.0 x min(1, 0.01 x 2_000 / (50 x 2)) / (2_000 x 2)
        instrument.make_qty.assert_called_once_with(0.5, round_down=True)
        self.assertEqual(adapter._entry_equity_basis, snapshot.current_equity * adapter.config.max_equivalent_leverage)

    def test_stop_cancels_reduces_and_unsubscribes_actual_subscription(self) -> None:
        composite = SqueezeMomentum(make_config(bar_type=MINUTE_BAR_TYPE)).composite_bar_type
        assert composite is not None
        adapter = SimpleNamespace(
            config=make_config(),
            signal_bar_type=BAR_TYPE,
            composite_bar_type=composite,
            cancel_all_orders=Mock(),
            close_all_positions=Mock(),
            unsubscribe_bars=Mock(),
        )

        SqueezeMomentum.on_stop(adapter)

        adapter.cancel_all_orders.assert_called_once_with(INSTRUMENT)
        adapter.close_all_positions.assert_called_once_with(INSTRUMENT, reduce_only=True)
        adapter.unsubscribe_bars.assert_called_once_with(composite)

    def test_reset_clears_indicator_instrument_and_stop_state(self) -> None:
        indicator_state = SimpleNamespace(reset=Mock())
        adapter = SimpleNamespace(
            _indicator_state=indicator_state,
            instrument=object(),
            _stop_price=95.0,
            _entry_order_id="ENTRY",
            _entry_side=OrderSide.BUY,
            _entry_atr=2.0,
            _entry_fill_qty=3.0,
            _entry_fill_value=300.0,
            _entry_avg_fill=100.0,
            _entry_equity_basis=1_000.0,
        )

        SqueezeMomentum.on_reset(adapter)

        indicator_state.reset.assert_called_once_with()
        self.assertIsNone(adapter.instrument)
        self.assertIsNone(adapter._stop_price)
        self.assertIsNone(adapter._entry_order_id)
        self.assertIsNone(adapter._entry_side)
        self.assertEqual(adapter._entry_atr, 0.0)
        self.assertEqual(adapter._entry_fill_qty, 0.0)
        self.assertEqual(adapter._entry_fill_value, 0.0)
        self.assertEqual(adapter._entry_avg_fill, 0.0)
        self.assertEqual(adapter._entry_equity_basis, 0.0)
        self.assertFalse(adapter._exit_pending)


class SqueezeStateTests(unittest.TestCase):
    def test_squeeze_requires_bollinger_bands_strictly_inside_keltner_channel(self) -> None:
        self.assertTrue(squeeze_on(bb_lower=2.0, bb_upper=8.0, kc_lower=1.0, kc_upper=9.0))
        self.assertFalse(squeeze_on(bb_lower=1.0, bb_upper=8.0, kc_lower=1.0, kc_upper=9.0))
        self.assertFalse(squeeze_on(bb_lower=2.0, bb_upper=9.0, kc_lower=1.0, kc_upper=9.0))

    def test_release_occurs_only_on_true_to_false_transition(self) -> None:
        self.assertTrue(squeeze_released(previous=True, current=False))
        self.assertFalse(squeeze_released(previous=False, current=False))
        self.assertFalse(squeeze_released(previous=True, current=True))
        self.assertFalse(squeeze_released(previous=False, current=True))


class MomentumTests(unittest.TestCase):
    def test_linear_regression_last_returns_terminal_fitted_value(self) -> None:
        self.assertEqual(linear_regression_last([3.0, 3.0, 3.0]), 3.0)
        self.assertEqual(linear_regression_last([1.0, 2.0, 3.0, 4.0]), 4.0)
        self.assertEqual(linear_regression_last([1e308, 1e308]), 1e308)

    def test_linear_regression_last_rejects_invalid_values(self) -> None:
        for values in ([], [1.0], [1.0, float("nan")], [1.0, float("inf")]):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    linear_regression_last(values)

    def test_signal_direction_accepts_confirmed_release_entries(self) -> None:
        self.assertEqual(
            signal_direction(
                released=True,
                current_momentum=2.0,
                previous_momentum=1.0,
                close=101.0,
                ema=100.0,
                allow_long=True,
                allow_short=True,
            ),
            "LONG",
        )
        self.assertEqual(
            signal_direction(
                released=True,
                current_momentum=-2.0,
                previous_momentum=-1.0,
                close=99.0,
                ema=100.0,
                allow_long=True,
                allow_short=True,
            ),
            "SHORT",
        )

    def test_signal_direction_rejects_unconfirmed_or_disabled_entries(self) -> None:
        baseline = {
            "released": True,
            "current_momentum": 2.0,
            "previous_momentum": 1.0,
            "close": 101.0,
            "ema": 100.0,
            "allow_long": True,
            "allow_short": True,
        }
        rejected_changes = (
            {"released": False},
            {"current_momentum": 1.0, "previous_momentum": 1.0},
            {"close": 100.0},
            {"allow_long": False},
            {
                "current_momentum": -2.0,
                "previous_momentum": -1.0,
                "close": 99.0,
                "allow_short": False,
            },
        )
        for changes in rejected_changes:
            with self.subTest(changes=changes):
                self.assertIsNone(signal_direction(**(baseline | changes)))


class RiskManagementTests(unittest.TestCase):
    def test_risk_size_multiplier_uses_smaller_of_risk_and_notional_limits(self) -> None:
        self.assertAlmostEqual(
            risk_size_multiplier(
                price=2_000.0,
                atr=50.0,
                risk_fraction=0.01,
                atr_multiple=2.0,
            ),
            0.2,
        )
        self.assertEqual(
            risk_size_multiplier(
                price=2_000.0,
                atr=1.0,
                risk_fraction=0.50,
                atr_multiple=1.0,
            ),
            1.0,
        )

    def test_risk_size_multiplier_rejects_non_positive_inputs(self) -> None:
        baseline = {
            "price": 2_000.0,
            "atr": 50.0,
            "risk_fraction": 0.01,
            "atr_multiple": 2.0,
        }
        for name in baseline:
            for value in (0.0, -1.0):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        risk_size_multiplier(**(baseline | {name: value}))

    def test_risk_size_multiplier_rejects_non_finite_inputs(self) -> None:
        baseline = {
            "price": 2_000.0,
            "atr": 50.0,
            "risk_fraction": 0.01,
            "atr_multiple": 2.0,
        }
        for name in baseline:
            for value in (float("nan"), float("inf")):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        risk_size_multiplier(**(baseline | {name: value}))

    def test_next_trailing_stop_never_moves_in_an_adverse_direction(self) -> None:
        self.assertEqual(
            next_trailing_stop(
                direction="LONG",
                previous=95.0,
                favorable_price=100.0,
                atr=2.0,
                atr_multiple=2.0,
            ),
            96.0,
        )
        self.assertEqual(
            next_trailing_stop(
                direction="LONG",
                previous=95.0,
                favorable_price=98.0,
                atr=2.0,
                atr_multiple=2.0,
            ),
            95.0,
        )
        self.assertEqual(
            next_trailing_stop(
                direction="SHORT",
                previous=105.0,
                favorable_price=100.0,
                atr=2.0,
                atr_multiple=2.0,
            ),
            104.0,
        )
        self.assertEqual(
            next_trailing_stop(
                direction="SHORT",
                previous=105.0,
                favorable_price=102.0,
                atr=2.0,
                atr_multiple=2.0,
            ),
            105.0,
        )

    def test_next_trailing_stop_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            next_trailing_stop(
                direction="FLAT",  # type: ignore[arg-type]
                previous=95.0,
                favorable_price=100.0,
                atr=2.0,
                atr_multiple=2.0,
            )
        for name in ("atr", "atr_multiple"):
            for value in (0.0, -1.0):
                with self.subTest(name=name, value=value):
                    inputs = {
                        "direction": "LONG",
                        "previous": 95.0,
                        "favorable_price": 100.0,
                        "atr": 2.0,
                        "atr_multiple": 2.0,
                    }
                    with self.assertRaises(ValueError):
                        next_trailing_stop(**(inputs | {name: value}))

    def test_next_trailing_stop_rejects_non_finite_inputs(self) -> None:
        baseline = {
            "direction": "LONG",
            "previous": 95.0,
            "favorable_price": 100.0,
            "atr": 2.0,
            "atr_multiple": 2.0,
        }
        for name in ("previous", "favorable_price", "atr", "atr_multiple"):
            for value in (float("nan"), float("inf")):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        next_trailing_stop(**(baseline | {name: value}))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.squeeze_momentum import strategy as _module
from strategies.squeeze_momentum.strategy import SqueezeMomentum as _Strategy
from strategies.squeeze_momentum.strategy import SqueezeMomentumConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._position_quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "squeeze-momentum"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 1.0, 'max_total_exposure_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'atr_multiple': 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["atr_multiple"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds



def test_atr_multiplier_scales_target_below_the_cap(capsys):
    stub = _sizing_stub()
    snapshot = _NS(current_equity=stub.config.initial_capital, current_gross_exposure=0.0,
                   reserved_open_order_exposure=0.0)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot):
        quantity = _Strategy._position_quantity(stub, 100.0, 0.25)
    event = _event(capsys)
    cfg = _v3_preset()["strategy"]
    assert float(quantity) == pytest.approx(cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] * 0.25 / (100.0 * 2.0), abs=0.01)
    assert event["context"]["strategy_size_multiplier"] == pytest.approx(0.25)


def test_enter_passes_bounded_atr_multiplier_to_sizing():
    from unittest.mock import Mock as _Mock

    stub = _NS(config=_v3_config(), _indicator_state=_NS(atr=2.0),
               _position_quantity=_Mock(return_value=None), log=_NS(warning=_Mock()))
    _Strategy._enter(stub, OrderSide.BUY, 100.0)
    stub._position_quantity.assert_called_once_with(100.0, pytest.approx(0.25))
    stub._indicator_state = _NS(atr=0.1)
    stub._position_quantity.reset_mock()
    _Strategy._enter(stub, OrderSide.BUY, 100.0)
    stub._position_quantity.assert_called_once_with(100.0, 1.0)


def _restart_adapter(*, long=True, positions=None, momentum=1.0):
    from unittest.mock import Mock as _Mock

    return _NS(
        config=_v3_config(), signal_bar_type=_v3_config().bar_type, composite_bar_type=None,
        instrument=object(), id="S-1",
        _indicator_state=_NS(ready=True, atr=2.0, momentum=momentum if long else -momentum,
                             entry_direction=_Mock(return_value=None)),
        _stop_price=None, _exit_pending=False, _entry_order_id=None, _entry_fill_qty=0.0,
        _update_state=_Mock(return_value=True),
        cache=_NS(orders_open=_Mock(return_value=[]), orders_inflight=_Mock(return_value=[]),
                  positions_open=_Mock(return_value=positions or [])),
        portfolio=_NS(is_net_long=_Mock(return_value=long), is_net_short=_Mock(return_value=not long)),
        cancel_all_orders=_Mock(), close_all_positions=_Mock(), _enter=_Mock(),
    )


def _fbar(high, low, close):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type=_v3_config().bar_type, open=f(close), high=f(high), low=f(low), close=f(close), ts_event=1)


def test_restart_rebuilds_atr_stop_from_avg_px_open():
    adapter = _restart_adapter(positions=[_NS(avg_px_open=200.0)])
    _Strategy.on_bar(adapter, _fbar(201.0, 196.01, 199.0))
    adapter.close_all_positions.assert_not_called()
    assert adapter._stop_price >= 196.0  # 200 - 2 x 2, then trailed only upward
    adapter._stop_price = 196.0
    _Strategy.on_bar(adapter, _fbar(201.0, 196.0, 199.0))
    adapter.close_all_positions.assert_called_once()
    assert adapter.close_all_positions.call_args.kwargs == {"reduce_only": True}
    assert adapter._exit_pending


def test_restart_short_rebuilds_stop_above_avg_px_open():
    adapter = _restart_adapter(long=False, positions=[_NS(avg_px_open=100.0)])
    _Strategy.on_bar(adapter, _fbar(104.0, 99.0, 100.0))
    adapter.close_all_positions.assert_called_once()


def test_restart_position_without_record_is_closed_and_latched():
    adapter = _restart_adapter(positions=[])
    _Strategy.on_bar(adapter, _fbar(101.0, 99.0, 100.0))
    adapter.close_all_positions.assert_called_once()
    assert adapter.close_all_positions.call_args.kwargs == {"reduce_only": True}
    assert adapter._exit_pending
    adapter._enter.assert_not_called()


if __name__ == "__main__":
    unittest.main()
