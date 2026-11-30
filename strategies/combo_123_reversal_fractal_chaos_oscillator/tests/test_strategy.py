import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.combo_123_reversal_fractal_chaos_oscillator import (
    Combo123ReversalFractalChaosOscillator,
    Combo123ReversalFractalChaosOscillatorConfig,
)
from strategies.combo_123_reversal_fractal_chaos_oscillator.strategy import _ComboSignals


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = Combo123ReversalFractalChaosOscillatorConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            initial_capital=100_000.0,
            leverage=1.0,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=15,
            k_smoothing=1,
            d_length=3,
            level=50,
            pattern=1,
            reverse=False,
        )
        self.assertEqual(int(config.length), 15)
        self.assertEqual(int(config.k_smoothing), 1)
        self.assertEqual(int(config.d_length), 3)
        self.assertEqual(int(config.level), 50)
        self.assertEqual(int(config.pattern), 1)
        self.assertFalse(config.reverse)

    def test_reversal_and_fco_states_must_agree(self) -> None:
        signals = _ComboSignals(3, 1, 2, 50.0, 1, False)
        signals.reversal_position = 1
        signals.fco_position = -1
        values = [
            (10.0, 7.0, 8.0),
            (12.0, 8.0, 11.0),
            (15.0, 9.0, 14.0),
            (11.0, 8.0, 10.0),
            (10.0, 7.0, 9.0),
        ]
        result = None
        for high, low, close in values:
            result = signals.update(high, low, close)
        self.assertEqual(signals.fco_position, 1)
        self.assertEqual(result, 1)

    def test_reverse_only_inverts_nonzero_combo_signal(self) -> None:
        signals = _ComboSignals(1, 1, 1, 50.0, 1, True)
        signals.reversal_position = 1
        signals.fco_position = 1
        for high, low, close in [
            (10.0, 7.0, 8.0),
            (12.0, 8.0, 11.0),
            (15.0, 9.0, 14.0),
            (11.0, 8.0, 10.0),
        ]:
            result = signals.update(high, low, close)
        self.assertEqual(result, -1)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = Combo123ReversalFractalChaosOscillatorConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(int(config.warmup_days) * 24, int(config.length))
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_values["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_values["bar_type"])

    def test_package_exports_concrete_strategy_types(self) -> None:
        self.assertTrue(issubclass(Combo123ReversalFractalChaosOscillator, object))
        self.assertTrue(issubclass(Combo123ReversalFractalChaosOscillatorConfig, object))

    def test_v3_runtime_contract_fields(self) -> None:
        """验证默认 preset 提供 V3 公共 sizing 字段。"""
        preset = json.loads((Path(__file__).parents[1] / "configs" / "default.json").read_text())
        for field in ("initial_capital", "leverage", "order_fraction", "max_total_exposure_fraction", "max_equivalent_leverage"):
            self.assertIn(field, preset["strategy"])
        self.assertNotIn("notional_fraction", preset["strategy"])

    def test_reversal_waits_for_flat_pending_and_sizing_retry(self) -> None:
        """挂单时不动作，旧仓只平，flat 后仍可重试开仓。"""
        from types import SimpleNamespace

        state = {"short": True, "pending": True, "allow_entry": False}
        actions = []
        fake = SimpleNamespace(
            instrument=object(),
            signal_bar_type="signal",
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            _advance=lambda bar, *, trade: 1,
            _has_pending=lambda: state["pending"],
            _cancel_stale_open_orders=lambda desired: None,
            portfolio=SimpleNamespace(
                is_net_long=lambda _: False,
                is_net_short=lambda _: state["short"],
            ),
            close_all_positions=lambda instrument_id, *, reduce_only: actions.append(("close", reduce_only)),
            _enter=lambda side, price: actions.append(("entry", side)) if state["allow_entry"] else None,
        )
        bar = SimpleNamespace(bar_type="signal", close=SimpleNamespace(as_double=lambda: 100.0))
        Combo123ReversalFractalChaosOscillator.on_bar(fake, bar)
        self.assertEqual(actions, [])
        state["pending"] = False
        Combo123ReversalFractalChaosOscillator.on_bar(fake, bar)
        self.assertEqual(actions, [("close", True)])
        state["short"] = False  # 平仓成交，首次 sizing 拒绝。
        Combo123ReversalFractalChaosOscillator.on_bar(fake, bar)
        self.assertEqual(actions, [("close", True)])
        state["allow_entry"] = True
        Combo123ReversalFractalChaosOscillator.on_bar(fake, bar)
        self.assertEqual(actions[-1][0], "entry")



    def test_stale_open_order_cancel_waits_and_preserves_exit(self) -> None:
        """异步撤旧开仓单；目标变向/归零不撤 reduce-only 退出单。"""
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderSide

        state = {"long": False, "short": False}
        orders = []
        cancelled = []
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            id="strategy",
            portfolio=SimpleNamespace(
                is_net_long=lambda _: state["long"],
                is_net_short=lambda _: state["short"],
            ),
            cache=SimpleNamespace(
                orders_open=lambda **_: orders[:],
                orders_inflight=lambda **_: orders[:],
            ),
            cancel_order=lambda order: (cancelled.append(order), setattr(order, "is_pending_cancel", True)),
        )
        old_buy = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False, is_pending_cancel=False, is_closed=False, is_inflight=False)
        exit_sell = SimpleNamespace(side=OrderSide.SELL, is_reduce_only=True, is_pending_cancel=False, is_closed=False, is_inflight=False)
        orders[:] = [old_buy, exit_sell]
        Combo123ReversalFractalChaosOscillator._cancel_stale_open_orders(fake, -1)
        self.assertEqual(cancelled, [old_buy])
        self.assertFalse(exit_sell.is_pending_cancel)
        Combo123ReversalFractalChaosOscillator._cancel_stale_open_orders(fake, -1)
        self.assertEqual(cancelled, [old_buy])  # 撤单确认前不得重复请求。
        orders.remove(old_buy)
        self.assertTrue(Combo123ReversalFractalChaosOscillator._has_pending(fake))  # 退出单仍需等待。
        orders.clear()
        self.assertFalse(Combo123ReversalFractalChaosOscillator._has_pending(fake))

        # 目标归零只撤新增开仓；同向开仓仍保留；旧仓反向时同侧挂单也须撤。
        flat_buy = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False, is_pending_cancel=False, is_closed=False, is_inflight=False)
        orders.append(flat_buy)
        Combo123ReversalFractalChaosOscillator._cancel_stale_open_orders(fake, 1)
        self.assertEqual(cancelled, [old_buy])
        state["short"] = True
        Combo123ReversalFractalChaosOscillator._cancel_stale_open_orders(fake, 1)
        self.assertEqual(cancelled, [old_buy, flat_buy])
        orders.clear()
        inflight = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False, is_pending_cancel=False, is_closed=False, is_inflight=True)
        orders.append(inflight)
        Combo123ReversalFractalChaosOscillator._cancel_stale_open_orders(fake, 0)
        self.assertEqual(cancelled, [old_buy, flat_buy, inflight])  # 在途但未撤单的订单也可请求取消。
        Combo123ReversalFractalChaosOscillator._cancel_stale_open_orders(fake, 0)
        self.assertEqual(cancelled, [old_buy, flat_buy, inflight])  # 已请求撤单后不重复取消。


    def test_real_nautilus_inflight_order_statuses(self) -> None:
        """真实 SUBMITTED/PENDING_UPDATE 可撤；PENDING_CANCEL/终态跳过。"""
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderStatus
        from nautilus_trader.test_kit.stubs.events import TestEventStubs
        from nautilus_trader.test_kit.stubs.execution import TestExecStubs

        submitted = TestExecStubs.market_order()
        submitted.apply(TestEventStubs.order_submitted(submitted))
        updating = TestExecStubs.market_order()
        updating.apply(TestEventStubs.order_submitted(updating))
        updating.apply(TestEventStubs.order_accepted(updating))
        updating.apply(TestEventStubs.order_pending_update(updating))
        canceling = TestExecStubs.market_order()
        canceling.apply(TestEventStubs.order_submitted(canceling))
        canceling.apply(TestEventStubs.order_accepted(canceling))
        canceling.apply(TestEventStubs.order_pending_cancel(canceling))
        closed = TestExecStubs.market_order()
        closed.apply(TestEventStubs.order_submitted(closed))
        closed.apply(TestEventStubs.order_accepted(closed))
        closed.apply(TestEventStubs.order_canceled(closed))
        self.assertEqual((submitted.status, updating.status, canceling.status),
                         (OrderStatus.SUBMITTED, OrderStatus.PENDING_UPDATE, OrderStatus.PENDING_CANCEL))
        self.assertTrue(submitted.is_inflight and updating.is_inflight and canceling.is_inflight)
        self.assertTrue(closed.is_closed)

        orders = [submitted, updating, canceling, closed]
        cancelled = []
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id=submitted.instrument_id),
            id=submitted.strategy_id,
            portfolio=SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: False),
            cache=SimpleNamespace(orders_open=lambda **_: orders[:], orders_inflight=lambda **_: orders[:]),
            cancel_order=cancelled.append,
        )
        Combo123ReversalFractalChaosOscillator._cancel_stale_open_orders(fake, -1)
        self.assertEqual(cancelled, [submitted, updating])


if __name__ == "__main__":
    unittest.main()
