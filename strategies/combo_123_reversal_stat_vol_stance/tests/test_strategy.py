import json
import math
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy as _resolve_strategy
from strategies.combo_123_reversal_stat_vol_stance import Combo123ReversalStatVolStanceConfig
from strategies.combo_123_reversal_stat_vol_stance.strategy import (
    combined_signal,
    reversal123_state,
    stat_vol_state,
)


def _bar(close: float, high: float, low: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )



def resolve_strategy(name: str):
    """在当前仓库根解析策略，避免读取 Live 用户目录。"""
    return _resolve_strategy(name, strategies_root=Path(__file__).parents[2])


class SignalTests(unittest.TestCase):
    def test_stat_vol_high_band_sets_long_state(self) -> None:
        closes = tuple(100.0 + i for i in range(30))
        highs = tuple(c + 2.0 for c in closes)
        lows = tuple(c - 2.0 for c in closes)
        state, value = stat_vol_state(
            closes,
            highs,
            lows,
            top_band=0.005,
            low_band=0.0016,
            previous=0,
        )
        self.assertGreater(value, 0.005)
        self.assertEqual(state, 1)
        self.assertEqual(combined_signal(1, 1, reverse=False), 1)

    def test_reversal_state_preserves_without_trigger(self) -> None:
        self.assertEqual(
            reversal123_state((95.0, 95.0, 95.0), fast=55.0, slow=55.0, level=50.0, previous=1),
            1,
        )


class PackageTests(unittest.TestCase):
    def test_default_preset_is_loadable(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        descriptor = resolve_strategy("combo_123_reversal_stat_vol_stance")
        config = instantiate_config_class(descriptor.config_cls, payload["strategy"])
        self.assertIsInstance(config, Combo123ReversalStatVolStanceConfig)
        self.assertEqual(config.volatility_length, 30)
        self.assertAlmostEqual(config.volatility_top_band, 0.005)

    def test_advance_runs_without_exception(self) -> None:
        from strategies.combo_123_reversal_stat_vol_stance import Combo123ReversalStatVolStance

        strategy = Combo123ReversalStatVolStance(
            Combo123ReversalStatVolStanceConfig(
            initial_capital=100000,
            order_fraction=0.3,
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                stochastic_period=3,
                stochastic_d_period=2,
                volatility_length=6,
            ),
        )
        for i in range(20):
            close = 100.0 + math.sin(i) * 5.0
            strategy._advance(_bar(close, close + 1.0, close - 1.0, i), trade=False)


if __name__ == "__main__":
    unittest.main()


class V3ContractTests(unittest.TestCase):
    """覆盖反手、撤单与受管敞口的真实分支。"""

    def setUp(self) -> None:
        from importlib import import_module
        from nautilus_trader.trading.strategy import Strategy
        self.module = import_module("strategies.combo_123_reversal_stat_vol_stance.strategy")
        self.cls = next(obj for obj in vars(self.module).values()
                        if isinstance(obj, type) and obj.__module__ == self.module.__name__
                        and issubclass(obj, Strategy))

    def _fake(self, state, pending):
        from types import SimpleNamespace
        from unittest.mock import Mock
        fake = SimpleNamespace(
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            id="strategy-1",
            portfolio=SimpleNamespace(is_net_long=lambda _: state["long"],
                                      is_net_short=lambda _: state["short"]),
            cache=SimpleNamespace(orders_open=lambda **_: pending[:],
                                  orders_inflight=lambda **_: pending[:]),
            close_all_positions=Mock(), _enter=Mock(), cancel_order=Mock(),
        )
        fake._pending_orders = lambda: self.cls._pending_orders(fake)
        return fake

    def test_reverse_closes_then_retries_exit_and_open(self) -> None:
        state = {"long": False, "short": True}
        fake = self._fake(state, [])
        self.cls._rebalance(fake, 1, 100.0)
        fake.close_all_positions.assert_called_once_with("BTCUSDT-PERP.BINANCE", reduce_only=True)
        fake._enter.assert_not_called()
        # 平仓拒绝后目标仍存在；下根 bar 重试平仓。
        self.cls._rebalance(fake, 1, 100.0)
        self.assertEqual(fake.close_all_positions.call_count, 2)
        state["short"] = False
        self.cls._rebalance(fake, 1, 100.0)
        fake._enter.assert_called_once()

    def test_zero_cancels_inflight_open_but_keeps_reduce_only(self) -> None:
        from types import SimpleNamespace
        from nautilus_trader.model.enums import OrderSide
        opening = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False,
                                  is_open=False, is_inflight=True,
                                  is_active_local=False, is_pending_cancel=False)
        exit_order = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=True,
                                     is_open=True, is_inflight=False,
                                     is_active_local=False, is_pending_cancel=False)
        pending = [opening, exit_order]
        fake = self._fake({"long": True, "short": False}, pending)
        self.cls._rebalance(fake, 0, 100.0)
        fake.cancel_order.assert_called_once_with(opening)
        fake.close_all_positions.assert_not_called()
        pending.clear()
        self.cls._rebalance(fake, 0, 100.0)
        fake.close_all_positions.assert_called_once()

    def test_existing_exposure_rejects_new_opening(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        method = self.cls._quantity if hasattr(self.cls, "_quantity") else self.cls._qty
        fake = SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000, leverage=1.0,
                                   order_fraction=0.3, max_total_exposure_fraction=1.0,
                                   max_equivalent_leverage=1.0,
                                   instrument_id="BTCUSDT-PERP.BINANCE"),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None, min_notional=None,
                                       make_qty=Mock()),
        )
        with patch.object(self.module, "sizing_snapshot", return_value=(100000.0, 80000.0, 0.0)), \
             patch.object(self.module, "emit_order_sizing_rejection") as rejected:
            self.assertIsNone(method(fake, 100.0))
        self.assertEqual(rejected.call_args.kwargs["error"].code.value,
                         "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")

    def test_real_nautilus_cancellable_states(self) -> None:
        """真实 SUBMITTED/PENDING_UPDATE 可撤，PENDING_CANCEL 与终态不重复撤。"""
        from types import SimpleNamespace
        from unittest.mock import call
        from nautilus_trader.model.enums import OrderSide, OrderStatus
        from nautilus_trader.model.identifiers import InstrumentId
        from nautilus_trader.model.objects import Quantity
        from nautilus_trader.test_kit.stubs.events import TestEventStubs
        from nautilus_trader.test_kit.stubs.execution import TestExecStubs

        instrument = SimpleNamespace(
            id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            make_qty=lambda value: Quantity.from_int(value),
        )
        def submitted_order():
            return TestExecStubs.make_submitted_order(
                order=TestExecStubs.market_order(instrument=instrument, order_side=OrderSide.BUY),
            )
        submitted = submitted_order()
        updating = submitted_order()
        updating.apply(TestEventStubs.order_accepted(updating))
        updating.apply(TestEventStubs.order_pending_update(updating))
        canceling = submitted_order()
        canceling.apply(TestEventStubs.order_accepted(canceling))
        canceling.apply(TestEventStubs.order_pending_cancel(canceling))
        closed = submitted_order()
        closed.apply(TestEventStubs.order_accepted(closed))
        closed.apply(TestEventStubs.order_canceled(closed))
        self.assertEqual([o.status for o in (submitted, updating, canceling, closed)],
                         [OrderStatus.SUBMITTED, OrderStatus.PENDING_UPDATE,
                          OrderStatus.PENDING_CANCEL, OrderStatus.CANCELED])
        pending = [submitted, updating, canceling, closed]
        fake = self._fake({"long": False, "short": False}, pending)
        self.cls._rebalance(fake, -1, 100.0)
        fake.cancel_order.assert_has_calls([call(submitted), call(updating)])
        self.assertEqual(fake.cancel_order.call_count, 2)
        fake._enter.assert_not_called()

    def test_on_bar_latest_target_reconciles_cancel_reject_and_retry(self) -> None:
        """真实 on_bar 经过指标更新后按最新目标撤单、重试退出和开仓。"""
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from nautilus_trader.model.data import Bar
        from nautilus_trader.model.enums import OrderSide
        from nautilus_trader.model.identifiers import InstrumentId
        from nautilus_trader.model.objects import Price, Quantity
        from algorover_backtest_core.managed_config import ManagedStrategyConfig

        config_cls = next(obj for obj in vars(self.module).values()
                          if isinstance(obj, type) and obj.__module__ == self.module.__name__
                          and issubclass(obj, ManagedStrategyConfig))
        instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = config_cls(initial_capital=100000, order_fraction=0.3,
                            instrument_id=instrument_id, bar_type=bar_type,
                            **dict(stochastic_period=3, stochastic_d_period=1, volatility_length=3))
        actual = self.cls(config)
        pending = []
        state = {"long": False, "short": False}
        fake = SimpleNamespace(**vars(actual))
        fake.config = config
        fake.id = "strategy-1"
        fake.instrument = object()
        fake.portfolio = SimpleNamespace(is_net_long=lambda _: state["long"],
                                         is_net_short=lambda _: state["short"])
        fake.cache = SimpleNamespace(orders_open=lambda **_: pending[:],
                                     orders_inflight=lambda **_: pending[:])
        fake.close_all_positions = Mock()
        fake._enter = Mock()
        fake.cancel_order = Mock()
        fake._pending_orders = lambda: self.cls._pending_orders(fake)
        fake._rebalance = lambda desired, close: self.cls._rebalance(fake, desired, close)
        fake._advance = lambda bar, trade: self.cls._advance(fake, bar, trade=trade)
        signal = [1]


        def bar(index):
            close = 100.0 + index
            return Bar(bar_type=bar_type, open=Price.from_str(f"{close:.2f}"),
                       high=Price.from_str(f"{close+2:.2f}"),
                       low=Price.from_str(f"{close-2:.2f}"),
                       close=Price.from_str(f"{close:.2f}"),
                       volume=Quantity.from_str("1"), ts_event=index+1, ts_init=index+1)

        with patch.object(self.module, "combined_signal", side_effect=lambda *args, **kwargs: signal[0]):
            for index in range(4):
                fake._advance(bar(index), trade=False)
            self.cls.on_bar(fake, bar(4))
            fake._enter.assert_called_once_with(OrderSide.BUY, 104.0)
            self.cls.on_bar(fake, bar(5))
            self.assertEqual(fake._enter.call_count, 2)  # 同目标开仓拒绝后可重试。

            opening = SimpleNamespace(side=OrderSide.BUY, is_reduce_only=False,
                                      is_open=False, is_inflight=True,
                                      is_active_local=False, is_pending_cancel=False)
            pending.append(opening)
            signal[0] = 0
            self.cls.on_bar(fake, bar(6))
            fake.cancel_order.assert_called_once_with(opening)
            pending.clear()
            state["long"] = True
            self.cls.on_bar(fake, bar(7))
            fake.close_all_positions.assert_called_once_with(instrument_id, reduce_only=True)
            self.cls.on_bar(fake, bar(8))
            self.assertEqual(fake.close_all_positions.call_count, 2)  # 拒绝平仓后继续退出。
            signal[0] = -1
            self.cls.on_bar(fake, bar(9))
            self.assertEqual(fake.close_all_positions.call_count, 3)  # 反向先平旧仓。
            state["long"] = False
            self.cls.on_bar(fake, bar(10))
            fake._enter.assert_called_with(OrderSide.SELL, 110.0)
