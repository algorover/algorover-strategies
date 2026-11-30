import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.comprehensive_automated_trading_moving_average_rainbow_strategy import (
    ComprehensiveAutomatedTradingMovingAverageRainbowStrategy,
    ComprehensiveAutomatedTradingMovingAverageRainbowStrategyConfig,
)
from strategies.comprehensive_automated_trading_moving_average_rainbow_strategy.strategy import (
    _MovingAverage,
    _signal_state,
    _touch_price,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = ComprehensiveAutomatedTradingMovingAverageRainbowStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ma_type="EMA",
            ma_length_1=3,
            ma_length_2=5,
            ma_length_3=8,
            ma_length_4=13,
            ma_length_5=20,
            ma_length_6=25,
            ma_length_7=30,
            ma_length_8=35,
            ma_length_9=40,
            ma_length_10=45,
            ma_length_11=50,
            ma_length_12=55,
            target_factor=1.6,
            verify_turnover_trend=True,
            verify_turnover_signal=False,
            verify_turnover_signal_price_exit=False,
        )
        strategy = ComprehensiveAutomatedTradingMovingAverageRainbowStrategy(config)
        self.assertEqual(len(strategy._averages), 12)
        self.assertEqual(float(config.target_factor), 1.6)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = ComprehensiveAutomatedTradingMovingAverageRainbowStrategyConfig(**values)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        strategy = ComprehensiveAutomatedTradingMovingAverageRainbowStrategy(config)
        self.assertGreater(
            int(config.warmup_days) * 24,
            max(average.period for average in strategy._averages),
        )

    def test_touch_price_uses_first_crossed_ma_band(self) -> None:
        averages = [12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
        self.assertEqual(
            _touch_price(averages, low=10.5, high=13.0, trend="UPTREND"),
            10.0,
        )
        descending = list(reversed(averages))
        self.assertEqual(
            _touch_price(descending, low=0.5, high=2.5, trend="DOWNTREND"),
            3.0,
        )

    def test_signal_direction_matches_rainbow_trend(self) -> None:
        averages = [12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
        state = _signal_state(
            averages,
            high=15.0,
            low=13.0,
            close=14.0,
            previous_high=14.0,
            previous_low=12.5,
            previous_up_touch=10.0,
            previous_down_touch=None,
        )
        self.assertTrue(state["long_signal"])
        self.assertFalse(state["short_signal"])

    def test_moving_average_modes_initialize(self) -> None:
        for mode in ("EMA", "SMA", "RMA", "WMA", "HMA", "VWMA"):
            average = _MovingAverage(mode, 3)
            result = None
            for value in range(1, 8):
                result = average.update(float(value), 2.0)
            self.assertIsNotNone(result, mode)


if __name__ == "__main__":
    unittest.main()


class V3SizingTests(unittest.TestCase):
    """校验持仓、预留挂单和权益缩水都会拒绝第二笔开仓。"""

    def test_existing_exposure_or_reserved_order_rejects_opening(self) -> None:
        from importlib import import_module
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from nautilus_trader.trading.strategy import Strategy
        module = import_module("strategies.comprehensive_automated_trading_moving_average_rainbow_strategy.strategy")
        cls = next(obj for obj in vars(module).values()
                   if isinstance(obj, type) and obj.__module__ == module.__name__
                   and issubclass(obj, Strategy))
        fake = SimpleNamespace(
            config=SimpleNamespace(initial_capital=100000, leverage=1.0,
                                   order_fraction=0.1,
                                   max_total_exposure_fraction=0.1,
                                   max_equivalent_leverage=1.0,
                                   instrument_id="BTCUSDT-PERP.BINANCE"),
            instrument=SimpleNamespace(multiplier=1.0, min_quantity=None,
                                       min_notional=None, make_qty=Mock()),
        )
        for equity, gross, reserved in ((100000.0, 100000.0, 0.0),
                                        (100000.0, 0.0, 100000.0),
                                        (50000.0, 50000.0, 0.0)):
            with self.subTest(equity=equity, gross=gross, reserved=reserved), \
                 patch.object(module, "sizing_snapshot", return_value=(equity, gross, reserved)), \
                 patch.object(module, "emit_order_sizing_rejection") as rejected:
                self.assertIsNone(cls._quantity(fake, 100.0))
                self.assertEqual(rejected.call_args.kwargs["error"].code.value,
                                 "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")

    def test_snapshot_failure_keeps_original_exception(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from strategies.comprehensive_automated_trading_moving_average_rainbow_strategy import strategy as module
        fake = SimpleNamespace(instrument=object())
        with patch.object(module, "sizing_snapshot", side_effect=RuntimeError("snapshot unavailable")), \
             patch.object(module, "emit_order_sizing_rejection") as rejected:
            with self.assertRaisesRegex(RuntimeError, "snapshot unavailable"):
                module.ComprehensiveAutomatedTradingMovingAverageRainbowStrategy._quantity(fake, 100.0)
            rejected.assert_not_called()


class V3OrderFlowTests(unittest.TestCase):
    """固定保护价与反手目标均等待真实持仓状态。"""

    def _fake(self, state, states, *, stop=None, target=None):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from strategies.comprehensive_automated_trading_moving_average_rainbow_strategy.strategy import ComprehensiveAutomatedTradingMovingAverageRainbowStrategy
        bar_type = object()
        fake = SimpleNamespace(
            signal_bar_type=bar_type, instrument=object(),
            config=SimpleNamespace(instrument_id="BTCUSDT-PERP.BINANCE"),
            portfolio=SimpleNamespace(is_net_long=lambda _: state["long"],
                                      is_net_short=lambda _: state["short"]),
            _advance=lambda *_args: next(states), _pending_orders=lambda: [],
            _stop_price=stop, _target_price=target, _entry_price=100.0,
            _exit_requested=False, _pending_target_side=None, _pending_entry_state=None,
            _sizing_blocked_side=None,
            _turnover_exit_allowed=lambda *_args, **_kwargs: True,
            _exit_position=Mock(), _clear_position_state=Mock(),
            _enter=Mock(), _update_turnover_target=Mock(), cancel_order=Mock(),
        )
        bar = SimpleNamespace(
            bar_type=bar_type,
            high=SimpleNamespace(as_double=lambda: 101.0),
            low=SimpleNamespace(as_double=lambda: 89.0),
            close=SimpleNamespace(as_double=lambda: 100.0),
        )
        return ComprehensiveAutomatedTradingMovingAverageRainbowStrategy, fake, bar

    def test_protective_exit_retries_and_keeps_state_until_flat(self) -> None:
        state = {"long": True, "short": False}
        cls, fake, bar = self._fake(state, iter((None, None, None)), stop=90.0)
        cls.on_bar(fake, bar)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._exit_position.call_count, 2)
        fake._clear_position_state.assert_not_called()
        state["long"] = False
        cls.on_bar(fake, bar)
        fake._clear_position_state.assert_called_once()
        fake._enter.assert_not_called()

    def test_turnover_signal_waits_for_flat_then_enters(self) -> None:
        from nautilus_trader.model.enums import OrderSide
        state = {"long": False, "short": True}
        signal = {"long_signal": True, "short_signal": False}
        cls, fake, bar = self._fake(state, iter((signal, None, None)))
        cls.on_bar(fake, bar)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._exit_position.call_count, 2)
        fake._enter.assert_not_called()
        state["short"] = False
        cls.on_bar(fake, bar)
        fake._enter.assert_called_once()
        self.assertEqual(fake._enter.call_args.args[0], OrderSide.BUY)

    def test_sizing_rejection_waits_for_new_signal_and_exit_continues(self) -> None:
        state = {"long": False, "short": False}
        signal = {"long_signal": True, "short_signal": False}
        neutral = {"long_signal": False, "short_signal": False}
        cls, fake, bar = self._fake(state, iter((signal, signal, neutral, signal, neutral)), stop=90.0)
        fake._enter.side_effect = [False, True]
        cls.on_bar(fake, bar)
        self.assertIsNone(fake._pending_target_side)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 1)
        cls.on_bar(fake, bar)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)
        state["long"] = True
        cls.on_bar(fake, bar)
        fake._exit_position.assert_called_once()

    def test_snapshot_failure_can_resume_saved_signal(self) -> None:
        signal = {"long_signal": True, "short_signal": False}
        neutral = {"long_signal": False, "short_signal": False}
        state = {"long": False, "short": False}
        cls, fake, bar = self._fake(state, iter((signal, neutral)))
        fake._enter.side_effect = [RuntimeError("snapshot unavailable"), True]
        with self.assertRaisesRegex(RuntimeError, "snapshot unavailable"):
            cls.on_bar(fake, bar)
        self.assertIsNotNone(fake._pending_target_side)
        self.assertIsNone(fake._sizing_blocked_side)
        cls.on_bar(fake, bar)
        self.assertEqual(fake._enter.call_count, 2)

    def test_opposite_signal_unlocks_rejected_direction(self) -> None:
        from nautilus_trader.model.enums import OrderSide
        state = {"long": False, "short": False}
        long_signal = {"long_signal": True, "short_signal": False}
        short_signal = {"long_signal": False, "short_signal": True}
        cls, fake, bar = self._fake(state, iter((long_signal, short_signal, long_signal)))
        fake._enter.side_effect = [False, True, True]
        for _ in range(3):
            cls.on_bar(fake, bar)
        self.assertEqual([call.args[0] for call in fake._enter.call_args_list],
                         [OrderSide.BUY, OrderSide.SELL, OrderSide.BUY])

    def test_real_nautilus_stale_opening_states(self) -> None:
        """SUBMITTED/PENDING_UPDATE 可撤；撤销中与终态不重复撤。"""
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
                order=TestExecStubs.market_order(instrument=instrument, order_side=OrderSide.SELL),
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
        state = {"long": False, "short": False}
        cls, fake, bar = self._fake(state, iter((None,)))
        fake._pending_orders = lambda: pending
        fake._pending_target_side = OrderSide.BUY
        fake._pending_entry_state = {}
        cls.on_bar(fake, bar)
        self.assertEqual(fake.cancel_order.call_args_list, [call(submitted), call(updating)])
