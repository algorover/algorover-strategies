import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.cloud_nebula_dual_moving_average_breakthrough import (
    CloudNebulaDualMovingAverageBreakthrough,
    CloudNebulaDualMovingAverageBreakthroughConfig,
)
from strategies.cloud_nebula_dual_moving_average_breakthrough.strategy import _cloud_signals


class PackageTests(unittest.TestCase):
    def test_stop_exit_retries_after_canceled_reduce_only_order(self) -> None:
        config = CloudNebulaDualMovingAverageBreakthroughConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CloudNebulaDualMovingAverageBreakthrough(config)
        strategy.instrument = object()
        strategy._long_stop = 95.0
        bar = SimpleNamespace(bar_type=config.bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        state = {"long": True}
        portfolio = SimpleNamespace(is_net_long=lambda _: state["long"], is_net_short=lambda _: False)
        exit_signal = {"long_entry": False, "short_entry": False, "long_exit": True, "short_exit": False}
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", side_effect=[exit_signal, None, None, None]), \
             patch.object(strategy, "_has_pending", side_effect=[False, True, False, False]) as pending, \
             patch.object(strategy, "close_all_positions") as close:
            strategy.on_bar(bar)
            self.assertTrue(strategy._exit_requested)
            self.assertEqual(strategy._long_stop, 95.0)
            strategy.on_bar(bar)  # 有效退出单占位，不重复提交。
            close.assert_called_once()
            strategy.on_bar(bar)  # 取消回报后仍有仓位，重新提交。
            self.assertEqual(close.call_count, 2)
            state["long"] = False
            strategy.on_bar(bar)
        self.assertEqual(pending.call_args_list[0].args, (0,))
        self.assertFalse(strategy._exit_requested)
        self.assertIsNone(strategy._long_stop)

    def test_exit_signal_clears_stale_reversal_before_pending_close_finishes(self) -> None:
        config = CloudNebulaDualMovingAverageBreakthroughConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CloudNebulaDualMovingAverageBreakthrough(config)
        strategy.instrument = object()
        strategy._pending_reversal = 1
        bar = SimpleNamespace(bar_type=config.bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        signals = {"long_entry": False, "short_entry": False, "long_exit": False, "short_exit": True}
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: True)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", return_value=signals), \
             patch.object(strategy, "_has_pending", return_value=True) as pending, \
             patch.object(strategy, "_enter") as enter:
            strategy.on_bar(bar)
        self.assertIsNone(strategy._pending_reversal)
        self.assertEqual(pending.call_args.args, (0,))
        enter.assert_not_called()

    def test_first_breakout_survives_existing_order(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        strategy = CloudNebulaDualMovingAverageBreakthrough(CloudNebulaDualMovingAverageBreakthroughConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=bar_type,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        strategy._prior_closes.append(99.0)
        state = {"short": True, "pending": True}
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state["short"])
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        signal = {"long_entry": True, "short_entry": False, "long_exit": False, "short_exit": False}
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", side_effect=[signal, None, None]), \
             patch.object(strategy, "_has_pending", side_effect=lambda _target: state["pending"]), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter", return_value=True) as enter:
            strategy.on_bar(bar)
            self.assertEqual(strategy._pending_reversal, 1)
            close.assert_not_called()
            state["pending"] = False
            strategy.on_bar(bar)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            state["short"] = False
            strategy.on_bar(bar)
            enter.assert_called_once_with(OrderSide.BUY, 100.0)
            self.assertEqual(strategy._long_stop, 99.0)

    def test_exit_and_opposite_breakout_preserves_target(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        strategy = CloudNebulaDualMovingAverageBreakthrough(CloudNebulaDualMovingAverageBreakthroughConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=bar_type,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        portfolio = SimpleNamespace(is_net_long=lambda _: True, is_net_short=lambda _: False)
        signal = {"long_entry": False, "short_entry": True, "long_exit": True, "short_exit": False}
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", return_value=signal), \
             patch.object(strategy, "_has_pending", return_value=False), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter") as enter:
            strategy.on_bar(bar)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            enter.assert_not_called()
            self.assertEqual(strategy._pending_reversal, -1)

    def test_breakout_sizing_rejection_waits_for_changed_signal(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
        strategy = CloudNebulaDualMovingAverageBreakthrough(CloudNebulaDualMovingAverageBreakthroughConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=bar_type,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        strategy._prior_closes.append(99.0)
        state = {"short": True, "pending": False}
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state["short"])
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        signal = {"long_entry": True, "short_entry": False, "long_exit": False, "short_exit": False}
        neutral = {key: False for key in signal}
        calls = []
        def enter(side, _price):
            calls.append(side)
            if len(calls) == 1:
                strategy._sizing_rejected_side = 1
                return False
            return True
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", side_effect=[signal, None, None, signal, neutral, signal]), \
             patch.object(strategy, "_has_pending", side_effect=lambda _target: state["pending"]), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter", side_effect=enter) as enter_mock:
            strategy.on_bar(bar)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            enter_mock.assert_not_called()
            state["pending"] = True
            strategy.on_bar(bar)
            enter_mock.assert_not_called()
            state.update(short=False, pending=False)
            strategy.on_bar(bar)
            self.assertIsNone(strategy._pending_reversal)
            strategy.on_bar(bar)
            self.assertEqual(len(calls), 1)
            strategy.on_bar(bar)
            strategy.on_bar(bar)
            self.assertIsNone(strategy._pending_reversal)
            self.assertEqual(strategy._long_stop, 99.0)
            self.assertEqual(calls, [OrderSide.BUY, OrderSide.BUY])

    def test_source_defaults_construct_explicitly(self) -> None:
        config = CloudNebulaDualMovingAverageBreakthroughConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
            fast_period=60,
            slow_period=240,
        )
        strategy = CloudNebulaDualMovingAverageBreakthrough(config)
        self.assertEqual(strategy.config.fast_period, 60)
        self.assertEqual(strategy.config.slow_period, 240)

    def test_long_entry_and_short_take_profit_preserve_direction(self) -> None:
        signals = _cloud_signals(
            close=111.0,
            previous_close=104.0,
            fast_high=105.0,
            previous_fast_high=105.0,
            fast_low=103.0,
            previous_fast_low=103.0,
            slow_high=110.0,
            previous_slow_high=110.0,
            slow_low=108.0,
            previous_slow_low=108.0,
            long_stop=None,
            short_stop=None,
        )
        self.assertTrue(signals["long_entry"])
        self.assertTrue(signals["short_exit"])
        self.assertFalse(signals["short_entry"])

    def test_fixed_entry_stops_cross_in_mirrored_directions(self) -> None:
        long_signals = _cloud_signals(
            close=89.0,
            previous_close=91.0,
            fast_high=100.0,
            previous_fast_high=100.0,
            fast_low=99.0,
            previous_fast_low=99.0,
            slow_high=105.0,
            previous_slow_high=105.0,
            slow_low=95.0,
            previous_slow_low=95.0,
            long_stop=90.0,
            short_stop=None,
        )
        short_signals = _cloud_signals(
            close=111.0,
            previous_close=109.0,
            fast_high=100.0,
            previous_fast_high=100.0,
            fast_low=101.0,
            previous_fast_low=101.0,
            slow_high=105.0,
            previous_slow_high=105.0,
            slow_low=95.0,
            previous_slow_low=95.0,
            long_stop=None,
            short_stop=110.0,
        )
        self.assertTrue(long_signals["long_exit"])
        self.assertTrue(short_signals["short_exit"])

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        payload = json.loads((package_dir / "configs" / "default.json").read_text())
        values = payload["strategy"]
        config = CloudNebulaDualMovingAverageBreakthroughConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            initial_capital=values["initial_capital"],
            fast_period=values["fast_period"],
            slow_period=values["slow_period"],
            order_fraction=values["order_fraction"],
            warmup_days=values["warmup_days"],
        )
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreater(config.warmup_days * 24 * 60, config.slow_period)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("cloud_nebula_dual_moving_average_breakthrough", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, CloudNebulaDualMovingAverageBreakthrough)
        self.assertIs(resolved.config_cls, CloudNebulaDualMovingAverageBreakthroughConfig)

    def test_failed_entry_does_not_create_stop_state(self) -> None:
        config = CloudNebulaDualMovingAverageBreakthroughConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloudNebulaDualMovingAverageBreakthrough(config)
        with patch.object(strategy, "_qty", return_value=None):
            self.assertFalse(strategy._enter(OrderSide.BUY, 100.0))
        self.assertIsNone(strategy._long_stop)
        self.assertEqual(strategy._sizing_rejected_side, 1)

    def test_sizing_block_does_not_block_latched_exit(self) -> None:
        config = CloudNebulaDualMovingAverageBreakthroughConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CloudNebulaDualMovingAverageBreakthrough(config)
        strategy.instrument = object()
        strategy._exit_requested = True
        strategy._sizing_rejected_side = 1
        bar = SimpleNamespace(bar_type=config.bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        portfolio = SimpleNamespace(is_net_long=lambda _: True, is_net_short=lambda _: False)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", return_value=None), \
             patch.object(strategy, "_has_pending", return_value=False), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter") as enter:
            strategy.on_bar(bar)
        close.assert_called_once_with(config.instrument_id, reduce_only=True)
        enter.assert_not_called()


if __name__ == "__main__":
    unittest.main()
