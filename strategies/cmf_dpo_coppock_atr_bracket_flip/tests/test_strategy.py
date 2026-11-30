import unittest
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import get_type_hints
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.config import PositiveFloat

from algorover_backtest_core.discovery import instantiate_config_class

from strategies.cmf_dpo_coppock_atr_bracket_flip import (
    CmfDpoCoppockAtrBracketFlip,
    CmfDpoCoppockAtrBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, volume: float = 1000.0) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    spread = close * 0.01
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_atr_stop_retries_after_rejected_reduce_only_order(self) -> None:
        config = CmfDpoCoppockAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CmfDpoCoppockAtrBracketFlip(config)
        strategy.instrument = object()
        strategy._long_stop = 95.0
        state = {"long": True, "low": 94.0}
        bar = SimpleNamespace(
            bar_type=config.bar_type,
            high=SimpleNamespace(as_double=lambda: 101.0),
            low=SimpleNamespace(as_double=lambda: state["low"]),
            close=SimpleNamespace(as_double=lambda: 100.0),
        )
        portfolio = SimpleNamespace(is_net_long=lambda _: state["long"], is_net_short=lambda _: False)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", side_effect=[(False, False)] * 5), \
             patch.object(strategy, "_has_pending", side_effect=[True, False, True, False, False]) as pending, \
             patch.object(strategy, "close_all_positions") as close:
            strategy.on_bar(bar)
            close.assert_not_called()
            state["low"] = 99.0  # 后续 bar 不再触线，退出意图仍要保持。
            strategy.on_bar(bar)
            self.assertTrue(strategy._exit_requested)
            self.assertEqual(strategy._long_stop, 95.0)
            strategy.on_bar(bar)
            close.assert_called_once()
            strategy.on_bar(bar)
            self.assertEqual(close.call_count, 2)
            state["long"] = False
            strategy.on_bar(bar)
        self.assertEqual(pending.call_args_list[0].args, (0,))
        self.assertFalse(strategy._exit_requested)
        self.assertIsNone(strategy._long_stop)

    def test_first_reversal_signal_survives_existing_order(self) -> None:
        strategy = CmfDpoCoppockAtrBracketFlip(CmfDpoCoppockAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=BAR_TYPE,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        state = {"short": True, "pending": True}
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state["short"])
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", side_effect=[(True, False), (False, False), (False, False)]), \
             patch.object(strategy, "_has_pending", side_effect=lambda _target: state["pending"]), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter", return_value=True) as enter:
            strategy.on_bar(_make_bar(100.0, index=1))
            self.assertEqual(strategy._pending_reversal, 1)
            close.assert_not_called()
            state["pending"] = False
            strategy.on_bar(_make_bar(100.0, index=2))
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            state["short"] = False
            strategy.on_bar(_make_bar(100.0, index=3))
            enter.assert_called_once_with(OrderSide.BUY, 100.0)

    def test_default_preset_discovery_resolves_config_annotations(self) -> None:
        values = json.loads((Path(__file__).parents[1] / "configs/default.json").read_text(encoding="utf-8"))["strategy"]
        self.assertIs(get_type_hints(CmfDpoCoppockAtrBracketFlipConfig, include_extras=True)["atr_sl_mult"], PositiveFloat)
        config = instantiate_config_class(CmfDpoCoppockAtrBracketFlipConfig, values)
        self.assertIsInstance(config.instrument_id, InstrumentId)
        self.assertIsInstance(config.bar_type, BarType)

    def test_bracket_exit_and_opposite_signal_preserves_target(self) -> None:
        strategy = CmfDpoCoppockAtrBracketFlip(CmfDpoCoppockAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=BAR_TYPE,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        strategy._long_stop = 101.0
        portfolio = SimpleNamespace(is_net_long=lambda _: True, is_net_short=lambda _: False)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", return_value=(False, True)), \
             patch.object(strategy, "_has_pending", return_value=False), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter") as enter:
            strategy.on_bar(_make_bar(100.0, index=1))
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            enter.assert_not_called()
            self.assertEqual(strategy._pending_reversal, -1)

    def test_reversal_sizing_rejection_waits_for_changed_signal(self) -> None:
        strategy = CmfDpoCoppockAtrBracketFlip(CmfDpoCoppockAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=BAR_TYPE,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        state = {"short": True, "pending": False}
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state["short"])
        signal = (True, False)
        calls = []
        def enter(side, _price):
            calls.append(side)
            if len(calls) == 1:
                strategy._sizing_rejected_side = 1
                return False
            return True
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", side_effect=[signal, (False, False), (False, False), signal, (False, False), signal]), \
             patch.object(strategy, "_has_pending", side_effect=lambda _target: state["pending"]), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter", side_effect=enter) as enter_mock:
            bar = _make_bar(100.0, index=1)
            strategy.on_bar(bar)
            close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
            enter_mock.assert_not_called()
            state["pending"] = True
            strategy.on_bar(_make_bar(100.0, index=2))
            enter_mock.assert_not_called()
            state.update(short=False, pending=False)
            strategy.on_bar(_make_bar(100.0, index=3))
            self.assertIsNone(strategy._pending_reversal)
            strategy.on_bar(_make_bar(100.0, index=4))
            self.assertEqual(len(calls), 1)
            strategy.on_bar(_make_bar(100.0, index=5))
            strategy.on_bar(_make_bar(100.0, index=6))
            self.assertIsNone(strategy._pending_reversal)
            self.assertEqual(calls, [OrderSide.BUY, OrderSide.BUY])

    def test_config_constructs(self) -> None:
        config = CmfDpoCoppockAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CmfDpoCoppockAtrBracketFlip(config)
        self.assertEqual(strategy.config.cmf_length, 20)

    def test_advance_numeric_path(self) -> None:
        config = CmfDpoCoppockAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CmfDpoCoppockAtrBracketFlip(config)
        price = 50000.0
        for index in range(1, 60):
            long_sig, short_sig = strategy._advance(_make_bar(price, index=index), trade=False)
            self.assertFalse(long_sig)
            self.assertFalse(short_sig)
            price += 100.0
        long_sig, short_sig = strategy._advance(_make_bar(price, index=60), trade=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)

    def test_failed_entry_does_not_create_brackets(self) -> None:
        config = CmfDpoCoppockAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CmfDpoCoppockAtrBracketFlip(config)
        with patch.object(strategy, "_qty", return_value=None):
            self.assertFalse(strategy._enter(OrderSide.BUY, 100.0))
        self.assertIsNone(strategy._long_stop)
        self.assertIsNone(strategy._long_tp)
        self.assertEqual(strategy._sizing_rejected_side, 1)

    def test_sizing_block_does_not_block_latched_exit(self) -> None:
        strategy = CmfDpoCoppockAtrBracketFlip(CmfDpoCoppockAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=BAR_TYPE,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        strategy._exit_requested = True
        strategy._sizing_rejected_side = 1
        portfolio = SimpleNamespace(is_net_long=lambda _: True, is_net_short=lambda _: False)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", return_value=(False, False)), \
             patch.object(strategy, "_has_pending", return_value=False), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter") as enter:
            strategy.on_bar(_make_bar(100.0, index=1))
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()


if __name__ == "__main__":
    unittest.main()
