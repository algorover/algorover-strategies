import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.objects import Price, Quantity

from strategies.close_sma_rsi_macd_multi_entry import (
    CloseSmaRsiMacdMultiEntry,
    CloseSmaRsiMacdMultiEntryConfig,
)


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=px,
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_new_flat_target_clears_old_reversal_while_exit_pending(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        strategy = CloseSmaRsiMacdMultiEntry(CloseSmaRsiMacdMultiEntryConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=bar_type,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        strategy._pending_reversal = -1
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        portfolio = SimpleNamespace(is_net_long=lambda _: True, is_net_short=lambda _: False)
        flat_signal = (False, True, False, False, False, False, False)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", return_value=flat_signal), \
             patch.object(strategy, "_has_pending", return_value=True) as pending, \
             patch.object(strategy, "_enter") as enter:
            strategy.on_bar(bar)
        self.assertIsNone(strategy._pending_reversal)
        self.assertEqual(pending.call_args.args, (0,))
        enter.assert_not_called()

    def test_first_reversal_signal_survives_existing_order(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        strategy = CloseSmaRsiMacdMultiEntry(CloseSmaRsiMacdMultiEntryConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=bar_type,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        state = {"short": True, "pending": True}
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state["short"])
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        signal = (False, False, False, False, True, False, False)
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

    def test_sizing_rejection_waits_for_changed_signal(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        strategy = CloseSmaRsiMacdMultiEntry(CloseSmaRsiMacdMultiEntryConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=bar_type,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        state = {"short": True, "pending": False}
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: state["short"])
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        signal = (False, False, False, False, True, False, False)
        neutral = (False,) * 7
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
            self.assertIsNone(strategy._sizing_rejected_side)
            strategy.on_bar(bar)
            self.assertEqual(strategy._pending_reversal, None)
            self.assertEqual(calls, [OrderSide.BUY, OrderSide.BUY])

    def test_config_constructs(self) -> None:
        config = CloseSmaRsiMacdMultiEntryConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CloseSmaRsiMacdMultiEntry(config)
        self.assertEqual(strategy.config.slow_ma_length, 50)

    def test_failed_quantity_blocks_same_entry_side(self) -> None:
        config = CloseSmaRsiMacdMultiEntryConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CloseSmaRsiMacdMultiEntry(config)
        with patch.object(strategy, "_qty", return_value=None):
            self.assertFalse(strategy._enter(OrderSide.BUY, 100.0))
        self.assertEqual(strategy._sizing_rejected_side, 1)

    def test_sizing_block_does_not_block_opposite_position_exit(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        strategy = CloseSmaRsiMacdMultiEntry(CloseSmaRsiMacdMultiEntryConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"), bar_type=bar_type,
            initial_capital=100000, order_fraction=0.3,
        ))
        strategy.instrument = object()
        strategy._sizing_rejected_side = 1
        bar = SimpleNamespace(bar_type=bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        portfolio = SimpleNamespace(is_net_long=lambda _: False, is_net_short=lambda _: True)
        signal = (False, False, False, False, True, False, False)
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", return_value=signal), \
             patch.object(strategy, "_has_pending", return_value=False), \
             patch.object(strategy, "close_all_positions") as close, \
             patch.object(strategy, "_enter") as enter:
            strategy.on_bar(bar)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        enter.assert_not_called()

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = CloseSmaRsiMacdMultiEntryConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            initial_capital=100000,
            order_fraction=0.3,
            slow_ma_length=10,
            rsi_length=5,
            macd_fast=5,
            macd_slow=10,
            macd_signal=3,
        )
        strategy = CloseSmaRsiMacdMultiEntry(config)
        price = 50000.0
        for index in range(55):
            price += 80.0 if index % 2 == 0 else -60.0
            result = strategy._advance(_bar(bar_type, price, index), trade=False)
            if index < 25:
                self.assertIsNone(result)
        result = strategy._advance(_bar(bar_type, price, 55), trade=True)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 7)


if __name__ == "__main__":
    unittest.main()
