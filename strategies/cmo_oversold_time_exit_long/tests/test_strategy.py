import unittest
from pathlib import Path
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from strategies.cmo_oversold_time_exit_long import (
    CmoOversoldTimeExitLong,
    CmoOversoldTimeExitLongConfig,
)
from strategies.cmo_oversold_time_exit_long.strategy import (
    emit_order_sizing_rejection,
    sizing_snapshot,
)


class PackageTests(unittest.TestCase):
    def test_sell_exit_retries_after_canceled_reduce_only_order(self):
        config = CmoOversoldTimeExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = CmoOversoldTimeExitLong(config)
        strategy.instrument = object()
        strategy._in_trade = True
        bar = SimpleNamespace(bar_type=config.bar_type, close=SimpleNamespace(as_double=lambda: 100.0))
        state = {"long": True}
        portfolio = SimpleNamespace(is_net_long=lambda _: state["long"])
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock, return_value=portfolio), \
             patch.object(strategy, "_advance", side_effect=[(10.0, False, True)] + [(10.0, False, False)] * 4), \
             patch.object(strategy, "_has_pending", side_effect=[True, False, True, False, False]) as pending, \
             patch.object(strategy, "close_all_positions") as close:
            strategy.on_bar(bar)
            close.assert_not_called()
            strategy.on_bar(bar)
            self.assertTrue(strategy._exit_requested)
            strategy.on_bar(bar)
            close.assert_called_once()
            strategy.on_bar(bar)
            self.assertEqual(close.call_count, 2)
            state["long"] = False
            strategy.on_bar(bar)
        self.assertEqual(pending.call_args_list[0].args, (0,))
        self.assertFalse(strategy._exit_requested)
        self.assertFalse(strategy._in_trade)

    def test_config_constructs(self):
        config = CmoOversoldTimeExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CmoOversoldTimeExitLong(config)
        self.assertEqual(strategy.config.cmo_period, 9)

    def test_managed_sizing_passes_both_exposure_snapshots(self):
        source = (Path(__file__).parents[1] / "strategy.py").read_text(encoding="utf-8")
        self.assertIn("current_gross_exposure=gross", source)
        self.assertIn("reserved_open_order_exposure=reserved", source)
        self.assertIn("sizing_snapshot(self, price)", source)
        self.assertIn("emit_order_sizing_rejection(", source)

    @patch("strategies.cmo_oversold_time_exit_long.strategy.sizing_snapshot", return_value=(1000.0, 800.0, 0.0))
    @patch("strategies.cmo_oversold_time_exit_long.strategy.emit_order_sizing_rejection")
    def test_rejects_opening_when_existing_gross_exposure_uses_cap(self, emit_rejection, snapshot):
        config = CmoOversoldTimeExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=1000,
            order_fraction=0.3,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        )
        strategy = CmoOversoldTimeExitLong(config)
        instrument = Mock(multiplier=Decimal("1"), min_quantity=None, min_notional=None)
        instrument.make_qty.side_effect = lambda raw, round_down: Quantity.from_str(f"{raw:.6f}")
        strategy.instrument = instrument

        self.assertIsNone(strategy._qty(100.0))
        snapshot.assert_called_once_with(strategy, 100.0)
        error = emit_rejection.call_args.kwargs["error"]
        self.assertEqual(error.code.value, "ORDER_SIZING_EXPOSURE_LIMIT_EXCEEDED")

    def test_failed_entry_keeps_trade_state_flat(self):
        config = CmoOversoldTimeExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = CmoOversoldTimeExitLong(config)
        with patch.object(strategy, "_qty", return_value=None):
            self.assertFalse(strategy._enter(100.0))
        self.assertFalse(strategy._in_trade)


if __name__ == "__main__":
    unittest.main()
