from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch
from contextlib import redirect_stdout
from io import StringIO

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.blackbit_xo_macro_trend_scanner.strategy import BlackBitXoMacroTrendScanner
from strategies.blackbit_xo_macro_trend_scanner.strategy import BlackBitXoMacroTrendScannerConfig


class StrategyTests(unittest.TestCase):
    def make_config(self, **overrides) -> BlackBitXoMacroTrendScannerConfig:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            "initial_capital": 100000.0,
            "leverage": 1.0,
            "order_fraction": 0.001,
            "max_total_exposure_fraction": 0.001,
            "max_equivalent_leverage": 0.001,
        }
        values.update(overrides)
        return BlackBitXoMacroTrendScannerConfig(**values)

    def test_source_defaults_from_explicit_config(self) -> None:
        config = self.make_config()
        self.assertEqual(config.fast_ema_period, 12)
        self.assertEqual(config.slow_ema_period, 25)
        self.assertEqual(config.ema_filter_period, 200)
        self.assertEqual(config.macd_fast_period, 26)
        self.assertEqual(config.macd_slow_period, 100)
        self.assertEqual(config.macd_signal_period, 9)
        self.assertEqual(config.take_profit_pct, 0.3)
        self.assertEqual(config.stop_loss_pct, 0.16)

    def test_long_signal_uses_ema_cross_macd_and_filter(self) -> None:
        direction = BlackBitXoMacroTrendScanner._signal_direction(
            previous_trend=-1,
            fast_ema=101.0,
            slow_ema=100.0,
            close=102.0,
            filter_ema=99.0,
            macd_histogram=0.5,
        )
        self.assertEqual(direction, 1)

    def test_short_signal_uses_ema_cross_macd_and_filter(self) -> None:
        direction = BlackBitXoMacroTrendScanner._signal_direction(
            previous_trend=1,
            fast_ema=99.0,
            slow_ema=100.0,
            close=98.0,
            filter_ema=101.0,
            macd_histogram=-0.5,
        )
        self.assertEqual(direction, -1)

    def test_signal_only_occurs_on_first_trend_bar(self) -> None:
        direction = BlackBitXoMacroTrendScanner._signal_direction(
            previous_trend=1,
            fast_ema=101.0,
            slow_ema=100.0,
            close=102.0,
            filter_ema=99.0,
            macd_histogram=0.5,
        )
        self.assertEqual(direction, 0)

    def test_long_risk_levels_preserve_source_percentages(self) -> None:
        take_profit = BlackBitXoMacroTrendScanner._risk_exit_direction(
            position_direction=1,
            entry_price=100.0,
            high=100.3,
            low=99.9,
            take_profit_pct=0.3,
            stop_loss_pct=0.16,
        )
        stop_loss = BlackBitXoMacroTrendScanner._risk_exit_direction(
            position_direction=1,
            entry_price=100.0,
            high=100.1,
            low=99.83,
            take_profit_pct=0.3,
            stop_loss_pct=0.16,
        )
        self.assertEqual(take_profit, 1)
        self.assertEqual(stop_loss, -1)

    def test_short_risk_levels_preserve_source_percentages(self) -> None:
        take_profit = BlackBitXoMacroTrendScanner._risk_exit_direction(
            position_direction=-1,
            entry_price=100.0,
            high=100.1,
            low=99.7,
            take_profit_pct=0.3,
            stop_loss_pct=0.16,
        )
        stop_loss = BlackBitXoMacroTrendScanner._risk_exit_direction(
            position_direction=-1,
            entry_price=100.0,
            high=100.17,
            low=99.9,
            take_profit_pct=0.3,
            stop_loss_pct=0.16,
        )
        self.assertEqual(take_profit, 1)
        self.assertEqual(stop_loss, -1)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = BlackBitXoMacroTrendScannerConfig(**values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertLess(config.macd_fast_period, config.macd_slow_period)
        self.assertEqual(config.order_fraction, 0.001)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "blackbit_xo_macro_trend_scanner",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, BlackBitXoMacroTrendScanner)
        self.assertIs(descriptor.config_cls, BlackBitXoMacroTrendScannerConfig)

    def test_managed_quantity_enforces_filled_and_reserved_caps(self) -> None:
        strategy = BlackBitXoMacroTrendScanner(self.make_config())
        strategy.instrument = SimpleNamespace(
            multiplier=1.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.6f}"),
        )
        output = StringIO()
        with patch(
            "strategies.blackbit_xo_macro_trend_scanner.strategy.sizing_snapshot",
            return_value=(100000.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._quantity(100.0)
        self.assertEqual(quantity.as_double(), 1.0)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.blackbit_xo_macro_trend_scanner.strategy.sizing_snapshot",
                return_value=(100000.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._quantity(100.0))
            self.assertIn('"event":"order_sizing.rejected"', output.getvalue())

    def test_opposite_signal_defers_new_entry_until_flat(self) -> None:
        strategy = BlackBitXoMacroTrendScanner(self.make_config())
        short = SimpleNamespace(is_net_long=lambda _i: False, is_net_short=lambda _i: True)
        with (
            patch.object(BlackBitXoMacroTrendScanner, "portfolio", new_callable=PropertyMock, return_value=short),
            patch.object(strategy, "close_all_positions") as close,
            patch.object(strategy, "_quantity") as quantity,
        ):
            strategy._apply_signal(1, 100.0)
        close.assert_called_once_with(strategy.config.instrument_id, reduce_only=True)
        quantity.assert_not_called()
        self.assertEqual(strategy._pending_direction, 1)


if __name__ == "__main__":
    unittest.main()
