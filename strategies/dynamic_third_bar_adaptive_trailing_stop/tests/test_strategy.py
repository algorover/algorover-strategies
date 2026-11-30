from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide

from strategies.dynamic_third_bar_adaptive_trailing_stop.strategy import _BarValues
from strategies.dynamic_third_bar_adaptive_trailing_stop.strategy import DynamicThirdBarAdaptiveTrailingStop
from strategies.dynamic_third_bar_adaptive_trailing_stop.strategy import DynamicThirdBarAdaptiveTrailingStopConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class DynamicThirdBarAdaptiveTrailingStopTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy("dynamic_third_bar_adaptive_trailing_stop", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, DynamicThirdBarAdaptiveTrailingStop)
        self.assertIs(descriptor.config_cls, DynamicThirdBarAdaptiveTrailingStopConfig)

    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = DynamicThirdBarAdaptiveTrailingStopConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            trail_bars=1,
            position_size_pct=250.0,
            warmup_days=21,
        )

        self.assertEqual(config.trail_bars, 1)
        self.assertEqual(config.position_size_pct, 250.0)

    def test_default_config_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(DynamicThirdBarAdaptiveTrailingStopConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.trail_bars + 1)
        self.assertFalse(payload["backtest"]["download"])

    def test_signal_direction_matches_two_bar_thirds_rules(self) -> None:
        bullish_previous = _BarValues(open=1.0, high=10.0, low=1.0, close=10.0)
        bullish_current = _BarValues(open=1.0, high=13.0, low=1.0, close=13.0)
        bearish_previous = _BarValues(open=10.0, high=10.0, low=1.0, close=1.0)
        bearish_current = _BarValues(open=13.0, high=13.0, low=1.0, close=1.0)

        self.assertEqual(
            DynamicThirdBarAdaptiveTrailingStop._signal_side(bullish_previous, bullish_current),
            OrderSide.BUY,
        )
        self.assertEqual(
            DynamicThirdBarAdaptiveTrailingStop._signal_side(bearish_previous, bearish_current),
            OrderSide.SELL,
        )

    def test_middle_open_is_allowed_only_on_previous_bar(self) -> None:
        previous = _BarValues(open=5.0, high=10.0, low=1.0, close=10.0)
        current_middle_open = _BarValues(open=5.0, high=10.0, low=1.0, close=10.0)
        current_edge_open = _BarValues(open=1.0, high=10.0, low=1.0, close=10.0)

        self.assertIsNone(DynamicThirdBarAdaptiveTrailingStop._signal_side(previous, current_middle_open))
        self.assertEqual(
            DynamicThirdBarAdaptiveTrailingStop._signal_side(previous, current_edge_open),
            OrderSide.BUY,
        )

    def test_position_size_uses_percent_of_equity(self) -> None:
        quantity = DynamicThirdBarAdaptiveTrailingStop._quantity_from_equity(
            equity=100000.0,
            close=50000.0,
            position_size_pct=250.0,
        )

        self.assertEqual(quantity, 5.0)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
