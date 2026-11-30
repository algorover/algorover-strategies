from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from strategies.adaptive_volatility_breakout.strategy import AdaptiveVolatilityBreakout
from strategies.adaptive_volatility_breakout.strategy import AdaptiveVolatilityBreakoutConfig
from strategies.adaptive_volatility_breakout.strategy import _AdaptiveVolatilitySignals


class AdaptiveVolatilityBreakoutTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = AdaptiveVolatilityBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            vfi_length=130,
            cutoff_coefficient=0.2,
            volume_cutoff_multiplier=2.5,
            vfi_signal_length=5,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
            warmup_days=7,
        )
        self.assertEqual(config.vfi_length, 130)
        self.assertEqual(config.cutoff_coefficient, 0.2)
        self.assertEqual(config.volume_cutoff_multiplier, 2.5)
        self.assertEqual(config.vfi_signal_length, 5)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package = Path(__file__).resolve().parents[1]
        payload = json.loads((package / "configs" / "default.json").read_text())
        strategy_values = payload["strategy"]
        config = AdaptiveVolatilityBreakoutConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreater(config.warmup_days, 0)

    def test_discovery_resolves_the_strategy_pair(self) -> None:
        descriptor = resolve_strategy("adaptive_volatility_breakout", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, AdaptiveVolatilityBreakout)
        self.assertIs(descriptor.config_cls, AdaptiveVolatilityBreakoutConfig)

    def test_lower_band_cross_sets_exit_signal(self) -> None:
        signals = _AdaptiveVolatilitySignals(130, 0.2, 2.5, 5)
        for _ in range(20):
            snapshot = signals.update(100.0, 100.0, 100.0, 10.0)
        self.assertTrue(snapshot.ready)
        snapshot = signals.update(80.0, 80.0, 80.0, 10.0)
        self.assertTrue(snapshot.exit_long)

    def test_upper_band_cross_with_positive_ema_trend_sets_long_entry(self) -> None:
        signals = _AdaptiveVolatilitySignals(130, 0.2, 2.5, 5)
        for _ in range(80):
            signals.update(100.0, 100.0, 100.0, 10.0)
        snapshot = signals.update(101.0, 101.0, 101.0, 10.0)
        self.assertTrue(snapshot.enter_long)
        self.assertFalse(snapshot.exit_long)

    def test_reset_clears_signal_warmup(self) -> None:
        signals = _AdaptiveVolatilitySignals(3, 0.2, 2.5, 2)
        for price in (100.0, 101.0, 102.0, 103.0):
            signals.update(price, price, price, 10.0)
        signals.reset()
        snapshot = signals.update(100.0, 100.0, 100.0, 10.0)
        self.assertFalse(snapshot.ready)

    def test_existing_position_or_reserved_order_blocks_another_entry(self) -> None:
        kwargs = dict(
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            price=100.0,
            contract_multiplier=1.0,
            current_equity=100000.0,
            max_equivalent_leverage=1.0,
        )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=100000.0, reserved_open_order_exposure=0.0, **kwargs)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(current_gross_exposure=0.0, reserved_open_order_exposure=100000.0, **kwargs)

    def test_all_python_sources_are_ascii_only(self) -> None:
        package = Path(__file__).resolve().parents[1]
        for source_path in package.rglob("*.py"):
            source = source_path.read_text()
            self.assertTrue(source.isascii(), source_path)


if __name__ == "__main__":
    unittest.main()
