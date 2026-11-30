from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.vwap_rsi_dynamic_bollinger.strategy import VwapRsiDynamicBollinger
from strategies.vwap_rsi_dynamic_bollinger.strategy import VwapRsiDynamicBollingerConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class VwapRsiDynamicBollingerTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy("vwap_rsi_dynamic_bollinger", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, VwapRsiDynamicBollinger)
        self.assertIs(descriptor.config_cls, VwapRsiDynamicBollingerConfig)

    def test_source_defaults_via_explicit_config(self) -> None:
        config = VwapRsiDynamicBollingerConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )

        self.assertEqual(config.rsi_length, 16)
        self.assertEqual(config.bb_length, 14)
        self.assertEqual(config.bb_std, 2.0)
        self.assertEqual(config.backcandles, 15)
        self.assertEqual(config.atr_length, 7)
        self.assertEqual(config.atr_multiplier, 1.2)
        self.assertEqual(config.tp_sl_ratio, 1.5)
        self.assertEqual(config.long_rsi_threshold, 45.0)
        self.assertEqual(config.short_rsi_threshold, 55.0)
        self.assertEqual(config.long_exit_rsi, 90.0)
        self.assertEqual(config.short_exit_rsi, 10.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(VwapRsiDynamicBollingerConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.trade_size, 0.0)
        self.assertGreaterEqual(config.warmup_days, 1)

    def test_vwap_signal_and_entry_direction_match_source(self) -> None:
        above = VwapRsiDynamicBollinger._vwap_signal((11.0, 12.0), (10.0, 10.0), 2)
        below = VwapRsiDynamicBollinger._vwap_signal((9.0, 8.0), (10.0, 10.0), 2)

        long_side = VwapRsiDynamicBollinger._entry_side(
            close=90.0,
            lower=90.0,
            upper=110.0,
            rsi=44.9,
            vwap_signal=above,
            long_rsi_threshold=45.0,
            short_rsi_threshold=55.0,
        )
        short_side = VwapRsiDynamicBollinger._entry_side(
            close=110.0,
            lower=90.0,
            upper=110.0,
            rsi=55.1,
            vwap_signal=below,
            long_rsi_threshold=45.0,
            short_rsi_threshold=55.0,
        )

        self.assertEqual(long_side, OrderSide.BUY)
        self.assertEqual(short_side, OrderSide.SELL)

    def test_vwap_signal_requires_complete_lookback(self) -> None:
        signal = VwapRsiDynamicBollinger._vwap_signal((11.0,), (10.0,), 2)

        self.assertEqual(signal, 0)

    def test_bollinger_uses_population_deviation(self) -> None:
        bands = VwapRsiDynamicBollinger._bollinger_values((1.0, 2.0, 3.0), 3, 2.0)

        self.assertIsNotNone(bands)
        middle, upper, lower = bands
        self.assertAlmostEqual(middle, 2.0)
        self.assertAlmostEqual(upper, 2.0 + 2.0 * (2.0 / 3.0) ** 0.5)
        self.assertAlmostEqual(lower, 2.0 - 2.0 * (2.0 / 3.0) ** 0.5)

    def test_atr_risk_prices_preserve_ratio_and_direction(self) -> None:
        long_stop, long_target = VwapRsiDynamicBollinger._risk_prices(
            OrderSide.BUY, 100.0, 10.0, 1.2, 1.5
        )
        short_stop, short_target = VwapRsiDynamicBollinger._risk_prices(
            OrderSide.SELL, 100.0, 10.0, 1.2, 1.5
        )

        self.assertAlmostEqual(long_stop, 88.0)
        self.assertAlmostEqual(long_target, 118.0)
        self.assertAlmostEqual(short_stop, 112.0)
        self.assertAlmostEqual(short_target, 82.0)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
