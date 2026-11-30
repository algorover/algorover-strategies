from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy

from strategies.macd_supertrend_combination.strategy import MacdSupertrendCombinationStrategy
from strategies.macd_supertrend_combination.strategy import MacdSupertrendCombinationStrategyConfig
from strategies.macd_supertrend_combination.strategy import _PineEma
from strategies.macd_supertrend_combination.strategy import _PineRma


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class MacdSupertrendCombinationStrategyTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "macd_supertrend_combination",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, MacdSupertrendCombinationStrategy)
        self.assertIs(descriptor.config_cls, MacdSupertrendCombinationStrategyConfig)

    def test_source_defaults_are_representable_by_explicit_config(self) -> None:
        config = MacdSupertrendCombinationStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            fast_length=12,
            slow_length=26,
            signal_length=9,
            supertrend_atr_length=10,
            supertrend_factor=3.0,
            warmup_days=2,
        )

        self.assertEqual(config.fast_length, 12)
        self.assertEqual(config.slow_length, 26)
        self.assertEqual(config.signal_length, 9)
        self.assertEqual(config.supertrend_atr_length, 10)
        self.assertEqual(config.supertrend_factor, 3.0)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(MacdSupertrendCombinationStrategyConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_length + config.signal_length - 1)

    def test_pine_averages_use_sma_seeds(self) -> None:
        ema = _PineEma(3)
        rma = _PineRma(3)

        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)
        self.assertIsNone(rma.update(1.0))
        self.assertIsNone(rma.update(2.0))
        self.assertEqual(rma.update(3.0), 2.0)
        self.assertEqual(rma.update(5.0), 3.0)

    def test_signals_preserve_persistent_source_comparisons(self) -> None:
        self.assertEqual(
            MacdSupertrendCombinationStrategy._signals(
                close=105.0,
                macd=2.0,
                signal=1.0,
                supertrend=100.0,
            ),
            (True, False, False, True),
        )
        self.assertEqual(
            MacdSupertrendCombinationStrategy._signals(
                close=95.0,
                macd=-2.0,
                signal=-1.0,
                supertrend=100.0,
            ),
            (False, True, True, False),
        )

    def test_supertrend_filter_can_block_entry_without_blocking_macd_exit(self) -> None:
        self.assertEqual(
            MacdSupertrendCombinationStrategy._signals(
                close=95.0,
                macd=2.0,
                signal=1.0,
                supertrend=100.0,
            ),
            (False, False, False, True),
        )
        self.assertEqual(
            MacdSupertrendCombinationStrategy._signals(
                close=105.0,
                macd=-2.0,
                signal=-1.0,
                supertrend=100.0,
            ),
            (False, False, True, False),
        )

    def test_equal_macd_values_hold_positions(self) -> None:
        self.assertEqual(
            MacdSupertrendCombinationStrategy._signals(
                close=100.0,
                macd=1.0,
                signal=1.0,
                supertrend=99.0,
            ),
            (False, False, False, False),
        )

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertTrue(marketplace["version"])

    def test_package_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()
