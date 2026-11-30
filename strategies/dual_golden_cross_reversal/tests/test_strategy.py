import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_golden_cross_reversal import (
    DualGoldenCrossReversal,
    DualGoldenCrossReversalConfig,
)
from strategies.dual_golden_cross_reversal.strategy import (
    combined_signal,
    prime_number_bands,
    reversal_123_signal,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = DualGoldenCrossReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            reversal_length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            tolerance_pct=5.0,
            pnb_length=5,
            reverse=False,
        )
        strategy = DualGoldenCrossReversal(config)
        self.assertEqual(strategy.config.reversal_length, 14)
        self.assertEqual(strategy.config.k_smoothing, 1)
        self.assertEqual(strategy.config.d_length, 3)
        self.assertEqual(strategy.config.level, 50.0)
        self.assertEqual(strategy.config.tolerance_pct, 5.0)
        self.assertEqual(strategy.config.pnb_length, 5)
        self.assertFalse(strategy.config.reverse)

    def test_reversal_signal_direction_and_sticky_state(self):
        self.assertEqual(reversal_123_signal(10, 12, 13, 60, 70, 50, 0), 1)
        self.assertEqual(reversal_123_signal(13, 12, 11, 40, 30, 50, 0), -1)
        self.assertEqual(reversal_123_signal(10, 11, 10, 55, 45, 50, 1), 1)

    def test_prime_number_bands_match_integer_pine_loops(self):
        self.assertEqual(prime_number_bands(100.0, 5.0, 0.0, 0.0), (101.0, 97.0))

    def test_combined_signal_requires_agreement_and_supports_reverse(self):
        self.assertEqual(combined_signal(1, 1, False), 1)
        self.assertEqual(combined_signal(-1, -1, False), -1)
        self.assertEqual(combined_signal(1, -1, False), 0)
        self.assertEqual(combined_signal(1, 1, True), -1)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DualGoldenCrossReversalConfig(**values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24 * 60, 16 * 4 * 60)

    def test_marketplace_version_and_local_discovery(self):
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")
        resolved = resolve_strategy("dual_golden_cross_reversal", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()
