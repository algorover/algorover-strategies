import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_indicator_slight_reversal import (
    DualIndicatorSlightReversal,
    DualIndicatorSlightReversalConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = DualIndicatorSlightReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            r_length=32,
            s_length=5,
            u_length=5,
            smooth_length=3,
            reverse=False,
        )
        strategy = DualIndicatorSlightReversal(config)
        self.assertEqual(strategy.config.r_length, 32)
        self.assertFalse(strategy.config.reverse)

    def test_component_agreement_and_disagreement(self):
        strategy = DualIndicatorSlightReversal(
            DualIndicatorSlightReversalConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                length=2,
                d_length=2,
                r_length=2,
                s_length=2,
                u_length=2,
            ),
        )
        for index in range(30):
            close = 100.0 + index if index < 15 else 130.0 - index
            result = strategy._advance_values(close + 2.0, close - 2.0, close)
            self.assertIn(result, (-1, 0, 1))
        self.assertEqual(strategy._combine_positions(1, 1), 1)
        self.assertEqual(strategy._combine_positions(-1, -1), -1)
        self.assertEqual(strategy._combine_positions(1, -1), 0)
        self.assertEqual(strategy._combine_positions(0, 1), 0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_data = payload["strategy"]
        config = DualIndicatorSlightReversalConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery(self):
        resolved = resolve_strategy(
            "dual_indicator_slight_reversal",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(resolved)

    def test_marketplace_version_is_assigned_version(self):
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        # The orchestrator bumps the version after replay; it must never go below 0.2.2.
        version = tuple(int(part) for part in manifest["version"].split("."))
        self.assertGreaterEqual(version, (0, 2, 2))


if __name__ == "__main__":
    unittest.main()
