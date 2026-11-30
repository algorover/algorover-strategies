from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.vwap_atr_trend_reversal as package
from algorover_backtest_core.discovery import resolve_strategy
from strategies.vwap_atr_trend_reversal.strategy import ModifiedAtrState
from strategies.vwap_atr_trend_reversal.strategy import RollingWma
from strategies.vwap_atr_trend_reversal.strategy import VwapAtrTrendReversal
from strategies.vwap_atr_trend_reversal.strategy import VwapAtrTrendReversalConfig
from strategies.vwap_atr_trend_reversal.strategy import WeeklyVwapState
from strategies.vwap_atr_trend_reversal.strategy import entry_levels


class VwapAtrTrendReversalTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_defaults(self):
        config = VwapAtrTrendReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )

        self.assertEqual(config.length, 9)
        self.assertEqual(config.atr_percent, 91.0)
        self.assertEqual(config.trade_size, 1.0)
        self.assertIsNotNone(VwapAtrTrendReversal(config))

    def test_rolling_wma_weights_recent_values_more_heavily(self):
        wma = RollingWma(3)

        self.assertIsNone(wma.update(1.0))
        self.assertIsNone(wma.update(2.0))
        self.assertAlmostEqual(wma.update(3.0), 14.0 / 6.0)

    def test_modified_atr_matches_nested_wma_calculation(self):
        state = ModifiedAtrState(4)

        values = [state.update(i + 2.0, i, i + 1.0) for i in range(5)]

        self.assertEqual(values[:4], [None, None, None, None])
        self.assertAlmostEqual(values[4], 2.0)

    def test_weekly_vwap_resets_on_utc_monday(self):
        state = WeeklyVwapState()

        sunday = int(datetime(2026, 5, 24, 23, tzinfo=timezone.utc).timestamp() * 1e9)
        monday = int(datetime(2026, 5, 25, 0, tzinfo=timezone.utc).timestamp() * 1e9)
        self.assertEqual(state.update(sunday, 100.0, 2.0), 100.0)
        self.assertEqual(state.update(sunday + 1, 110.0, 1.0), 310.0 / 3.0)
        self.assertEqual(state.update(monday, 90.0, 4.0), 90.0)

    def test_entry_levels_preserve_source_direction_and_offsets(self):
        self.assertEqual(
            entry_levels(close=100.0, vwap=90.0, modified_atr=10.0, atr_percent=91.0),
            (109.1, None),
        )
        self.assertEqual(
            entry_levels(close=100.0, vwap=110.0, modified_atr=10.0, atr_percent=91.0),
            (None, 90.9),
        )
        self.assertEqual(
            entry_levels(close=100.0, vwap=100.0, modified_atr=10.0, atr_percent=91.0),
            (None, None),
        )

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = VwapAtrTrendReversalConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            length=strategy["length"],
            atr_percent=strategy["atr_percent"],
            trade_size=strategy["trade_size"],
            warmup_days=strategy["warmup_days"],
        )

        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy("vwap_atr_trend_reversal", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(resolved.config_cls, VwapAtrTrendReversalConfig)
        self.assertIs(resolved.strategy_cls, VwapAtrTrendReversal)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]

        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [VwapAtrTrendReversalConfig])
        self.assertEqual(strategies, [VwapAtrTrendReversal])


if __name__ == "__main__":
    unittest.main()
