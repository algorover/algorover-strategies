import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_confirmation_reversal_trend_tracking import (
    DualConfirmationReversalTrendTracking,
    DualConfirmationReversalTrendTrackingConfig,
)
from strategies.dual_confirmation_reversal_trend_tracking.strategy import _SignalEngine


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualConfirmationReversalTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=15,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            reverse=False,
        )
        strategy = DualConfirmationReversalTrendTracking(config)
        self.assertEqual(strategy.config.length, 15)
        self.assertEqual(strategy.config.k_smoothing, 1)
        self.assertEqual(strategy.config.d_length, 3)
        self.assertEqual(strategy.config.level, 50.0)
        self.assertFalse(strategy.config.reverse)

    def test_floor_pivot_direction_persists_inside_levels(self):
        signals = _SignalEngine(length=3, k_smoothing=1, d_length=2, level=50.0)
        signals.update_daily(high=110.0, low=90.0, close=100.0)
        signals.update_bar(high=112.0, low=109.0, close=111.0)
        self.assertEqual(signals.pivot_position, 1)
        signals.update_bar(high=101.0, low=99.0, close=100.0)
        self.assertEqual(signals.pivot_position, 1)

    def test_combination_is_neutral_until_components_agree(self):
        signals = _SignalEngine(length=2, k_smoothing=1, d_length=1, level=50.0)
        signals.update_daily(high=110.0, low=90.0, close=100.0)
        signals.reversal_position = -1
        self.assertEqual(signals.update_bar(high=112.0, low=109.0, close=111.0), 0)
        signals.reversal_position = 1
        self.assertEqual(signals.update_bar(high=113.0, low=110.0, close=112.0), 1)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DualConfirmationReversalTrendTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            length=strategy_values["length"],
            k_smoothing=strategy_values["k_smoothing"],
            d_length=strategy_values["d_length"],
            level=strategy_values["level"],
            reverse=strategy_values["reverse"],
            daily_bar_spec=strategy_values["daily_bar_spec"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dual_confirmation_reversal_trend_tracking", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualConfirmationReversalTrendTracking)
        self.assertIs(descriptor.config_cls, DualConfirmationReversalTrendTrackingConfig)


if __name__ == "__main__":
    unittest.main()
