from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.triple_ema_exodus import __all__
from strategies.triple_ema_exodus.strategy import TripleEmaExodus
from strategies.triple_ema_exodus.strategy import TripleEmaExodusConfig
from strategies.triple_ema_exodus.strategy import _TripleEmaMacd
from strategies.triple_ema_exodus.strategy import ema_cross_direction
from strategies.triple_ema_exodus.strategy import entry_direction
from strategies.triple_ema_exodus.strategy import macd_cross_direction
from strategies.triple_ema_exodus.strategy import stop_triggered


class SourceBehaviorTest(unittest.TestCase):
    def test_explicit_source_defaults_are_accepted(self) -> None:
        config = TripleEmaExodusConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            cross_window_bars=4,
            quantity=0.016,
            stop_loss_pct=1.0,
            reward_risk_ratio=5.0,
            ema_fast_period=8,
            ema_medium_period=34,
            ema_slow_period=89,
            macd_fast_period=16,
            macd_slow_period=26,
            macd_signal_period=9,
            warmup_days=4,
        )
        self.assertEqual(config.cross_window_bars, 4)
        self.assertEqual(config.quantity, 0.016)
        self.assertEqual(config.stop_loss_pct, 1.0)
        self.assertEqual(config.reward_risk_ratio, 5.0)

    def test_ema_cross_direction_matches_source_comparisons(self) -> None:
        self.assertEqual(ema_cross_direction(9.0, 11.0, 10.0, 10.0), 1)
        self.assertEqual(ema_cross_direction(11.0, 9.0, 10.0, 10.0), 2)
        self.assertEqual(ema_cross_direction(9.0, 9.5, 10.0, 10.0), 0)

    def test_macd_zero_transition_matches_source(self) -> None:
        self.assertEqual(macd_cross_direction(-0.5, 0.25), 1)
        self.assertEqual(macd_cross_direction(0.5, -0.25), 2)
        self.assertEqual(macd_cross_direction(-0.5, 0.0), 0)
        self.assertEqual(macd_cross_direction(0.0, 0.5), 0)

    def test_entry_requires_matching_recent_crosses_and_difference_side(self) -> None:
        self.assertEqual(entry_direction(1, 1, 0.0, 4, 4, 4), 1)
        self.assertEqual(entry_direction(2, 2, -0.01, 1, 4, 4), 2)
        self.assertEqual(entry_direction(1, 1, 0.1, 5, 0, 4), 0)
        self.assertEqual(entry_direction(2, 2, 0.0, 0, 0, 4), 0)

    def test_stop_boundaries_are_strict_and_symmetric(self) -> None:
        self.assertFalse(stop_triggered(True, 100.0, 99.0, 1.0, 5.0))
        self.assertTrue(stop_triggered(True, 100.0, 98.99, 1.0, 5.0))
        self.assertFalse(stop_triggered(True, 100.0, 105.0, 1.0, 5.0))
        self.assertTrue(stop_triggered(True, 100.0, 105.01, 1.0, 5.0))
        self.assertTrue(stop_triggered(False, 100.0, 101.01, 1.0, 5.0))
        self.assertTrue(stop_triggered(False, 100.0, 94.99, 1.0, 5.0))

    def test_all_source_indicators_warm_up_on_hourly_closes(self) -> None:
        indicators = _TripleEmaMacd(8, 34, 89, 16, 26, 9)
        values = None
        for close in range(100):
            values = indicators.update_raw(float(close + 1))
        self.assertIsNotNone(values)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["TripleEmaExodus", "TripleEmaExodusConfig"])
        self.assertTrue(issubclass(TripleEmaExodusConfig, StrategyConfig))
        self.assertTrue(issubclass(TripleEmaExodus, Strategy))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = TripleEmaExodusConfig(**strategy)
        self.assertEqual(str(config.instrument_id), strategy["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy["bar_type"])
        self.assertLess(config.ema_fast_period, config.ema_medium_period)
        self.assertLess(config.ema_medium_period, config.ema_slow_period)
        self.assertLess(config.macd_fast_period, config.macd_slow_period)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy["instrument_id"])
        self.assertEqual(market["bar_type"], strategy["bar_type"])


if __name__ == "__main__":
    unittest.main()
