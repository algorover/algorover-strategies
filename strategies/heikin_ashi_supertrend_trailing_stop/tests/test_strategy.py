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

from algorover_backtest_core.discovery import resolve_strategy
from strategies.heikin_ashi_supertrend_trailing_stop import HeikinAshiSupertrendTrailingStopStrategy
from strategies.heikin_ashi_supertrend_trailing_stop import HeikinAshiSupertrendTrailingStopStrategyConfig
from strategies.heikin_ashi_supertrend_trailing_stop.strategy import CciTrailingStopState
from strategies.heikin_ashi_supertrend_trailing_stop.strategy import HeikinAshiState
from strategies.heikin_ashi_supertrend_trailing_stop.strategy import crossed
from strategies.heikin_ashi_supertrend_trailing_stop.strategy import is_market_close
from strategies.heikin_ashi_supertrend_trailing_stop.strategy import next_latch


class HeikinAshiSupertrendTrailingStopRulesTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = HeikinAshiSupertrendTrailingStopStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            atr_period=4,
            factor=2.0,
            cci_period=20,
            cci_atr_period=5,
            cci_multiplier=1.0,
            exit_hour=15,
            exit_minute=15,
            quantity=1.0,
            warmup_days=10,
        )

        self.assertEqual(config.atr_period, 4)
        self.assertEqual(config.factor, 2.0)
        self.assertEqual(config.cci_period, 20)
        self.assertEqual(config.cci_atr_period, 5)
        self.assertEqual(config.cci_multiplier, 1.0)
        self.assertEqual((config.exit_hour, config.exit_minute), (15, 15))

    def test_heikin_ashi_uses_recursive_open_and_source_extremes(self) -> None:
        state = HeikinAshiState()
        first = state.update(10.0, 14.0, 8.0, 12.0)
        second = state.update(12.0, 16.0, 11.0, 15.0)

        self.assertEqual(first.open, 11.0)
        self.assertEqual(first.close, 11.0)
        self.assertEqual((first.high, first.low), (14.0, 8.0))
        self.assertEqual(second.open, 11.0)
        self.assertEqual(second.close, 13.5)

    def test_cci_trailing_line_uses_source_defaults(self) -> None:
        state = CciTrailingStopState(cci_period=3, atr_period=2, multiplier=1.0)

        self.assertIsNone(state.update(11.0, 9.0, 10.0))
        self.assertIsNone(state.update(12.0, 10.0, 11.0))
        self.assertEqual(state.update(13.0, 11.0, 12.0), 9.0)
        self.assertEqual(state.update(14.0, 12.0, 13.0), 10.0)

    def test_cross_and_daily_exit_match_four_hour_bar_semantics(self) -> None:
        self.assertTrue(crossed(9.0, 10.0, 11.0, 10.0))
        self.assertTrue(crossed(11.0, 10.0, 9.0, 10.0))
        self.assertFalse(crossed(None, 10.0, 11.0, 10.0))

        before = datetime(2026, 8, 20, 16, tzinfo=timezone.utc)
        exit_bar = datetime(2026, 8, 20, 20, tzinfo=timezone.utc)
        after = datetime(2026, 8, 21, 0, tzinfo=timezone.utc)
        self.assertFalse(is_market_close(int(before.timestamp() * 1_000_000_000), 15, 15))
        self.assertTrue(is_market_close(int(exit_bar.timestamp() * 1_000_000_000), 15, 15))
        self.assertFalse(is_market_close(int(after.timestamp() * 1_000_000_000), 15, 15))

    def test_signal_latches_use_entry_first_and_require_state_changes(self) -> None:
        self.assertEqual(next_latch(0, True, False), 1)
        self.assertEqual(next_latch(1, True, True), 1)
        self.assertEqual(next_latch(1, False, True), 2)
        self.assertEqual(next_latch(2, False, False), 2)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_config = payload["strategy"]
        config = HeikinAshiSupertrendTrailingStopStrategyConfig(**strategy_config)

        self.assertEqual(str(config.instrument_id), strategy_config["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy_config["bar_type"])
        self.assertTrue(strategy_config["bar_type"].startswith(f"{strategy_config['instrument_id']}-"))
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy_config["bar_type"])

    def test_package_exports_and_discovery(self) -> None:
        import strategies.heikin_ashi_supertrend_trailing_stop as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [value for value in exported if isinstance(value, type) and issubclass(value, StrategyConfig)]
        strategies = [value for value in exported if isinstance(value, type) and issubclass(value, Strategy)]

        self.assertEqual(configs, [HeikinAshiSupertrendTrailingStopStrategyConfig])
        self.assertEqual(strategies, [HeikinAshiSupertrendTrailingStopStrategy])
        descriptor = resolve_strategy("heikin_ashi_supertrend_trailing_stop", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, HeikinAshiSupertrendTrailingStopStrategyConfig)
        self.assertIs(descriptor.strategy_cls, HeikinAshiSupertrendTrailingStopStrategy)


if __name__ == "__main__":
    unittest.main()
