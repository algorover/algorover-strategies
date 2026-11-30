import json
import unittest
from datetime import date, timedelta
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.multi_timeframe_heiken_ashi_crossover import (
    MultiTimeframeHeikenAshiCrossover,
)
from strategies.multi_timeframe_heiken_ashi_crossover import (
    MultiTimeframeHeikenAshiCrossoverConfig,
)
from strategies.multi_timeframe_heiken_ashi_crossover.strategy import _HeikinAshiState
from strategies.multi_timeframe_heiken_ashi_crossover.strategy import _MultiTimeframeHeikinAshi
from strategies.multi_timeframe_heiken_ashi_crossover.strategy import _RawCandle
from strategies.multi_timeframe_heiken_ashi_crossover.strategy import _signal_state


class MultiTimeframeHeikenAshiCrossoverTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = MultiTimeframeHeikenAshiCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            timeframe_1="D",
            timeframe_2="W",
            timeframe_3="M",
            long_enabled=True,
            short_enabled=False,
        )
        strategy = MultiTimeframeHeikenAshiCrossover(config)
        self.assertEqual(strategy.timeframes, ("D", "W", "M"))
        self.assertTrue(strategy.config.long_enabled)
        self.assertFalse(strategy.config.short_enabled)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = MultiTimeframeHeikenAshiCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            timeframe_1=strategy_data["timeframe_1"],
            timeframe_2=strategy_data["timeframe_2"],
            timeframe_3=strategy_data["timeframe_3"],
            long_enabled=strategy_data["long_enabled"],
            short_enabled=strategy_data["short_enabled"],
            order_fraction=strategy_data["order_fraction"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days, 31)

    def test_heikin_ashi_state_preserves_source_direction_codes(self):
        state = _HeikinAshiState()
        self.assertEqual(state.update(_RawCandle(10.0, 16.0, 9.0, 14.0)), 2)
        self.assertEqual(state.update(_RawCandle(13.0, 13.0, 5.0, 6.0)), 1)

    def test_calendar_aggregates_update_only_when_each_period_completes(self):
        signals = _MultiTimeframeHeikinAshi()
        start = date(2026, 3, 1)
        result = {}
        for offset in range(31):
            trading_day = start + timedelta(days=offset)
            price = 100.0 + offset
            result = signals.update(trading_day, price, price + 2.0, price - 1.0, price + 1.0)
            self.assertIsNotNone(result["D"])
            if offset == 0:
                self.assertIsNotNone(result["W"])
                self.assertIsNone(result["M"])
        self.assertIsNotNone(result["W"])
        self.assertIsNotNone(result["M"])

    def test_signal_state_preserves_entries_and_opposite_color_exits(self):
        self.assertEqual(
            _signal_state({"D": 2, "W": 2, "M": 2}, ("D", "W", "M")),
            (True, False, False, True),
        )
        self.assertEqual(
            _signal_state({"D": 1, "W": 2, "M": 3}, ("D", "W", "M")),
            (False, False, True, True),
        )
        self.assertEqual(
            _signal_state({"D": 1, "W": 1, "M": 1}, ("D", "W", "M")),
            (False, True, True, False),
        )

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "multi_timeframe_heiken_ashi_crossover",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, MultiTimeframeHeikenAshiCrossover)
        self.assertIs(descriptor.config_cls, MultiTimeframeHeikenAshiCrossoverConfig)


if __name__ == "__main__":
    unittest.main()
