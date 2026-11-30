import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.advantage_moving_average_breakout_trend_following_system import (
    AdvantageMovingAverageBreakoutTrendFollowingSystem,
    AdvantageMovingAverageBreakoutTrendFollowingSystemConfig,
)
from strategies.advantage_moving_average_breakout_trend_following_system.strategy import (
    AtrState,
    EmaState,
    PreviousDonchianState,
    breakout_direction,
)


class SignalHelperTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = AdvantageMovingAverageBreakoutTrendFollowingSystemConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_ema_period=40,
            slow_ema_period=120,
            upper_channel_period=50,
            lower_channel_period=50,
            atr_period=14,
            order_fraction=0.01,
            stop_atr_multiple=4.0,
            initial_capital=50000.0,
            max_pyramiding_entries=4,
        )
        strategy = AdvantageMovingAverageBreakoutTrendFollowingSystem(config)
        self.assertEqual(strategy.config.slow_ema_period, 120)
        self.assertEqual(strategy.config.max_pyramiding_entries, 4)

    def test_ema_uses_sma_seed_then_exponential_updates(self):
        state = EmaState(3)
        self.assertIsNone(state.update(1.0))
        self.assertIsNone(state.update(2.0))
        self.assertEqual(state.update(3.0), 2.0)
        self.assertEqual(state.update(4.0), 3.0)

    def test_atr_uses_wilder_smoothing(self):
        state = AtrState(2)
        self.assertIsNone(state.update(10.0, 8.0, 9.0))
        self.assertEqual(state.update(12.0, 9.0, 11.0), 2.5)
        self.assertEqual(state.update(13.0, 10.0, 12.0), 2.75)

    def test_donchian_excludes_current_bar(self):
        state = PreviousDonchianState(2, 2)
        self.assertIsNone(state.update(10.0, 5.0))
        self.assertIsNone(state.update(12.0, 6.0))
        self.assertEqual(state.update(100.0, 1.0), (12.0, 5.0))

    def test_breakout_direction_preserves_long_and_short_stance(self):
        self.assertEqual(breakout_direction(11.0, 10.0, 9.0, 10.5, 5.0), 1)
        self.assertEqual(breakout_direction(4.0, 8.0, 9.0, 12.0, 5.0), -1)
        self.assertEqual(breakout_direction(11.0, 8.0, 9.0, 10.5, 5.0), 0)


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = AdvantageMovingAverageBreakoutTrendFollowingSystemConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "advantage_moving_average_breakout_trend_following_system"
        , strategies_root=Path(__file__).parents[2])
        self.assertIs(
            descriptor.strategy_cls,
            AdvantageMovingAverageBreakoutTrendFollowingSystem,
        )
        self.assertIs(
            descriptor.config_cls,
            AdvantageMovingAverageBreakoutTrendFollowingSystemConfig,
        )


if __name__ == "__main__":
    unittest.main()
