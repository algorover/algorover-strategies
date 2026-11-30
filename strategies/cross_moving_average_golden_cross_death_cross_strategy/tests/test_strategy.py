from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.cross_moving_average_golden_cross_death_cross_strategy.strategy import (
    _DonchianMidpoint,
)
from strategies.cross_moving_average_golden_cross_death_cross_strategy.strategy import (
    CrossMovingAverageGoldenCrossDeathCrossStrategyConfig,
)
from strategies.cross_moving_average_golden_cross_death_cross_strategy.strategy import (
    chikou_position,
)
from strategies.cross_moving_average_golden_cross_death_cross_strategy.strategy import (
    cooldown_allows_entry,
)
from strategies.cross_moving_average_golden_cross_death_cross_strategy.strategy import (
    source_signals,
)


class SignalTests(unittest.TestCase):
    def test_bullish_twist_enters_long(self) -> None:
        self.assertEqual(
            source_signals(
                open_price=12.5,
                close_price=13.0,
                tenkan=10.0,
                senkou_span_a=12.0,
                senkou_span_b=9.0,
                previous_bullish_kumo=False,
                previous_bearish_kumo=True,
            ),
            (True, False),
        )

    def test_bearish_twist_exits_long(self) -> None:
        self.assertEqual(
            source_signals(
                open_price=8.5,
                close_price=8.0,
                tenkan=9.0,
                senkou_span_a=9.5,
                senkou_span_b=10.0,
                previous_bullish_kumo=True,
                previous_bearish_kumo=False,
            ),
            (False, True),
        )

    def test_chikou_filter_can_block_an_entry(self) -> None:
        go_long, _ = source_signals(
            open_price=12.5,
            close_price=13.0,
            tenkan=10.0,
            senkou_span_a=12.0,
            senkou_span_b=9.0,
            previous_bullish_kumo=False,
            previous_bearish_kumo=True,
            below_chikou=False,
        )
        self.assertFalse(go_long)


class SeriesTests(unittest.TestCase):
    def test_donchian_midpoint_waits_for_its_full_window(self) -> None:
        window = _DonchianMidpoint(3)
        self.assertIsNone(window.update(11.0, 8.0))
        self.assertIsNone(window.update(13.0, 9.0))
        self.assertEqual(window.update(12.0, 7.0), 10.0)

    def test_chikou_indexes_match_the_pine_offsets(self) -> None:
        values = [float(value) for value in range(1, 8)]
        self.assertEqual(chikou_position(values, offset=2), (True, False))
        self.assertIsNone(chikou_position(values[:5], offset=2))

    def test_cooldown_uses_only_the_requested_previous_periods(self) -> None:
        self.assertFalse(cooldown_allows_entry([True, False, False], 3))
        self.assertTrue(cooldown_allows_entry([True, False, False], 2))
        self.assertTrue(cooldown_allows_entry([True], 0))


class ConfigurationTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = CrossMovingAverageGoldenCrossDeathCrossStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            tenkan_period=9,
            kijun_period=26,
            senkou_span_b_period=52,
            offset=26,
            cooldown_period=5,
            use_chikou=False,
        )
        self.assertEqual(config.tenkan_period, 9)
        self.assertEqual(config.kijun_period, 26)
        self.assertEqual(config.senkou_span_b_period, 52)
        self.assertEqual(config.offset, 26)
        self.assertEqual(config.cooldown_period, 5)
        self.assertFalse(config.use_chikou)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        config = CrossMovingAverageGoldenCrossDeathCrossStrategyConfig(
            **preset["strategy"]
        )
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(
            config.warmup_days,
            max(config.senkou_span_b_period, 2 * config.offset + 2),
        )


if __name__ == "__main__":
    unittest.main()
