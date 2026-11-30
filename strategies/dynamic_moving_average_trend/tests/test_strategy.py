import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_moving_average_trend import (
    DynamicMovingAverageTrend,
    DynamicMovingAverageTrendConfig,
)
from strategies.dynamic_moving_average_trend.strategy import hull_series, hull_trend_signal


class DynamicMovingAverageTrendTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        config = DynamicMovingAverageTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            length=55,
            hull_variation="Hma",
        )
        strategy = DynamicMovingAverageTrend(config)
        self.assertEqual(strategy.config.length, 55)
        self.assertEqual(strategy.config.hull_variation, "Hma")

    def test_hma_trend_direction_matches_source_comparison(self) -> None:
        rising = [float(value) for value in range(1, 100)]
        falling = list(reversed(rising))
        self.assertEqual(hull_trend_signal(rising, 55, "Hma"), 1)
        self.assertEqual(hull_trend_signal(falling, 55, "Hma"), -1)

    def test_all_source_hull_variations_produce_values(self) -> None:
        values = [100.0 + index * 0.25 for index in range(120)]
        for mode in ("Hma", "Ehma", "Thma"):
            with self.subTest(mode=mode):
                self.assertIsNotNone(hull_series(values, 55, mode)[-1])

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DynamicMovingAverageTrendConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            length=strategy_values["length"],
            hull_variation=strategy_values["hull_variation"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            strategy_values["bar_type"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_moving_average_trend", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DynamicMovingAverageTrend)
        self.assertIs(descriptor.config_cls, DynamicMovingAverageTrendConfig)


if __name__ == "__main__":
    unittest.main()
