from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dual_moving_average_crossover_scalping_strategy.strategy import (
    DualMovingAverageCrossoverScalpingStrategy,
)
from strategies.dual_moving_average_crossover_scalping_strategy.strategy import (
    DualMovingAverageCrossoverScalpingStrategyConfig,
)
from strategies.dual_moving_average_crossover_scalping_strategy.strategy import (
    simple_moving_average,
)
from strategies.dual_moving_average_crossover_scalping_strategy.strategy import source_entry_side


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])



class DualMovingAverageCrossoverScalpingStrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageCrossoverScalpingStrategyConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            ma_length=50,
            confirm_bars=2,
            warmup_days=5,
        )
        strategy = DualMovingAverageCrossoverScalpingStrategy(config)
        self.assertEqual(strategy.config.ma_length, 50)
        self.assertEqual(strategy.config.confirm_bars, 2)

    def test_simple_moving_average_uses_latest_complete_window(self) -> None:
        self.assertEqual(simple_moving_average([1.0, 2.0, 3.0, 4.0], 3), 3.0)
        with self.assertRaises(ValueError):
            simple_moving_average([1.0], 2)

    def test_long_signal_requires_exact_count_and_all_filters(self) -> None:
        signal = source_entry_side(
            current_open=102.0,
            current_close=104.0,
            previous_open=100.0,
            previous_close=103.0,
            moving_average=101.0,
            above_count=2,
            below_count=0,
            confirm_bars=2,
        )
        self.assertEqual(signal, "buy")
        self.assertIsNone(
            source_entry_side(
                current_open=102.0,
                current_close=104.0,
                previous_open=100.0,
                previous_close=103.0,
                moving_average=101.0,
                above_count=3,
                below_count=0,
                confirm_bars=2,
            ),
        )

    def test_short_signal_preserves_source_direction_and_filters(self) -> None:
        signal = source_entry_side(
            current_open=98.0,
            current_close=96.0,
            previous_open=100.0,
            previous_close=97.0,
            moving_average=99.0,
            above_count=0,
            below_count=2,
            confirm_bars=2,
        )
        self.assertEqual(signal, "sell")
        self.assertIsNone(
            source_entry_side(
                current_open=95.0,
                current_close=96.0,
                previous_open=100.0,
                previous_close=97.0,
                moving_average=99.0,
                above_count=0,
                below_count=2,
                confirm_bars=2,
            ),
        )

    def test_invalid_fraction_and_warmup_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DualMovingAverageCrossoverScalpingStrategy(
                DualMovingAverageCrossoverScalpingStrategyConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    order_fraction=1.1,
                ),
            )
        with self.assertRaises(ValueError):
            DualMovingAverageCrossoverScalpingStrategy(
                DualMovingAverageCrossoverScalpingStrategyConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    ma_length=200,
                    warmup_days=5,
                ),
            )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_payload = dict(payload["strategy"])
        strategy_payload["instrument_id"] = InstrumentId.from_str(
            strategy_payload["instrument_id"],
        )
        strategy_payload["bar_type"] = BarType.from_str(strategy_payload["bar_type"])
        config = DualMovingAverageCrossoverScalpingStrategyConfig(**strategy_payload)
        strategy = DualMovingAverageCrossoverScalpingStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertIsInstance(strategy, DualMovingAverageCrossoverScalpingStrategy)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dual_moving_average_crossover_scalping_strategy")
        self.assertIs(descriptor.strategy_cls, DualMovingAverageCrossoverScalpingStrategy)
        self.assertIs(descriptor.config_cls, DualMovingAverageCrossoverScalpingStrategyConfig)


if __name__ == "__main__":
    unittest.main()
