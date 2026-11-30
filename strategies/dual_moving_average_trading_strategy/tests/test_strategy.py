import json
import unittest
from datetime import UTC, datetime
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_trading_strategy import (
    DualMovingAverageTradingStrategy,
)
from strategies.dual_moving_average_trading_strategy import (
    DualMovingAverageTradingStrategyConfig,
)
from strategies.dual_moving_average_trading_strategy.strategy import (
    _entry_signal,
    _is_entry_session,
    _trend_state,
)


class DualMovingAverageTradingStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            short_length=5,
            long_length=21,
        )

        strategy = DualMovingAverageTradingStrategy(config)

        self.assertEqual(strategy.config.short_length, 5)
        self.assertEqual(strategy.config.long_length, 21)

    def test_trend_state_preserves_source_direction(self) -> None:
        self.assertEqual(_trend_state(103.0, 102.0, 100.0), 1)
        self.assertEqual(_trend_state(97.0, 98.0, 100.0), -1)
        self.assertEqual(_trend_state(101.0, 102.0, 100.0), 0)
        self.assertEqual(_trend_state(100.0, 100.0, 100.0), 0)

    def test_entry_requires_new_state_inside_session(self) -> None:
        self.assertEqual(_entry_signal(0, 1, True), 1)
        self.assertEqual(_entry_signal(0, -1, True), -1)
        self.assertEqual(_entry_signal(1, 1, True), 0)
        self.assertEqual(_entry_signal(0, 1, False), 0)

    def test_entry_session_boundaries_use_utc(self) -> None:
        def timestamp_ns(hour: int, minute: int = 0) -> int:
            value = datetime(2026, 8, 17, hour, minute, tzinfo=UTC)
            return int(value.timestamp() * 1_000_000_000)

        self.assertFalse(_is_entry_session(timestamp_ns(3, 59)))
        self.assertTrue(_is_entry_session(timestamp_ns(4)))
        self.assertTrue(_is_entry_session(timestamp_ns(14, 59)))
        self.assertFalse(_is_entry_session(timestamp_ns(15)))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualMovingAverageTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            short_length=strategy_data["short_length"],
            long_length=strategy_data["long_length"],
            trade_size=strategy_data["trade_size"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertLess(config.short_length, config.long_length)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(
            payload["backtest"]["markets"][0]["instrument_id"],
            strategy_data["instrument_id"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dual_moving_average_trading_strategy", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, DualMovingAverageTradingStrategy)
        self.assertIs(
            descriptor.config_cls,
            DualMovingAverageTradingStrategyConfig,
        )

    def test_invalid_period_order_is_rejected(self) -> None:
        config = DualMovingAverageTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            short_length=21,
            long_length=5,
        )

        with self.assertRaisesRegex(ValueError, "short_length"):
            DualMovingAverageTradingStrategy(config)


if __name__ == "__main__":
    unittest.main()
