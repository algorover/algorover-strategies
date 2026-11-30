from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timezone
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.fifteen_minute_price_channel_breakout import __all__
from strategies.fifteen_minute_price_channel_breakout.strategy import FifteenMinutePriceChannelBreakoutStrategy
from strategies.fifteen_minute_price_channel_breakout.strategy import FifteenMinutePriceChannelBreakoutStrategyConfig
from strategies.fifteen_minute_price_channel_breakout.strategy import bar_open_hour_minute
from strategies.fifteen_minute_price_channel_breakout.strategy import breakout_direction


def timestamp_ns(hour: int, minute: int, second: int = 0) -> int:
    value = datetime(2026, 8, 20, hour, minute, second, tzinfo=timezone.utc)
    return int(value.timestamp() * 1_000_000_000)


class SignalTest(unittest.TestCase):
    def test_strict_breakouts_preserve_fmz_direction(self) -> None:
        self.assertEqual(breakout_direction(101.0, 100.0, 90.0), OrderSide.BUY)
        self.assertEqual(breakout_direction(89.0, 100.0, 90.0), OrderSide.SELL)
        self.assertIsNone(breakout_direction(100.0, 100.0, 90.0))
        self.assertIsNone(breakout_direction(90.0, 100.0, 90.0))

    def test_close_stamped_bar_maps_to_0915_open(self) -> None:
        self.assertEqual(bar_open_hour_minute(timestamp_ns(9, 30), 15), (9, 15))
        self.assertEqual(bar_open_hour_minute(timestamp_ns(9, 29, 59), 15), (9, 15))


class ConfigTest(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self) -> None:
        config = FifteenMinutePriceChannelBreakoutStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
        )
        self.assertEqual(config.stop_loss_pct, 5.0)
        self.assertEqual(config.session_hour, 9)
        self.assertEqual(config.session_minute, 15)
        self.assertEqual(config.bar_minutes, 15)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = FifteenMinutePriceChannelBreakoutStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), strategy["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy["bar_type"])
        self.assertEqual(market["instrument_id"], strategy["instrument_id"])
        self.assertEqual(market["bar_type"], strategy["bar_type"])
        self.assertGreater(config.order_fraction, 0)
        self.assertGreaterEqual(config.warmup_days, 1)


class PackageContractTest(unittest.TestCase):
    def test_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "FifteenMinutePriceChannelBreakoutStrategy",
                "FifteenMinutePriceChannelBreakoutStrategyConfig",
            ],
        )
        self.assertTrue(issubclass(FifteenMinutePriceChannelBreakoutStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(FifteenMinutePriceChannelBreakoutStrategy, Strategy))

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "fifteen_minute_price_channel_breakout",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, FifteenMinutePriceChannelBreakoutStrategyConfig)
        self.assertIs(descriptor.strategy_cls, FifteenMinutePriceChannelBreakoutStrategy)


if __name__ == "__main__":
    unittest.main()
