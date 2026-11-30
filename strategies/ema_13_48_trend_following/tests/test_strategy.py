import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ema_13_48_trend_following import Ema1348TrendFollowingStrategy
from strategies.ema_13_48_trend_following import Ema1348TrendFollowingStrategyConfig
from strategies.ema_13_48_trend_following.strategy import _cross_signals


class Ema1348TrendFollowingStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = Ema1348TrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            fast_ema_length=13,
            slow_ema_length=48,
        )

        strategy = Ema1348TrendFollowingStrategy(config)

        self.assertEqual(strategy.config.fast_ema_length, 13)
        self.assertEqual(strategy.config.slow_ema_length, 48)

    def test_entry_requires_fast_ema_crossover(self) -> None:
        enter_long, exit_long = _cross_signals(
            99.0,
            100.0,
            101.0,
            101.0,
            100.0,
            102.0,
        )

        self.assertTrue(enter_long)
        self.assertFalse(exit_long)

    def test_exit_uses_close_crossunder_fast_ema(self) -> None:
        enter_long, exit_long = _cross_signals(
            101.0,
            100.0,
            102.0,
            102.0,
            100.5,
            101.0,
        )

        self.assertFalse(enter_long)
        self.assertTrue(exit_long)

    def test_slow_ema_crossunder_alone_does_not_exit(self) -> None:
        enter_long, exit_long = _cross_signals(
            101.0,
            100.0,
            102.0,
            99.0,
            100.0,
            101.0,
        )

        self.assertFalse(enter_long)
        self.assertFalse(exit_long)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = Ema1348TrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            fast_ema_length=strategy_data["fast_ema_length"],
            slow_ema_length=strategy_data["slow_ema_length"],
            trade_size=strategy_data["trade_size"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertLess(config.fast_ema_length, config.slow_ema_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_ema_length)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            strategy_data["bar_type"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("ema_13_48_trend_following", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, Ema1348TrendFollowingStrategy)
        self.assertIs(descriptor.config_cls, Ema1348TrendFollowingStrategyConfig)

    def test_invalid_period_order_is_rejected(self) -> None:
        config = Ema1348TrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            fast_ema_length=48,
            slow_ema_length=13,
        )

        with self.assertRaisesRegex(ValueError, "fast_ema_length"):
            Ema1348TrendFollowingStrategy(config)


if __name__ == "__main__":
    unittest.main()
