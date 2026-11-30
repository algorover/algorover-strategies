from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.moving_average_bollinger_bands_breakout import __all__
from strategies.moving_average_bollinger_bands_breakout.strategy import CrossSignals
from strategies.moving_average_bollinger_bands_breakout.strategy import MovingAverageBollingerBandsBreakoutConfig
from strategies.moving_average_bollinger_bands_breakout.strategy import PineEma
from strategies.moving_average_bollinger_bands_breakout.strategy import WilderAtr
from strategies.moving_average_bollinger_bands_breakout.strategy import build_trade_levels
from strategies.moving_average_bollinger_bands_breakout.strategy import calculate_trailing_stop
from strategies.moving_average_bollinger_bands_breakout.strategy import evaluate_crosses
from strategies.moving_average_bollinger_bands_breakout.strategy import risk_sized_quantity


class IndicatorTest(unittest.TestCase):
    def test_ema_uses_first_value_then_exponential_updates(self) -> None:
        indicator = PineEma(period=3)
        indicator.update(1.0)
        self.assertEqual(indicator.value, 1.0)
        indicator.update(2.0)
        self.assertEqual(indicator.value, 1.5)
        indicator.update(6.0)
        self.assertEqual(indicator.value, 3.75)

    def test_atr_uses_simple_seed_then_wilder_updates(self) -> None:
        indicator = WilderAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        self.assertIsNone(indicator.value)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(indicator.value or 0.0, 22.0 / 9.0)

    def test_ut_stop_and_crosses_preserve_source_branching(self) -> None:
        first = calculate_trailing_stop(None, None, 100.0, 2.0, 3.0)
        self.assertEqual(first, 94.0)
        rising = calculate_trailing_stop(first, 100.0, 105.0, 2.0, 3.0)
        self.assertEqual(rising, 99.0)
        self.assertEqual(
            evaluate_crosses(100.0, 101.0, 103.0, 102.0),
            CrossSignals(buy=True, sell=False),
        )
        self.assertEqual(
            evaluate_crosses(100.0, 99.0, 97.0, 98.0),
            CrossSignals(buy=False, sell=True),
        )


class RiskManagementTest(unittest.TestCase):
    def test_long_and_short_levels_preserve_source_direction(self) -> None:
        long_levels = build_trade_levels(1, 100.0, 2.0, 1.5, 0.75, 3.0)
        self.assertEqual(long_levels.stop, 97.0)
        self.assertEqual(long_levels.breakeven, 102.25)
        self.assertEqual(long_levels.take_profit, 109.0)
        short_levels = build_trade_levels(-1, 100.0, 2.0, 1.5, 0.75, 3.0)
        self.assertEqual(short_levels.stop, 103.0)
        self.assertEqual(short_levels.breakeven, 97.75)
        self.assertEqual(short_levels.take_profit, 91.0)

    def test_risk_sizing_uses_equity_percent_and_stop_distance(self) -> None:
        self.assertEqual(risk_sized_quantity(10000.0, 2.5, 50.0), 5.0)
        self.assertEqual(risk_sized_quantity(10000.0, 2.5, 0.0), 0.0)


class PackageTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = MovingAverageBollingerBandsBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_period=200,
            ut_atr_period=1,
            ut_key_value=3.0,
            stop_atr_period=14,
            stop_atr_multiplier=1.5,
            risk_percent=2.5,
            breakeven_reward_long=0.75,
            take_profit_reward_long=3.0,
            breakeven_reward_short=0.75,
            take_profit_reward_short=3.0,
            take_profit_percent=50.0,
            long_positions=True,
            short_positions=True,
            warmup_days=10,
            trade_start_ns=1,
        )
        self.assertEqual(config.ema_period, 200)
        self.assertEqual(config.ut_atr_period, 1)
        self.assertEqual(config.ut_key_value, 3.0)
        self.assertEqual(config.stop_atr_period, 14)
        self.assertEqual(config.stop_atr_multiplier, 1.5)
        self.assertEqual(config.risk_percent, 2.5)
        self.assertEqual(config.take_profit_percent, 50.0)
        self.assertTrue(config.long_positions)
        self.assertTrue(config.short_positions)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = MovingAverageBollingerBandsBreakoutConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{key: value for key, value in strategy.items() if key not in {"instrument_id", "bar_type"}},
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_period)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "MovingAverageBollingerBandsBreakoutConfig",
                "MovingAverageBollingerBandsBreakoutStrategy",
            ],
        )

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("moving_average_bollinger_bands_breakout", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(resolved.strategy_cls.__name__, "MovingAverageBollingerBandsBreakoutStrategy")
        self.assertEqual(resolved.config_cls.__name__, "MovingAverageBollingerBandsBreakoutConfig")


if __name__ == "__main__":
    unittest.main()
