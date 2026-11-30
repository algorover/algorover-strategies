from __future__ import annotations

import importlib
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ao_ema_trend_following.strategy import AoEmaTrendFollowing
from strategies.ao_ema_trend_following.strategy import AoEmaTrendFollowingConfig
from strategies.ao_ema_trend_following.strategy import entry_signal
from strategies.ao_ema_trend_following.strategy import protective_exit
from strategies.ao_ema_trend_following.strategy import protective_levels


ROOT = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


def make_config(**overrides) -> AoEmaTrendFollowingConfig:
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "ao_fast_period": 5,
        "ao_slow_period": 34,
        "ema_fast_period": 20,
        "ema_slow_period": 200,
        "rsi_period": 7,
        "profit_pct": 10.0,
        "stop_pct": 5.0,
        "order_fraction": 0.10,
        "allow_long": True,
        "allow_short": True,
        "warmup_days": 1,
    }
    values.update(overrides)
    return AoEmaTrendFollowingConfig(**values)


class AoEmaTrendFollowingTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = make_config()
        strategy = AoEmaTrendFollowing(config)
        self.assertEqual(config.ao_fast_period, 5)
        self.assertEqual(config.ao_slow_period, 34)
        self.assertEqual(config.ema_fast_period, 20)
        self.assertEqual(config.ema_slow_period, 200)
        self.assertEqual(config.rsi_period, 7)
        self.assertEqual(float(config.profit_pct), 10.0)
        self.assertEqual(float(config.stop_pct), 5.0)
        self.assertEqual(strategy.signal_bar_type, BAR_TYPE)

    def test_entry_signal_preserves_long_and_short_conditions(self) -> None:
        common = {
            "previous_close": 99.0,
            "ema_fast": 100.0,
            "previous_ema_fast": 100.0,
            "allow_long": True,
            "allow_short": True,
        }
        self.assertEqual(
            entry_signal(
                open_price=100.0,
                close=101.0,
                ema_slow=98.0,
                ao=1.0,
                rsi=51.0,
                **common,
            ),
            "LONG",
        )
        self.assertEqual(
            entry_signal(
                open_price=100.0,
                close=99.0,
                previous_close=101.0,
                ema_fast=100.0,
                previous_ema_fast=100.0,
                ema_slow=102.0,
                ao=-1.0,
                rsi=49.0,
                allow_long=True,
                allow_short=True,
            ),
            "SHORT",
        )
        self.assertIsNone(
            entry_signal(
                open_price=100.0,
                close=101.0,
                ema_slow=98.0,
                ao=-1.0,
                rsi=51.0,
                **common,
            ),
        )

    def test_protective_levels_preserve_source_division_formulas(self) -> None:
        long_target, long_stop = protective_levels(
            entry=100.0,
            is_long=True,
            profit_pct=10.0,
            stop_pct=5.0,
        )
        short_target, short_stop = protective_levels(
            entry=100.0,
            is_long=False,
            profit_pct=10.0,
            stop_pct=5.0,
        )
        self.assertAlmostEqual(long_target, 110.0)
        self.assertAlmostEqual(long_stop, 100.0 / 1.05)
        self.assertAlmostEqual(short_target, 100.0 / 1.10)
        self.assertAlmostEqual(short_stop, 105.0)
        self.assertTrue(
            protective_exit(
                high=111.0,
                low=99.0,
                entry=100.0,
                is_long=True,
                profit_pct=10.0,
                stop_pct=5.0,
            ),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((ROOT / "configs" / "default.json").read_text())
        strategy_values = payload["strategy"]
        config = AoEmaTrendFollowingConfig.parse(json.dumps(strategy_values).encode())
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        AoEmaTrendFollowing(config)

    def test_discovery_and_package_exports(self) -> None:
        resolved = resolve_strategy("ao_ema_trend_following", strategies_root=Path(__file__).parents[2])
        self.assertEqual(resolved.strategy_cls, AoEmaTrendFollowing)
        self.assertEqual(resolved.config_cls, AoEmaTrendFollowingConfig)
        package = importlib.import_module("strategies.ao_ema_trend_following")
        exported = [getattr(package, name) for name in package.__all__]
        strategy_types = [item for item in exported if issubclass(item, Strategy)]
        config_types = [item for item in exported if issubclass(item, StrategyConfig)]
        self.assertEqual(strategy_types, [AoEmaTrendFollowing])
        self.assertEqual(config_types, [AoEmaTrendFollowingConfig])


if __name__ == "__main__":
    unittest.main()
