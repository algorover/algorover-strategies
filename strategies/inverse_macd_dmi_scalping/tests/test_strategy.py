from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.inverse_macd_dmi_scalping import InverseMacdDmiScalping
from strategies.inverse_macd_dmi_scalping import InverseMacdDmiScalpingConfig
from strategies.inverse_macd_dmi_scalping.strategy import ExponentialMovingAverage
from strategies.inverse_macd_dmi_scalping.strategy import InverseMacdDmiSignalEngine
from strategies.inverse_macd_dmi_scalping.strategy import WilderRma


class IndicatorTest(unittest.TestCase):
    def test_ema_starts_at_first_value_and_updates_recursively(self) -> None:
        average = ExponentialMovingAverage(period=3)
        self.assertEqual(average.update(10.0), 10.0)
        self.assertEqual(average.update(14.0), 12.0)

    def test_rma_uses_arithmetic_mean_seed(self) -> None:
        average = WilderRma(period=3)
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 2.0)
        self.assertEqual(average.update(5.0), 3.0)


class SignalEngineTest(unittest.TestCase):
    def test_falling_market_produces_bearish_entry_with_negative_dmi(self) -> None:
        engine = InverseMacdDmiSignalEngine(vstop_length=20, vstop_multiplier=2.0)
        entries = []
        closes = (
            [150.0 - index for index in range(30)]
            + [120.0 + 2.0 * index for index in range(8)]
            + [136.0 - 2.0 * index for index in range(15)]
        )
        for close in closes:
            state = engine.update(close + 1.0, close - 1.0, close)
            entries.append(state.enter_short)
        self.assertIn(True, entries)

    def test_volatility_exit_requires_a_close_cross_below_stop(self) -> None:
        engine = InverseMacdDmiSignalEngine(vstop_length=2, vstop_multiplier=1.0)
        self.assertFalse(engine.update(101.0, 99.0, 100.0).volatility_exit)
        self.assertFalse(engine.update(103.0, 101.0, 102.0).volatility_exit)
        self.assertTrue(engine.update(99.0, 97.0, 98.0).volatility_exit)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = InverseMacdDmiScalpingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.take_profit_pct, 3.0)
        self.assertEqual(config.vstop_length, 20)
        self.assertEqual(config.vstop_multiplier, 2.0)
        self.assertEqual(config.trade_size, 1.0)
        self.assertEqual(config.warmup_days, 2)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = InverseMacdDmiScalpingConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            take_profit_pct=strategy["take_profit_pct"],
            vstop_length=strategy["vstop_length"],
            vstop_multiplier=strategy["vstop_multiplier"],
            trade_size=strategy["trade_size"],
            warmup_days=strategy["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(payload["backtest"]["days"], 0)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source one-hour timeframe"):
            InverseMacdDmiScalping(
                InverseMacdDmiScalpingConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.inverse_macd_dmi_scalping as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [InverseMacdDmiScalpingConfig])
        self.assertEqual(strategies, [InverseMacdDmiScalping])

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy("inverse_macd_dmi_scalping", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, InverseMacdDmiScalping)
        self.assertIs(resolved.config_cls, InverseMacdDmiScalpingConfig)


if __name__ == "__main__":
    unittest.main()
