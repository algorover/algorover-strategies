from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.adx_ma_ema_long_only_trend_tracking import AdxMaEmaLongOnlyTrendTracking
from strategies.adx_ma_ema_long_only_trend_tracking import AdxMaEmaLongOnlyTrendTrackingConfig
from strategies.adx_ma_ema_long_only_trend_tracking.strategy import AdxMaEmaSignalEngine
from strategies.adx_ma_ema_long_only_trend_tracking.strategy import ExponentialMovingAverage
from strategies.adx_ma_ema_long_only_trend_tracking.strategy import WilderRma


class IndicatorTest(unittest.TestCase):
    def test_rma_uses_sma_seed_then_wilder_updates(self) -> None:
        rma = WilderRma(period=3)
        self.assertIsNone(rma.update(1.0))
        self.assertIsNone(rma.update(2.0))
        self.assertEqual(rma.update(3.0), 2.0)
        self.assertEqual(rma.update(5.0), 3.0)

    def test_ema_uses_first_value_seed_and_recursive_updates(self) -> None:
        ema = ExponentialMovingAverage(period=3)
        self.assertEqual(ema.update(2.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)


class SignalEngineTest(unittest.TestCase):
    def test_rising_adx_above_both_averages_enters_long(self) -> None:
        engine = AdxMaEmaSignalEngine(adx_smoothing=2, di_length=2, ma_period=3, ema_period=3)
        for _ in range(4):
            engine.update(2.0, 0.0, 1.0)
        self.assertEqual(engine.update(4.0, 1.0, 3.0), "ENTER_LONG")

    def test_falling_adx_exits_long(self) -> None:
        engine = AdxMaEmaSignalEngine(adx_smoothing=2, di_length=2, ma_period=2, ema_period=2)
        for _ in range(3):
            engine.update(2.0, 0.0, 1.0)
        engine.update(4.0, 1.0, 3.0)
        engine.update(7.0, 3.0, 6.0)
        self.assertEqual(engine.update(7.0, 0.0, 1.0), "EXIT_LONG")

    def test_close_below_sma_exits_even_when_adx_is_not_falling(self) -> None:
        engine = AdxMaEmaSignalEngine(adx_smoothing=1, di_length=1, ma_period=2, ema_period=2)
        engine.update(2.0, 0.0, 1.0)
        engine.update(4.0, 1.0, 3.0)
        self.assertEqual(engine.update(5.0, 1.5, 2.0), "EXIT_LONG")


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = AdxMaEmaLongOnlyTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.adx_smoothing, 14)
        self.assertEqual(config.di_length, 14)
        self.assertEqual(config.ma_period, 50)
        self.assertEqual(config.ema_period, 50)
        self.assertEqual(config.order_fraction, 0.10)
        self.assertEqual(config.warmup_days, 60)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        config = AdxMaEmaLongOnlyTrendTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            adx_smoothing=strategy["adx_smoothing"],
            di_length=strategy["di_length"],
            ma_period=strategy["ma_period"],
            ema_period=strategy["ema_period"],
            order_fraction=strategy["order_fraction"],
            warmup_days=strategy["warmup_days"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(strategy["bar_type"], f"{strategy['instrument_id']}-1-DAY-LAST-EXTERNAL")
        self.assertGreaterEqual(config.warmup_days, max(config.ma_period, config.ema_period))

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source daily timeframe"):
            AdxMaEmaLongOnlyTrendTracking(
                AdxMaEmaLongOnlyTrendTrackingConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                )
            )

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.adx_ma_ema_long_only_trend_tracking as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [AdxMaEmaLongOnlyTrendTrackingConfig])
        self.assertEqual(strategies, [AdxMaEmaLongOnlyTrendTracking])

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("adx_ma_ema_long_only_trend_tracking", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.strategy_cls, AdxMaEmaLongOnlyTrendTracking)
        self.assertIs(descriptor.config_cls, AdxMaEmaLongOnlyTrendTrackingConfig)


if __name__ == "__main__":
    unittest.main()
