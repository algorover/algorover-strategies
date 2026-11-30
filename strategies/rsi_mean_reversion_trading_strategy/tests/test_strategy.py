from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_mean_reversion_trading_strategy import __all__
from strategies.rsi_mean_reversion_trading_strategy.strategy import RsiMeanReversionSignal
from strategies.rsi_mean_reversion_trading_strategy.strategy import RsiMeanReversionTradingStrategyConfig
from strategies.rsi_mean_reversion_trading_strategy.strategy import WilderRsi


class WilderRsiTest(unittest.TestCase):
    def test_source_period_warms_after_fourteen_changes(self) -> None:
        indicator = WilderRsi(14)
        values = [indicator.update(float(close)) for close in range(100, 115)]
        self.assertTrue(all(value is None for value in values[:-1]))
        self.assertEqual(values[-1], 100.0)

    def test_flat_seed_uses_neutral_rsi(self) -> None:
        indicator = WilderRsi(2)
        self.assertIsNone(indicator.update(100.0))
        self.assertIsNone(indicator.update(100.0))
        self.assertEqual(indicator.update(100.0), 50.0)


class RsiMeanReversionSignalTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        signal = RsiMeanReversionSignal()
        self.assertEqual(signal.rsi.period, 14)
        self.assertEqual(signal.stop_loss_pct, 5.0)
        self.assertEqual(signal.oversold, 30.0)
        self.assertEqual(signal.overbought, 60.0)

    def test_crossunder_oversold_goes_long(self) -> None:
        signal = RsiMeanReversionSignal(rsi_period=2)
        for close in (100.0, 102.0, 101.0):
            decision = signal.update(close + 0.5, close - 0.5, close)
        self.assertGreaterEqual(decision.rsi, 30.0)
        decision = signal.update(97.5, 96.5, 97.0)
        self.assertTrue(decision.go_long)
        self.assertFalse(decision.go_short)

    def test_crossover_overbought_goes_short(self) -> None:
        signal = RsiMeanReversionSignal(rsi_period=2)
        for close in (100.0, 98.0, 99.0):
            decision = signal.update(close + 0.5, close - 0.5, close)
        self.assertLessEqual(decision.rsi, 60.0)
        decision = signal.update(103.5, 102.5, 103.0)
        self.assertFalse(decision.go_long)
        self.assertTrue(decision.go_short)

    def test_long_stop_crosses_below_latest_long_signal_close(self) -> None:
        signal = RsiMeanReversionSignal(rsi_period=2, stop_loss_pct=5.0)
        for close in (100.0, 98.0, 99.0, 103.0, 100.0, 97.0):
            decision = signal.update(close + 0.5, close - 0.5, close)
        self.assertTrue(decision.go_long)
        decision = signal.update(98.0, 91.0, 96.0)
        self.assertTrue(decision.long_stop)
        self.assertFalse(decision.short_stop)

    def test_stop_is_undefined_until_both_signal_directions_occur(self) -> None:
        signal = RsiMeanReversionSignal(rsi_period=2, stop_loss_pct=5.0)
        for close in (100.0, 102.0, 101.0, 97.0):
            decision = signal.update(close + 0.5, close - 0.5, close)
        self.assertTrue(decision.go_long)
        decision = signal.update(98.0, 91.0, 96.0)
        self.assertFalse(decision.long_stop)

    def test_reset_requires_fresh_rsi_warmup(self) -> None:
        signal = RsiMeanReversionSignal(rsi_period=2)
        for close in (100.0, 102.0, 101.0):
            signal.update(close + 0.5, close - 0.5, close)
        signal.reset()
        decision = signal.update(100.5, 99.5, 100.0)
        self.assertIsNone(decision.rsi)


class PackageContractTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = RsiMeanReversionTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(float(config.stop_loss_pct), 5.0)
        self.assertEqual(float(config.oversold), 30.0)
        self.assertEqual(float(config.overbought), 60.0)
        self.assertEqual(config.strategy_mode, "long_short")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy = defaults["strategy"]
        market = defaults["backtest"]["markets"][0]
        config = RsiMeanReversionTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            rsi_period=strategy["rsi_period"],
            stop_loss_pct=strategy["stop_loss_pct"],
            oversold=strategy["oversold"],
            overbought=strategy["overbought"],
            strategy_mode=strategy["strategy_mode"],
            quantity=strategy["quantity"],
            warmup_days=strategy["warmup_days"],
            trade_start_ns=strategy["trade_start_ns"],
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, config.rsi_period)

    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.rsi_mean_reversion_trading_strategy as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy("rsi_mean_reversion_trading_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()
