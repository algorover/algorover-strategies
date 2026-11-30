from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dmi_balance_buy_sell_strategy import DmiBalanceBuySellStrategy
from strategies.dmi_balance_buy_sell_strategy import DmiBalanceBuySellStrategyConfig
from strategies.dmi_balance_buy_sell_strategy.strategy import DmiBalanceSignalEngine
from strategies.dmi_balance_buy_sell_strategy.strategy import WilderRma


class WilderRmaTest(unittest.TestCase):
    def test_uses_sma_seed_then_wilder_recurrence(self) -> None:
        average = WilderRma(length=3)
        self.assertIsNone(average.update(1.0))
        self.assertIsNone(average.update(2.0))
        self.assertEqual(average.update(3.0), 2.0)
        self.assertEqual(average.update(5.0), 3.0)


class SignalEngineTest(unittest.TestCase):
    def test_requires_both_crossovers_for_entry(self) -> None:
        buy, sell = DmiBalanceSignalEngine.crossovers(
            previous_plus=20.0,
            previous_minus=30.0,
            previous_adx=25.0,
            plus=35.0,
            minus=25.0,
            adx=30.0,
        )
        self.assertTrue(buy)
        self.assertFalse(sell)

    def test_crossunder_of_minus_exits_long(self) -> None:
        buy, sell = DmiBalanceSignalEngine.crossovers(
            previous_plus=35.0,
            previous_minus=25.0,
            previous_adx=30.0,
            plus=20.0,
            minus=30.0,
            adx=25.0,
        )
        self.assertFalse(buy)
        self.assertTrue(sell)

    def test_single_crossover_does_not_enter(self) -> None:
        buy, _ = DmiBalanceSignalEngine.crossovers(
            previous_plus=20.0,
            previous_minus=30.0,
            previous_adx=10.0,
            plus=35.0,
            minus=25.0,
            adx=15.0,
        )
        self.assertFalse(buy)


class StrategyContractTest(unittest.TestCase):
    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = DmiBalanceBuySellStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.dmi_length, 14)
        self.assertEqual(config.adx_smoothing, 14)
        self.assertEqual(config.order_fraction, 0.1)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DmiBalanceBuySellStrategyConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, 28)

    def test_non_source_timeframe_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "source daily timeframe"):
            DmiBalanceBuySellStrategy(
                DmiBalanceBuySellStrategyConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"
                    ),
                )
            )

    def test_package_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        import strategies.dmi_balance_buy_sell_strategy as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [DmiBalanceBuySellStrategyConfig])
        self.assertEqual(strategies, [DmiBalanceBuySellStrategy])

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dmi_balance_buy_sell_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DmiBalanceBuySellStrategy)
        self.assertIs(descriptor.config_cls, DmiBalanceBuySellStrategyConfig)


if __name__ == "__main__":
    unittest.main()
