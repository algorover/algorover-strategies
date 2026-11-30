from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.atr_ma_supertrend_flip.strategy import AtrMaSupertrendFlipStrategy
from strategies.atr_ma_supertrend_flip.strategy import AtrMaSupertrendFlipStrategyConfig
from strategies.atr_ma_supertrend_flip.strategy import PineSupertrendState
from strategies.atr_ma_supertrend_flip.strategy import source_bracket_distances
from strategies.atr_ma_supertrend_flip.strategy import trend_flip_signal


class AtrMaSupertrendFlipRulesTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = AtrMaSupertrendFlipStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            factor=3.0,
            supertrend_period=7,
            atr_length=14,
            stop_loss_factor=1.5,
            profit_factor=1.0,
            initial_capital=100000.0,
            order_fraction=0.3,
            warmup_days=14,
        )
        self.assertEqual(config.factor, 3.0)
        self.assertEqual(config.supertrend_period, 7)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.stop_loss_factor, 1.5)
        self.assertEqual(config.profit_factor, 1.0)

    def test_supertrend_uses_wilder_atr_and_waits_for_full_period(self) -> None:
        indicator = PineSupertrendState(period=3, factor=3.0)
        self.assertIsNone(indicator.update(11.0, 9.0, 10.0))
        self.assertIsNone(indicator.update(12.0, 10.0, 11.0))
        self.assertEqual(indicator.update(13.0, 11.0, 12.0), 1)
        self.assertAlmostEqual(indicator.atr or 0.0, 2.0)
        self.assertAlmostEqual(indicator.trend_up or 0.0, 6.0)

    def test_flip_signal_preserves_both_source_directions(self) -> None:
        self.assertEqual(trend_flip_signal(-1, 1), "LONG")
        self.assertEqual(trend_flip_signal(1, -1), "SHORT")
        self.assertIsNone(trend_flip_signal(1, 1))
        self.assertIsNone(trend_flip_signal(None, 1))

    def test_source_exit_self_comparisons_leave_brackets_inactive(self) -> None:
        self.assertEqual(source_bracket_distances(14, 1.5, 1.0), (None, None))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        config = AtrMaSupertrendFlipStrategyConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.atr_length)
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy("atr_ma_supertrend_flip", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, AtrMaSupertrendFlipStrategy)
        self.assertIs(descriptor.config_cls, AtrMaSupertrendFlipStrategyConfig)



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=70001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=70001.0,
            )

if __name__ == "__main__":
    unittest.main()
