from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.atr_sma_dynamic_trailing_stop as package
from strategies.atr_sma_dynamic_trailing_stop.strategy import AtrSmaDynamicTrailingStop
from strategies.atr_sma_dynamic_trailing_stop.strategy import AtrSmaDynamicTrailingStopConfig
from strategies.atr_sma_dynamic_trailing_stop.strategy import next_atr_visual_stop
from strategies.atr_sma_dynamic_trailing_stop.strategy import next_long_trailing_stop
from strategies.atr_sma_dynamic_trailing_stop.strategy import sma_entry_signal


class AtrSmaDynamicTrailingStopTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self):
        config = AtrSmaDynamicTrailingStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            sma_period=50,
            trailing_percent=0.20,
            key_value=3.0,
            atr_period=10,
            initial_capital=10000,
            order_fraction=0.3,
        )

        self.assertEqual(config.sma_period, 50)
        self.assertEqual(config.trailing_percent, 0.20)
        self.assertEqual(config.key_value, 3.0)
        self.assertEqual(config.atr_period, 10)

    def test_sma_signal_is_long_only_and_requires_full_window(self):
        self.assertFalse(sma_entry_signal([100.0] * 49, 50))
        self.assertTrue(sma_entry_signal([100.0] * 49 + [101.0], 50))
        self.assertFalse(sma_entry_signal([100.0] * 49 + [99.0], 50))
        self.assertFalse(sma_entry_signal([100.0] * 50, 50))

    def test_long_stop_starts_twenty_percent_below_close_and_only_rises(self):
        first = next_long_trailing_stop(
            close=100.0,
            trailing_percent=0.20,
            previous_stop=None,
        )
        raised = next_long_trailing_stop(
            close=125.0,
            trailing_percent=0.20,
            previous_stop=first,
        )
        held = next_long_trailing_stop(
            close=110.0,
            trailing_percent=0.20,
            previous_stop=raised,
        )

        self.assertEqual(first, 80.0)
        self.assertEqual(raised, 100.0)
        self.assertEqual(held, 100.0)

    def test_atr_visual_stop_preserves_source_branch_order(self):
        self.assertEqual(
            next_atr_visual_stop(
                close=100.0,
                previous_close=None,
                previous_stop=None,
                loss=6.0,
            ),
            94.0,
        )
        self.assertEqual(
            next_atr_visual_stop(
                close=110.0,
                previous_close=100.0,
                previous_stop=94.0,
                loss=6.0,
            ),
            104.0,
        )
        self.assertEqual(
            next_atr_visual_stop(
                close=90.0,
                previous_close=100.0,
                previous_stop=94.0,
                loss=6.0,
            ),
            96.0,
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]

        config = AtrSmaDynamicTrailingStopConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            sma_period=strategy["sma_period"],
            trailing_percent=strategy["trailing_percent"],
            key_value=strategy["key_value"],
            atr_period=strategy["atr_period"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.sma_period)

    def test_marketplace_metadata_is_loadable_and_matches_package(self):
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(payload["slug"], "atr-sma-dynamic-trailing-stop")
        self.assertIn("1-day", payload["markets"]["timeframes"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [AtrSmaDynamicTrailingStopConfig])
        self.assertEqual(strategies, [AtrSmaDynamicTrailingStop])



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=10000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=10000,
                current_gross_exposure=7001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=10000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=10000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=7001.0,
            )

if __name__ == "__main__":
    unittest.main()
