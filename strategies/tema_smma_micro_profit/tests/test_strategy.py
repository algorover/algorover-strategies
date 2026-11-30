from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import tema_smma_micro_profit as strategy_package
from strategies.tema_smma_micro_profit.strategy import TemaSmmaMicroProfitConfig
from strategies.tema_smma_micro_profit.strategy import _Smma
from strategies.tema_smma_micro_profit.strategy import _Tema
from strategies.tema_smma_micro_profit.strategy import fmz_action


class IndicatorRulesTest(unittest.TestCase):
    def test_tema_uses_three_first_value_seeded_ema_stages(self) -> None:
        indicator = _Tema(2)
        indicator.update_raw(10.0)
        self.assertEqual(indicator.value, 10.0)
        indicator.update_raw(13.0)
        self.assertAlmostEqual(indicator.value, 12.88888888888889)

    def test_smma_starts_from_sma_then_smooths_recursively(self) -> None:
        indicator = _Smma(3)
        indicator.update_raw(3.0)
        indicator.update_raw(6.0)
        self.assertFalse(indicator.initialized)
        indicator.update_raw(9.0)
        self.assertTrue(indicator.initialized)
        self.assertEqual(indicator.value, 6.0)
        indicator.update_raw(12.0)
        self.assertEqual(indicator.value, 8.0)


class SignalRulesTest(unittest.TestCase):
    def test_cross_above_enters_only_below_smma_and_at_or_below_average(self) -> None:
        common = {
            "previous_tema": 9.0,
            "previous_sma": 10.0,
            "tema": 11.0,
            "sma": 10.0,
            "smma": 12.0,
            "entry_count": 1,
            "min_gain_percent": 2.0,
            "average_price_protection": True,
            "gain_protection": True,
        }
        self.assertEqual(
            fmz_action(close=100.0, average_entry_price=100.0, **common),
            "ENTER_LONG",
        )
        self.assertIsNone(fmz_action(close=101.0, average_entry_price=100.0, **common))
        self.assertIsNone(
            fmz_action(close=100.0, average_entry_price=100.0, **{**common, "smma": 10.0})
        )

    def test_flat_entry_and_pyramiding_limit_match_source(self) -> None:
        common = {
            "previous_tema": 9.0,
            "previous_sma": 10.0,
            "tema": 11.0,
            "sma": 10.0,
            "smma": 12.0,
            "close": 100.0,
            "min_gain_percent": 2.0,
            "average_price_protection": True,
            "gain_protection": True,
        }
        self.assertEqual(
            fmz_action(average_entry_price=None, entry_count=0, **common),
            "ENTER_LONG",
        )
        self.assertIsNone(fmz_action(average_entry_price=100.0, entry_count=100, **common))

    def test_cross_below_exits_only_after_minimum_gain(self) -> None:
        common = {
            "previous_tema": 11.0,
            "previous_sma": 10.0,
            "tema": 9.0,
            "sma": 10.0,
            "smma": 12.0,
            "average_entry_price": 100.0,
            "entry_count": 1,
            "min_gain_percent": 2.0,
            "average_price_protection": True,
            "gain_protection": True,
        }
        self.assertIsNone(fmz_action(close=101.99, **common))
        self.assertEqual(fmz_action(close=102.0, **common), "EXIT_LONG")
        self.assertEqual(
            fmz_action(close=90.0, **{**common, "gain_protection": False}),
            "EXIT_LONG",
        )


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = TemaSmmaMicroProfitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            tema_length=5,
            sma_length=3,
            smma_length=30,
            min_gain_percent=2.0,
            average_price_protection=True,
            gain_protection=True,
            order_quantity=1.0,
            warmup_days=2,
        )
        self.assertEqual((config.tema_length, config.sma_length, config.smma_length), (5, 3, 30))
        self.assertEqual(config.min_gain_percent, 2.0)
        self.assertTrue(config.average_price_protection)
        self.assertTrue(config.gain_protection)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = TemaSmmaMicroProfitConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.smma_length)
        self.assertGreater(config.order_quantity, 0.0)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("tema_smma_micro_profit", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "TemaSmmaMicroProfit")
        self.assertEqual(descriptor.config_cls.__name__, "TemaSmmaMicroProfitConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["TemaSmmaMicroProfit", "TemaSmmaMicroProfitConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "tema-smma-micro-profit")


if __name__ == "__main__":
    unittest.main()
