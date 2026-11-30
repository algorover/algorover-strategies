import importlib
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nautilus_trader.model.enums import OrderSide

from strategies.dynamic_grid_trading_management.strategy import (
    DynamicGridState,
    DynamicGridTradingManagementConfig,
    PriorPeriodPivot,
)


PACKAGE_DIR = Path(__file__).parents[1]


def timestamp_ns(value: str) -> int:
    """Return a UTC nanosecond timestamp for a calendar date."""
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp() * 1_000_000_000)


class SignalTests(unittest.TestCase):
    def test_monthly_pivot_uses_only_prior_confirmed_month(self) -> None:
        pivot = PriorPeriodPivot("month")
        self.assertIsNone(pivot.update(timestamp_ns("2026-04-01"), 110.0, 90.0, 100.0))
        self.assertIsNone(pivot.update(timestamp_ns("2026-04-30"), 120.0, 80.0, 105.0))
        self.assertEqual(pivot.update(timestamp_ns("2026-05-01"), 115.0, 95.0, 110.0), 305.0 / 3.0)

    def test_descending_cross_adds_long_exposure_with_cash_sizing(self) -> None:
        state = DynamicGridState(width=500.0, buy_cash=10000.0, sell_contracts=2.0)
        self.assertEqual(state.process_bar(high=30200.0, low=29900.0, close=30100.0, pivot=30300.0), [])
        self.assertEqual(state.process_bar(high=30100.0, low=29400.0, close=29600.0, pivot=30300.0), [])
        actions = state.process_bar(high=29700.0, low=28900.0, close=29100.0, pivot=30300.0)
        self.assertEqual([action.side for action in actions], [OrderSide.BUY])
        self.assertEqual(actions[0].level, 29000.0)
        self.assertAlmostEqual(actions[0].quantity, 10000.0 / 29100.0)

    def test_ascending_cross_partially_reduces_existing_long(self) -> None:
        state = DynamicGridState(width=500.0, buy_cash=10000.0, sell_contracts=0.2)
        state.previous_high = 29500.0
        state.previous_low = 29500.0
        state.open_price = 29500.0
        state.final_open_price = 29000.0
        state.final_buy_price = 29000.0
        state.average_price = 29000.0
        state.sum_buy = 10000.0
        state.sum_buy_quantity = 10000.0 / 29000.0
        state.position_size = 10000.0 / 29000.0
        actions = state.process_bar(high=30100.0, low=29500.0, close=30000.0, pivot=30300.0)
        self.assertEqual([action.side for action in actions], [OrderSide.SELL])
        self.assertEqual(actions[0].level, 30000.0)
        self.assertEqual(actions[0].quantity, 0.2)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DynamicGridTradingManagementConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            width=500.0,
            buy_cash=10000.0,
            sell_contracts=2.0,
            pivot_period="month",
            warmup_days=62,
        )
        self.assertEqual(config.width, 500.0)
        self.assertEqual(config.buy_cash, 10000.0)
        self.assertEqual(config.sell_contracts, 2.0)
        self.assertEqual(config.pivot_period, "month")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        document = json.loads((PACKAGE_DIR / "configs/default.json").read_text())
        config = DynamicGridTradingManagementConfig(**document["strategy"])
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))
        self.assertGreaterEqual(int(config.warmup_days), 31)

    def test_package_exports_only_strategy_pair(self) -> None:
        package = importlib.import_module("strategies.dynamic_grid_trading_management")
        self.assertEqual(
            package.__all__,
            ["DynamicGridTradingManagementConfig", "DynamicGridTradingManagement"],
        )


if __name__ == "__main__":
    unittest.main()
