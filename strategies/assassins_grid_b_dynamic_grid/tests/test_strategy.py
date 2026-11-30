import importlib
import json
import unittest
from pathlib import Path

from nautilus_trader.model.enums import OrderSide

from strategies.assassins_grid_b_dynamic_grid.strategy import (
    AssassinsGridBDynamicGridConfig,
    AssassinsGridState,
    grid_width,
    triangular_sum,
)


PACKAGE_DIR = Path(__file__).parents[1]


class SignalTests(unittest.TestCase):
    def test_source_geometric_fall_width(self) -> None:
        self.assertEqual(grid_width("geometric_fall", 75.0, 100.0, 5), 15.0)

    def test_progressive_sell_weights_match_source(self) -> None:
        self.assertEqual(triangular_sum(4), 10.0)
        remaining = 100.0
        sold = []
        for index in range(4):
            amount = remaining * (index + 1) / (triangular_sum(4) - triangular_sum(index))
            sold.append(amount)
            remaining -= amount
        self.assertAlmostEqual(sum(sold), 100.0)
        self.assertEqual([round(value) for value in sold], [10, 20, 30, 40])

    def test_first_bar_buys_ten_percent_then_descending_levels(self) -> None:
        state = AssassinsGridState(
            first_price=100.0,
            starting_balance=500000.0,
            width_type="geometric_fall",
            width_parameter=75.0,
            buys_above_ema=4,
            buys_below_ema=5,
            sells_above_ema=20,
            sells_below_ema=4,
            initial_capital_pct=10.0,
            commission_pct=0.1,
        )
        actions = state.process_bar(
            open_price=100.0,
            high_price=101.0,
            low_price=84.0,
            pivot=100.0,
            ema=95.0,
        )
        self.assertEqual([action.side for action in actions], [OrderSide.BUY, OrderSide.BUY])
        self.assertEqual([action.price for action in actions], [100.0, 85.0])
        self.assertAlmostEqual(actions[0].quantity, 500.0)
        self.assertGreater(actions[1].quantity, actions[0].quantity)

    def test_never_loss_exit_starts_at_break_even_or_higher(self) -> None:
        state = AssassinsGridState(
            first_price=100.0,
            starting_balance=500000.0,
            width_type="geometric_fall",
            width_parameter=75.0,
            buys_above_ema=4,
            buys_below_ema=5,
            sells_above_ema=20,
            sells_below_ema=4,
            initial_capital_pct=10.0,
            commission_pct=0.1,
        )
        state.process_bar(open_price=100.0, high_price=100.0, low_price=100.0, pivot=100.0, ema=95.0)
        actions = state.process_bar(open_price=100.0, high_price=116.0, low_price=100.0, pivot=100.0, ema=95.0)
        self.assertEqual(actions[0].side, OrderSide.SELL)
        self.assertGreaterEqual(actions[0].price, state.average_price)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = AssassinsGridBDynamicGridConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            width_type="geometric_fall",
            width_parameter=75.0,
            ma_length=100,
            buy_quantity=10.0,
            buys_above_ema=4,
            buys_below_ema=5,
            last_all_in_trades=2,
            sell_quantity=5.0,
            sells_above_ema=20,
            sells_below_ema=4,
            initial_capital_pct=10.0,
            commission_pct=0.1,
            margin_rate_pct=1.0,
            starting_balance=500000.0,
            warmup_days=100,
        )
        self.assertEqual(config.width_type, "geometric_fall")
        self.assertEqual(config.width_parameter, 75.0)
        self.assertEqual(config.ma_length, 100)
        self.assertEqual(config.buy_quantity, 10.0)
        self.assertEqual(config.buys_above_ema, 4)
        self.assertEqual(config.buys_below_ema, 5)
        self.assertEqual(config.last_all_in_trades, 2)
        self.assertEqual(config.sell_quantity, 5.0)
        self.assertEqual(config.sells_above_ema, 20)
        self.assertEqual(config.sells_below_ema, 4)
        self.assertEqual(config.initial_capital_pct, 10.0)
        self.assertEqual(config.commission_pct, 0.1)
        self.assertEqual(config.margin_rate_pct, 1.0)
        self.assertEqual(config.starting_balance, 500000.0)
        self.assertEqual(config.warmup_days, 100)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        document = json.loads((PACKAGE_DIR / "configs/default.json").read_text())
        config = AssassinsGridBDynamicGridConfig(**document["strategy"])
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))
        self.assertGreaterEqual(int(config.warmup_days), int(config.ma_length))
        self.assertEqual(document["backtest"]["venues"]["BINANCE"]["starting_balance"], config.starting_balance)

    def test_package_exports_only_strategy_pair(self) -> None:
        package = importlib.import_module("strategies.assassins_grid_b_dynamic_grid")
        self.assertEqual(
            package.__all__,
            ["AssassinsGridBDynamicGridConfig", "AssassinsGridBDynamicGrid"],
        )


if __name__ == "__main__":
    unittest.main()
