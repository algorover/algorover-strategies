import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.turtle_trading_v10 import TurtleTradingV10
from strategies.turtle_trading_v10 import TurtleTradingV10Config


PACKAGE_DIR = Path(__file__).resolve().parents[1]


class TurtleTradingV10PackageTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.turtle_trading_v10 as package

        self.assertEqual(package.__all__, ["TurtleTradingV10", "TurtleTradingV10Config"])
        self.assertTrue(issubclass(TurtleTradingV10Config, StrategyConfig))
        self.assertTrue(issubclass(TurtleTradingV10, Strategy))

    def test_default_config_preserves_fmz_numeric_defaults(self) -> None:
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy = payload["strategy"]

        self.assertEqual(strategy["atr_period"], 20)
        self.assertEqual(strategy["entry_period"], 20)
        self.assertEqual(strategy["exit_period"], 10)
        self.assertEqual(strategy["risk_fraction"], 0.01)
        self.assertEqual(strategy["pyramid_interval_atr"], 0.5)
        self.assertEqual(strategy["stop_atr"], 2.0)
        self.assertEqual(strategy["max_units"], 4)
        self.assertEqual(strategy["bar_type"], 'HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL')

    def test_marketplace_version_is_assigned_version(self) -> None:
        payload = json.loads((PACKAGE_DIR / "marketplace.json").read_text())

        self.assertEqual(payload["slug"], "turtle-trading-v10")

    def test_signal_direction_and_pyramiding_match_fmz_rules(self) -> None:
        common = {
            "high": 101.0,
            "low": 99.0,
            "atr": 10.0,
            "reference": 100.0,
            "entry_upper": 110.0,
            "entry_lower": 90.0,
            "exit_upper": 120.0,
            "exit_lower": 80.0,
            "unit_count": 1,
            "max_units": 4,
            "pyramid_interval_atr": 0.5,
            "stop_atr": 2.0,
        }

        self.assertEqual(
            TurtleTradingV10._decide_action(position="flat", close=111.0, **common),
            "enter_long",
        )
        self.assertEqual(
            TurtleTradingV10._decide_action(position="flat", close=89.0, **common),
            "enter_short",
        )
        self.assertEqual(
            TurtleTradingV10._decide_action(position="long", close=105.0, **common),
            "add_long",
        )
        self.assertEqual(
            TurtleTradingV10._decide_action(position="short", close=95.0, **common),
            "add_short",
        )

    def test_stop_and_channel_exit_take_priority_over_pyramiding(self) -> None:
        common = {
            "atr": 10.0,
            "reference": 100.0,
            "entry_upper": 110.0,
            "entry_lower": 90.0,
            "exit_upper": 120.0,
            "exit_lower": 80.0,
            "unit_count": 1,
            "max_units": 4,
            "pyramid_interval_atr": 0.5,
            "stop_atr": 2.0,
        }

        self.assertEqual(
            TurtleTradingV10._decide_action(
                position="long", close=80.0, high=106.0, low=79.0, **common
            ),
            "exit",
        )
        self.assertEqual(
            TurtleTradingV10._decide_action(
                position="short", close=120.0, high=121.0, low=94.0, **common
            ),
            "exit",
        )

    def test_four_unit_cap_blocks_further_additions(self) -> None:
        action = TurtleTradingV10._decide_action(
            position="long",
            close=106.0,
            high=107.0,
            low=100.0,
            atr=10.0,
            reference=100.0,
            entry_upper=110.0,
            entry_lower=90.0,
            exit_upper=120.0,
            exit_lower=80.0,
            unit_count=4,
            max_units=4,
            pyramid_interval_atr=0.5,
            stop_atr=2.0,
        )

        self.assertEqual(action, "hold")


if __name__ == "__main__":
    unittest.main()
