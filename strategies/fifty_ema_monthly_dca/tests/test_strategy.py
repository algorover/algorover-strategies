from __future__ import annotations

import importlib
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.fifty_ema_monthly_dca.strategy import MONTH_NS
from strategies.fifty_ema_monthly_dca.strategy import FiftyEmaMonthlyDca
from strategies.fifty_ema_monthly_dca.strategy import FiftyEmaMonthlyDcaConfig
from strategies.fifty_ema_monthly_dca.strategy import bar_action
from strategies.fifty_ema_monthly_dca.strategy import investment_due


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class FiftyEmaMonthlyDcaTests(unittest.TestCase):
    def test_signal_preserves_long_only_direction_and_strict_ema_comparison(self) -> None:
        self.assertEqual(
            bar_action(close=101, ema=100, has_position=False, dca_due=True),
            (True, True, False),
        )
        self.assertEqual(
            bar_action(close=101, ema=100, has_position=True, dca_due=True),
            (False, True, False),
        )
        self.assertEqual(
            bar_action(close=99, ema=100, has_position=True, dca_due=True),
            (False, False, True),
        )
        self.assertEqual(
            bar_action(close=100, ema=100, has_position=True, dca_due=True),
            (False, False, False),
        )

    def test_monthly_timer_is_immediate_then_uses_fixed_thirty_days(self) -> None:
        self.assertTrue(investment_due(None, 1))
        self.assertFalse(investment_due(1, MONTH_NS))
        self.assertTrue(investment_due(1, MONTH_NS + 1))

    def test_config_rejects_warmup_shorter_than_ema_history(self) -> None:
        config = FiftyEmaMonthlyDcaConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            warmup_days=49,
        )
        with self.assertRaisesRegex(ValueError, "warmup_days"):
            FiftyEmaMonthlyDca(config)

    def test_default_config_is_a_consistent_recommended_preset(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            preset["strategy"]["instrument_id"],
            preset["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            preset["strategy"]["bar_type"],
            preset["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(preset["backtest"]["days"], 90)

    def test_package_exports_exactly_one_config_and_strategy_subclass(self) -> None:
        package = importlib.import_module("strategies.fifty_ema_monthly_dca")
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(configs, [FiftyEmaMonthlyDcaConfig])
        self.assertEqual(strategies, [FiftyEmaMonthlyDca])


if __name__ == "__main__":
    unittest.main()
