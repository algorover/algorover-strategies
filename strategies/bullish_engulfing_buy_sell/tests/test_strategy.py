from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

from strategies.bullish_engulfing_buy_sell import __all__
from strategies.bullish_engulfing_buy_sell.strategy import BullishEngulfingModel
from strategies.bullish_engulfing_buy_sell.strategy import BullishEngulfingBuySellStrategyConfig
from strategies.bullish_engulfing_buy_sell.strategy import equity_exit


class BullishEngulfingModelTest(unittest.TestCase):
    def test_default_signal_requires_downtrend_and_full_body_engulfing(self) -> None:
        model = BullishEngulfingModel(body_length=2, trend_length=3)
        self.assertIsNone(model.update(22.0, 22.0, 20.0, 20.0))
        neutral = model.update(10.0, 10.5, 9.0, 9.5)
        self.assertIsNone(neutral)
        signal = model.update(9.0, 11.0, 8.5, 11.0)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertTrue(signal.enter_long)

    def test_signal_rejects_a_close_above_the_current_sma(self) -> None:
        model = BullishEngulfingModel(body_length=2, trend_length=3)
        model.update(1.0, 2.0, 1.0, 2.0)
        model.update(2.0, 2.0, 1.5, 1.5)
        signal = model.update(1.0, 4.0, 1.0, 4.0)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertFalse(signal.enter_long)


class EquityExitTest(unittest.TestCase):
    def test_exits_at_one_percent_equity_boundaries(self) -> None:
        self.assertFalse(equity_exit(50000.0, 50499.0))
        self.assertTrue(equity_exit(50000.0, 50500.0))
        self.assertTrue(equity_exit(50000.0, 49500.0))


class PackageContractTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        import strategies.bullish_engulfing_buy_sell as package

        exported = [getattr(package, name) for name in __all__]
        configs = [item for item in exported if isinstance(item, type) and issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if isinstance(item, type) and issubclass(item, Strategy)]
        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_defaults_and_marketplace_version_match_source_contract(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        defaults = json.loads((package_dir / "configs" / "default.json").read_text())
        self.assertEqual(defaults["strategy"]["body_length"], 14)
        self.assertEqual(defaults["strategy"]["trend_length"], 50)
        self.assertEqual(defaults["strategy"]["profit_percent"], 1.0)
        self.assertEqual(defaults["strategy"]["stop_loss_percent"], 1.0)
        self.assertEqual(defaults["strategy"]["order_size_percent"], 2.0)
        self.assertEqual(defaults["strategy"]["initial_equity"], 50000.0)
        self.assertEqual(defaults["strategy"]["commission_percent"], 0.07)

    def test_order_notional_uses_the_fixed_source_equity(self) -> None:
        config = BullishEngulfingBuySellStrategyConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )
        self.assertEqual(
            float(config.initial_equity) * float(config.order_size_percent) / 100.0,
            1000.0,
        )


if __name__ == "__main__":
    unittest.main()
