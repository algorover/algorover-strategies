import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_moving_average_crossover_trading_window_risk_management import (
    DualMovingAverageCrossoverTradingWindowRiskManagement,
    DualMovingAverageCrossoverTradingWindowRiskManagementConfig,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualMovingAverageCrossoverTradingWindowRiskManagementConfig(
            instrument_id=InstrumentId.from_str("SOLUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "SOLUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL",
            ),
            fast_length=10,
            slow_length=25,
            stop_loss_ticks=50,
            profit_target_ticks=50,
            warmup_days=1,
        )
        DualMovingAverageCrossoverTradingWindowRiskManagement(config)

    def test_cross_signal_preserves_direction(self):
        signal = DualMovingAverageCrossoverTradingWindowRiskManagement._cross_signal
        self.assertEqual(signal(99.0, 100.0, 101.0, 100.0), (True, False))
        self.assertEqual(signal(101.0, 100.0, 99.0, 100.0), (False, True))
        self.assertEqual(signal(99.0, 100.0, 99.5, 100.0), (False, False))

    def test_market_window_matches_executable_source_expression(self):
        market_open = DualMovingAverageCrossoverTradingWindowRiskManagement._market_open
        self.assertFalse(market_open(8, 29))
        self.assertTrue(market_open(8, 30))
        self.assertFalse(market_open(9, 0))
        self.assertTrue(market_open(14, 59))
        self.assertFalse(market_open(15, 0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        config = DualMovingAverageCrossoverTradingWindowRiskManagementConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            fast_length=strategy["fast_length"],
            slow_length=strategy["slow_length"],
            stop_loss_ticks=strategy["stop_loss_ticks"],
            profit_target_ticks=strategy["profit_target_ticks"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )
        DualMovingAverageCrossoverTradingWindowRiskManagement(config)
        self.assertEqual(str(bar_type.instrument_id), str(instrument_id))
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreater(config.order_fraction, 0)

    def test_marketplace_keeps_assigned_version(self):
        payload = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(payload["manifest_version"], 2)


if __name__ == "__main__":
    unittest.main()
