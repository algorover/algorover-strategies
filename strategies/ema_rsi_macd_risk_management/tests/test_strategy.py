import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_rsi_macd_risk_management import (
    EmaRsiMacdRiskManagement,
    EmaRsiMacdRiskManagementConfig,
)
from strategies.ema_rsi_macd_risk_management.strategy import _entry_signals


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = EmaRsiMacdRiskManagementConfig(
            instrument_id=InstrumentId.from_str("TRXUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("TRXUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_short_period=9,
            ema_long_period=21,
            rsi_period=14,
            macd_fast_period=12,
            macd_slow_period=26,
            macd_signal_period=9,
            stop_loss_pct=1.0,
            take_profit_pct=2.0,
            order_fraction=0.10,
            warmup_days=40,
        )
        strategy = EmaRsiMacdRiskManagement(config)
        self.assertEqual(config.ema_short_period, 9)
        self.assertEqual(config.take_profit_pct, 2.0)
        self.assertIsInstance(strategy, EmaRsiMacdRiskManagement)

    def test_signal_direction_and_confirmations(self) -> None:
        self.assertEqual(
            _entry_signals(
                previous_fast=99.0,
                previous_slow=100.0,
                fast=101.0,
                slow=100.0,
                rsi=50.1,
                macd_line=1.0,
                signal_line=0.5,
            ),
            (True, False),
        )
        self.assertEqual(
            _entry_signals(
                previous_fast=101.0,
                previous_slow=100.0,
                fast=99.0,
                slow=100.0,
                rsi=49.9,
                macd_line=-1.0,
                signal_line=-0.5,
            ),
            (False, True),
        )
        self.assertEqual(
            _entry_signals(
                previous_fast=99.0,
                previous_slow=100.0,
                fast=101.0,
                slow=100.0,
                rsi=50.0,
                macd_line=1.0,
                signal_line=0.5,
            ),
            (False, False),
        )

    def test_fixed_bracket_levels(self) -> None:
        config = EmaRsiMacdRiskManagementConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaRsiMacdRiskManagement(config)
        strategy._set_brackets(entry=100.0, long=True)
        self.assertAlmostEqual(strategy._stop_price, 99.0)
        self.assertAlmostEqual(strategy._take_profit_price, 102.0)
        strategy._set_brackets(entry=100.0, long=False)
        self.assertAlmostEqual(strategy._stop_price, 101.0)
        self.assertAlmostEqual(strategy._take_profit_price, 98.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = EmaRsiMacdRiskManagementConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.ema_short_period, config.ema_long_period)
        self.assertLess(config.macd_fast_period, config.macd_slow_period)


if __name__ == "__main__":
    unittest.main()
