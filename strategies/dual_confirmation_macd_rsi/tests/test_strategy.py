import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_confirmation_macd_rsi import (
    DualConfirmationMacdRsi,
    DualConfirmationMacdRsiConfig,
)
from strategies.dual_confirmation_macd_rsi.strategy import _entry_signals


class PackageTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        config = DualConfirmationMacdRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            macd_fast_length=5,
            macd_slow_length=13,
            macd_signal_length=5,
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            volume_sma_length=20,
            warmup_days=2,
        )
        strategy = DualConfirmationMacdRsi(config)
        self.assertEqual(config.macd_signal_length, 5)
        self.assertIsInstance(strategy, Strategy)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        preset = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy_values = preset["strategy"]
        parsed_values = {
            **strategy_values,
            "instrument_id": InstrumentId.from_str(strategy_values["instrument_id"]),
            "bar_type": BarType.from_str(strategy_values["bar_type"]),
        }
        config = DualConfirmationMacdRsiConfig(
            **parsed_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertFalse(preset["backtest"]["download"])

    def test_buy_signal_matches_source_boundaries(self) -> None:
        buy, sell, bullish_cross, bearish_cross = _entry_signals(
            open_price=100.0,
            close=101.0,
            previous_open=100.0,
            previous_close=99.0,
            two_bars_ago_open=100.0,
            two_bars_ago_close=101.0,
            macd=1.0,
            signal=0.5,
            previous_macd=0.4,
            previous_signal=0.5,
            rsi=70.0,
            volume=121.0,
            volume_average=120.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertEqual((buy, sell, bullish_cross, bearish_cross), (True, False, True, False))

    def test_sell_signal_requires_strictly_above_average_volume(self) -> None:
        buy, sell, _, _ = _entry_signals(
            open_price=100.0,
            close=99.0,
            previous_open=100.0,
            previous_close=101.0,
            two_bars_ago_open=100.0,
            two_bars_ago_close=99.0,
            macd=-1.0,
            signal=-0.5,
            previous_macd=-0.4,
            previous_signal=-0.5,
            rsi=30.0,
            volume=120.0,
            volume_average=120.0,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
        )
        self.assertEqual((buy, sell), (False, False))

    def test_discovery_and_public_exports(self) -> None:
        resolved = resolve_strategy(
            "dual_confirmation_macd_rsi", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(resolved)
        self.assertTrue(issubclass(DualConfirmationMacdRsiConfig, StrategyConfig))
        self.assertTrue(issubclass(DualConfirmationMacdRsi, Strategy))


if __name__ == "__main__":
    unittest.main()
