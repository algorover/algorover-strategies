import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.rsi_engulfing import RsiEngulfingStrategy
from strategies.rsi_engulfing import RsiEngulfingStrategyConfig
from strategies.rsi_engulfing.strategy import select_rsi_source
from strategies.rsi_engulfing.strategy import source_signals


class RsiEngulfingStrategyTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair_and_discovers(self) -> None:
        package = __import__("strategies.rsi_engulfing", fromlist=["__all__"])
        self.assertEqual(
            package.__all__,
            ["RsiEngulfingStrategy", "RsiEngulfingStrategyConfig"],
        )
        self.assertTrue(issubclass(RsiEngulfingStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(RsiEngulfingStrategy, Strategy))
        descriptor = resolve_strategy("rsi_engulfing", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, RsiEngulfingStrategy)
        self.assertIs(descriptor.config_cls, RsiEngulfingStrategyConfig)

    def test_explicit_source_defaults_construct(self) -> None:
        config = RsiEngulfingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_source="close",
            rsi_period=9,
            overbought_level=60.0,
            oversold_level=25.0,
            trade_size=1.0,
            warmup_days=1,
        )
        self.assertIsInstance(RsiEngulfingStrategy(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = RsiEngulfingStrategyConfig(**strategy_values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.oversold_level, config.overbought_level)
        self.assertGreaterEqual(config.warmup_days * 24, config.rsi_period)

    def test_entry_signals_preserve_source_pattern_and_rsi_directions(self) -> None:
        self.assertEqual(
            source_signals(
                close=101.0,
                previous_open=100.0,
                previous_close=99.0,
                current_rsi=30.0,
                previous_rsi=24.0,
                overbought_level=60.0,
                oversold_level=25.0,
            )[:2],
            (True, False),
        )
        self.assertEqual(
            source_signals(
                close=99.0,
                previous_open=100.0,
                previous_close=101.0,
                current_rsi=61.0,
                previous_rsi=50.0,
                overbought_level=60.0,
                oversold_level=25.0,
            )[:2],
            (False, True),
        )

    def test_pattern_uses_previous_open_not_current_candle_body(self) -> None:
        decisions = source_signals(
            close=101.0,
            previous_open=100.0,
            previous_close=99.0,
            current_rsi=25.0,
            previous_rsi=30.0,
            overbought_level=60.0,
            oversold_level=25.0,
        )
        self.assertTrue(decisions[0])

    def test_exits_use_fixed_source_levels(self) -> None:
        long_exit = source_signals(
            close=100.0,
            previous_open=100.0,
            previous_close=100.0,
            current_rsi=61.0,
            previous_rsi=60.0,
            overbought_level=80.0,
            oversold_level=20.0,
        )[2]
        short_exit = source_signals(
            close=100.0,
            previous_open=100.0,
            previous_close=100.0,
            current_rsi=39.0,
            previous_rsi=40.0,
            overbought_level=80.0,
            oversold_level=20.0,
        )[3]
        self.assertTrue(long_exit)
        self.assertTrue(short_exit)

    def test_all_source_price_options_are_represented(self) -> None:
        prices = {"open_price": 8.0, "high": 12.0, "low": 6.0, "close": 10.0}
        self.assertEqual(select_rsi_source("close", **prices), 10.0)
        self.assertEqual(select_rsi_source("high", **prices), 12.0)
        self.assertEqual(select_rsi_source("low", **prices), 6.0)
        self.assertEqual(select_rsi_source("open", **prices), 8.0)
        self.assertEqual(select_rsi_source("hl2", **prices), 9.0)
        self.assertAlmostEqual(select_rsi_source("hlc3", **prices), 28.0 / 3.0)
        self.assertEqual(select_rsi_source("hlcc4", **prices), 9.5)
        self.assertEqual(select_rsi_source("ohlc4", **prices), 9.0)

if __name__ == "__main__":
    unittest.main()
