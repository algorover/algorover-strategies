import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.double_ma_rsi import DoubleMaRsiStrategy
from strategies.double_ma_rsi import DoubleMaRsiStrategyConfig
from strategies.double_ma_rsi.strategy import source_entry_signals
from strategies.double_ma_rsi.strategy import source_exit_signals



def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])

class DoubleMaRsiStrategyTest(unittest.TestCase):
    def test_package_exports_one_strategy_pair_and_discovers(self) -> None:
        package = __import__("strategies.double_ma_rsi", fromlist=["__all__"])
        self.assertEqual(
            package.__all__,
            ["DoubleMaRsiStrategy", "DoubleMaRsiStrategyConfig"],
        )
        self.assertTrue(issubclass(DoubleMaRsiStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(DoubleMaRsiStrategy, Strategy))
        descriptor = resolve_strategy("double_ma_rsi")
        self.assertIs(descriptor.strategy_cls, DoubleMaRsiStrategy)
        self.assertIs(descriptor.config_cls, DoubleMaRsiStrategyConfig)

    def test_explicit_source_defaults_construct(self) -> None:
        config = DoubleMaRsiStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL",
            ),
            fast_period=50,
            slow_period=300,
            rsi_length=9,
            overbought=70.0,
            stop_loss_percent=1.0,
            warmup_days=5,
        )
        self.assertIsInstance(DoubleMaRsiStrategy(config), Strategy)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        package_path = Path(__file__).parents[1]
        preset = json.loads((package_path / "configs" / "default.json").read_text())
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = DoubleMaRsiStrategyConfig(**values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(preset["backtest"]["venues"]["BINANCE"]["oms_type"], "HEDGING")
        self.assertLess(config.fast_period, config.slow_period)
        self.assertGreater(config.warmup_days * 96, config.slow_period)

    def test_source_entry_direction_thresholds_and_independent_books(self) -> None:
        common = {
            "bar_position": 301,
            "slow_period": 300,
            "fast_ema": 105.0,
            "slow_ema": 100.0,
            "close": 106.0,
            "previous_rsi": 70.0,
            "rsi": 70.1,
            "overbought": 70.0,
            "oversold": 30.0,
        }
        self.assertEqual(
            source_entry_signals(has_long=False, has_short=True, **common),
            (True, False),
        )
        self.assertEqual(
            source_entry_signals(has_long=True, has_short=False, **common),
            (False, False),
        )
        short_values = dict(common)
        short_values.update(
            fast_ema=95.0,
            close=94.0,
            previous_rsi=30.0,
            rsi=29.9,
        )
        self.assertEqual(
            source_entry_signals(has_long=True, has_short=False, **short_values),
            (False, True),
        )

    def test_source_requires_strict_cross_and_bar_position(self) -> None:
        values = {
            "slow_period": 300,
            "has_long": False,
            "has_short": False,
            "fast_ema": 105.0,
            "slow_ema": 100.0,
            "close": 106.0,
            "previous_rsi": 70.0,
            "rsi": 70.0,
            "overbought": 70.0,
            "oversold": 30.0,
        }
        self.assertEqual(source_entry_signals(bar_position=301, **values), (False, False))
        values["rsi"] = 70.1
        self.assertEqual(source_entry_signals(bar_position=300, **values), (False, False))

    def test_source_profit_and_stop_exits_use_entry_price_and_close(self) -> None:
        self.assertEqual(
            source_exit_signals(
                fast_ema=99.0,
                slow_ema=100.0,
                close=102.0,
                long_entry_price=100.0,
                short_entry_price=None,
                stop_loss_percent=1.0,
            ),
            (True, False, False, False),
        )
        self.assertEqual(
            source_exit_signals(
                fast_ema=101.0,
                slow_ema=100.0,
                close=98.0,
                long_entry_price=None,
                short_entry_price=100.0,
                stop_loss_percent=1.0,
            ),
            (False, True, False, False),
        )
        self.assertEqual(
            source_exit_signals(
                fast_ema=101.0,
                slow_ema=100.0,
                close=98.9,
                long_entry_price=100.0,
                short_entry_price=None,
                stop_loss_percent=1.0,
            ),
            (False, False, True, False),
        )

    def test_marketplace_identity(self) -> None:
        package_path = Path(__file__).parents[1]
        marketplace = json.loads((package_path / "marketplace.json").read_text())
        self.assertEqual(marketplace["slug"], "double-ma-rsi")
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()
