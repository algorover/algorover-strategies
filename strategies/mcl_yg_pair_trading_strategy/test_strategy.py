import inspect
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.mcl_yg_pair_trading_strategy as package
from strategies.mcl_yg_pair_trading_strategy.strategy import MclYgPairTradingStrategy
from strategies.mcl_yg_pair_trading_strategy.strategy import MclYgPairTradingStrategyConfig
from strategies.mcl_yg_pair_trading_strategy.strategy import _SignalState


class MclYgPairTradingStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.mcl_yg_pair_trading_strategy")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.mcl_yg_pair_trading_strategy")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [MclYgPairTradingStrategyConfig])
        self.assertEqual(concrete_strategies, [MclYgPairTradingStrategy])
        self.assertEqual(
            package.__all__,
            ["MclYgPairTradingStrategy", "MclYgPairTradingStrategyConfig"],
        )

    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = MclYgPairTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )

        self.assertEqual(config.sma_length, 20)
        self.assertEqual(config.std_length, 20)
        self.assertEqual(config.upper_offset, 1.0)
        self.assertEqual(config.lower_offset, 1.0)
        self.assertTrue(config.use_position_sizing)
        self.assertEqual(config.risk_percent, 0.5)

    def test_signal_direction_and_mean_exits_match_fmz_crossovers(self) -> None:
        previous = _SignalState(close=100.0, middle=100.0, upper=101.0, lower=99.0)

        self.assertEqual(
            MclYgPairTradingStrategy._signals(
                previous,
                _SignalState(close=103.0, middle=101.0, upper=102.0, lower=100.0),
            ),
            (True, False, False, True),
        )
        self.assertEqual(
            MclYgPairTradingStrategy._signals(
                previous,
                _SignalState(close=97.0, middle=99.0, upper=100.0, lower=98.0),
            ),
            (False, True, True, False),
        )

    def test_atr_uses_twenty_period_wilder_smoothing(self) -> None:
        config = MclYgPairTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MclYgPairTradingStrategy(config)
        for _ in range(20):
            strategy._update_atr(102.0, 100.0, 101.0)
        self.assertEqual(strategy._atr, 2.0)

        strategy._update_atr(105.0, 101.0, 102.0)
        self.assertEqual(strategy._atr, 2.1)

    def test_default_config_is_a_consistent_recommended_preset(self) -> None:
        config_path = Path(__file__).with_name("configs") / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = MclYgPairTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            sma_length=strategy_values["sma_length"],
            std_length=strategy_values["std_length"],
            upper_offset=strategy_values["upper_offset"],
            lower_offset=strategy_values["lower_offset"],
            use_position_sizing=strategy_values["use_position_sizing"],
            risk_percent=strategy_values["risk_percent"],
            warmup_days=strategy_values["warmup_days"],
        )

        self.assertEqual(
            str(config.instrument_id),
            payload["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            str(config.bar_type),
            payload["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(payload["backtest"]["days"], 90)


if __name__ == "__main__":
    unittest.main()
