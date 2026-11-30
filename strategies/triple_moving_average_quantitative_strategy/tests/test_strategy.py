import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.triple_moving_average_quantitative_strategy import (
    TripleMovingAverageQuantitativeStrategy,
    TripleMovingAverageQuantitativeStrategyConfig,
)


class StrategyTests(unittest.TestCase):
    def _source_default_strategy(self) -> TripleMovingAverageQuantitativeStrategy:
        config = TripleMovingAverageQuantitativeStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            rsi_length=14,
            bollinger_length=20,
            bollinger_multiplier=2.0,
            rsi_oversold=40.0,
            rsi_overbought=65.0,
            initial_capital=100000.0,
            order_fraction=0.0007513,
            max_total_exposure_fraction=0.0009,
        )
        return TripleMovingAverageQuantitativeStrategy(config)

    def test_source_defaults_and_signal_direction(self) -> None:
        strategy = self._source_default_strategy()
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.bollinger_length, 20)
        self.assertEqual(strategy.config.bollinger_multiplier, 2.0)
        self.assertEqual(strategy.config.rsi_oversold, 40.0)
        self.assertEqual(strategy.config.rsi_overbought, 65.0)
        self.assertEqual(strategy.config.order_fraction, 0.0007513)
        self.assertEqual(
            strategy._signal_values(
                rsi=39.9,
                close=99.0,
                upper=110.0,
                previous_close=98.0,
                previous_upper=109.0,
            ),
            (True, False),
        )
        self.assertEqual(
            strategy._signal_values(
                rsi=65.1,
                close=99.0,
                upper=110.0,
                previous_close=98.0,
                previous_upper=109.0,
            ),
            (False, True),
        )

    def test_upper_band_crossover_triggers_short(self) -> None:
        strategy = self._source_default_strategy()
        self.assertEqual(
            strategy._signal_values(
                rsi=50.0,
                close=111.0,
                upper=110.0,
                previous_close=108.0,
                previous_upper=109.0,
            ),
            (False, True),
        )
        self.assertEqual(
            strategy._signal_values(
                rsi=50.0,
                close=112.0,
                upper=110.0,
                previous_close=111.0,
                previous_upper=109.0,
            ),
            (False, False),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        package_dir = Path(__file__).resolve().parents[1]
        payload = json.loads((package_dir / "configs" / "default.json").read_text())
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = TripleMovingAverageQuantitativeStrategyConfig(**strategy_values)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertGreaterEqual(config.warmup_days, config.bollinger_length)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))

    def test_discovery_and_exports(self) -> None:
        resolved = resolve_strategy("triple_moving_average_quantitative_strategy", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, TripleMovingAverageQuantitativeStrategy)
        self.assertIs(resolved.config_cls, TripleMovingAverageQuantitativeStrategyConfig)


if __name__ == "__main__":
    unittest.main()
