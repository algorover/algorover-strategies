from __future__ import annotations

import unittest
import json
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.ao_stoch_rsi_atr as strategy_package
from strategies.ao_stoch_rsi_atr.strategy import _SignalState
from strategies.ao_stoch_rsi_atr.strategy import _SignalValues
from strategies.ao_stoch_rsi_atr.strategy import AoStochRsiAtr
from strategies.ao_stoch_rsi_atr.strategy import AoStochRsiAtrConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class PackageContractTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [
            value
            for value in exported
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in exported
            if isinstance(value, type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_metadata_preserves_assigned_version_and_source_bar(self) -> None:
        config = json.loads((PACKAGE_ROOT / "configs/default.json").read_text())
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())

        self.assertEqual(
            config["strategy"]["bar_type"],
            "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
        )
        self.assertEqual(marketplace["markets"]["timeframes"], ["4-hour"])


class SignalStateTests(unittest.TestCase):
    def test_source_defaults_and_strategy_construct(self) -> None:
        config = AoStochRsiAtrConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"
            ),
        )

        strategy = AoStochRsiAtr(config)

        self.assertEqual(config.fast_length, 5)
        self.assertEqual(config.slow_length, 34)
        self.assertEqual(config.stochastic_length, 14)
        self.assertEqual(config.stochastic_k_smoothing, 3)
        self.assertEqual(config.stochastic_d_smoothing, 3)
        self.assertEqual(config.rsi_length, 10)
        self.assertEqual(config.atr_length, 14)
        self.assertEqual(config.warmup_days, 6)
        self.assertIsNotNone(strategy)

    def test_indicator_warmup_matches_source_formulas(self) -> None:
        state = _SignalState(5, 34, 14, 3, 3, 10, 14)

        values = None
        for index in range(34):
            close = 100.0 + index
            values = state.update(close + 1.0, close - 1.0, close)

        assert values is not None
        self.assertIsNotNone(values.awesome)
        self.assertIsNone(values.previous_awesome)
        self.assertIsNotNone(values.stochastic_k)
        self.assertIsNotNone(values.stochastic_d)
        self.assertEqual(values.rsi, 100.0)
        self.assertAlmostEqual(values.atr, 2.0)

        next_values = state.update(135.0, 133.0, 134.0)
        self.assertEqual(next_values.previous_awesome, values.awesome)
        self.assertIsNotNone(next_values.stochastic_d)

    def test_rsi_uses_close_prices(self) -> None:
        state = _SignalState(3, 17, 2, 1, 1, 2, 2)

        state.update(11.0, 9.0, 10.0)
        state.update(11.0, 8.0, 11.0)
        values = state.update(11.0, 7.0, 12.0)

        self.assertEqual(values.rsi, 100.0)

    def test_signal_direction_preserves_fmz_conditions(self) -> None:
        long_values = _SignalValues(2.0, 1.0, 19.0, 18.0, 29.0, 4.0)
        short_values = _SignalValues(1.0, 2.0, 81.0, 82.0, 71.0, 4.0)

        self.assertEqual(AoStochRsiAtr._signal_side(long_values), OrderSide.BUY)
        self.assertEqual(AoStochRsiAtr._signal_side(short_values), OrderSide.SELL)

    def test_thresholds_are_strict(self) -> None:
        at_long_threshold = _SignalValues(2.0, 1.0, 20.0, 18.0, 30.0, 4.0)
        at_short_threshold = _SignalValues(1.0, 2.0, 80.0, 82.0, 70.0, 4.0)

        self.assertIsNone(AoStochRsiAtr._signal_side(at_long_threshold))
        self.assertIsNone(AoStochRsiAtr._signal_side(at_short_threshold))

    def test_atr_exit_levels_preserve_source_prices(self) -> None:
        self.assertEqual(
            AoStochRsiAtr._exit_levels(OrderSide.BUY, 105.0, 95.0, 100.0, 4.0),
            (91.0, 104.0),
        )
        self.assertEqual(
            AoStochRsiAtr._exit_levels(OrderSide.SELL, 105.0, 95.0, 100.0, 4.0),
            (109.0, 96.0),
        )


if __name__ == "__main__":
    unittest.main()
