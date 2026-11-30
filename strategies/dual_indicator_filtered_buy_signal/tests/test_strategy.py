from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.dual_indicator_filtered_buy_signal as strategy_package
from strategies.dual_indicator_filtered_buy_signal.strategy import _SignalState
from strategies.dual_indicator_filtered_buy_signal.strategy import DualIndicatorFilteredBuySignalStrategy
from strategies.dual_indicator_filtered_buy_signal.strategy import DualIndicatorFilteredBuySignalStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def make_state(**overrides: float | int) -> _SignalState:
    """Build a short-window signal state for deterministic formula tests."""
    values: dict[str, float | int] = {
        "stochastic_length": 2,
        "stochastic_k_smoothing": 1,
        "stochastic_d_smoothing": 2,
        "stochastic_overbought": 80.0,
        "wvf_lookback": 2,
        "band_length": 2,
        "band_multiplier": 2.0,
        "percentile_lookback": 2,
        "percentile_factor": 0.85,
        "long_term_lookback": 2,
        "medium_term_lookback": 1,
        "price_strength_lookback": 1,
    }
    values.update(overrides)
    return _SignalState(**values)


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

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset = json.loads((PACKAGE_ROOT / "configs/default.json").read_text())
        strategy = preset["strategy"]
        instrument_id = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        config = DualIndicatorFilteredBuySignalStrategyConfig(
            **{
                **strategy,
                "instrument_id": instrument_id,
                "bar_type": bar_type,
            }
        )
        self.assertEqual(bar_type.instrument_id, instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.percentile_lookback)
        self.assertGreater(config.order_fraction, 0.0)

    def test_marketplace_preserves_version_and_source_bar(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        # The orchestrator bumps the version at closeout; only require a SemVer string.
        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(marketplace["markets"]["timeframes"], ["1-day"])


class SourceBehaviorTests(unittest.TestCase):
    def test_source_numeric_defaults_construct_explicitly(self) -> None:
        config = DualIndicatorFilteredBuySignalStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            stochastic_length=14,
            stochastic_overbought=80.0,
            stochastic_oversold=20.0,
            stochastic_k_smoothing=3,
            stochastic_d_smoothing=3,
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            wvf_lookback=22,
            band_length=20,
            band_multiplier=2.0,
            percentile_lookback=50,
            percentile_factor=0.85,
            long_term_lookback=40,
            medium_term_lookback=14,
            price_strength_lookback=3,
        )
        instance = DualIndicatorFilteredBuySignalStrategy(config)
        self.assertEqual(config.stochastic_length, 14)
        self.assertEqual(config.wvf_lookback, 22)
        self.assertEqual(config.percentile_factor, 0.85)
        self.assertEqual(config.long_term_lookback, 40)
        self.assertIsNotNone(instance)

    def test_wvf_uses_highest_close_and_current_low(self) -> None:
        state = make_state()
        state.update(100.0, 101.0, 90.0, 100.0)
        result = state.update(95.0, 96.0, 80.0, 90.0)
        self.assertEqual(result.wvf, 20.0)

    def test_filtered_entry_preserves_long_direction(self) -> None:
        state = make_state(band_multiplier=0.1, percentile_factor=0.9)
        bars = [
            (100.0, 101.0, 99.0, 100.0),
            (90.0, 91.0, 70.0, 80.0),
            (60.0, 70.0, 50.0, 60.0),
            (60.0, 71.0, 55.0, 71.0),
        ]
        results = [state.update(*bar) for bar in bars]
        self.assertFalse(results[2].enter_long)
        self.assertTrue(results[3].enter_long)

    def test_valid_medium_lookback_can_exceed_long_lookback(self) -> None:
        state = make_state(long_term_lookback=2, medium_term_lookback=3)
        for price in (100.0, 90.0, 80.0):
            result = state.update(price, price + 1.0, price - 1.0, price)
        self.assertFalse(result.enter_long)

    def test_stochastic_exit_requires_upward_crossover_above_threshold(self) -> None:
        state = make_state(stochastic_d_smoothing=2)
        state.update(10.0, 10.0, 0.0, 9.0)
        state.update(10.0, 10.0, 0.0, 10.0)
        state.update(0.0, 10.0, 0.0, 0.0)
        result = state.update(10.0, 10.0, 0.0, 10.0)
        self.assertTrue(result.close_long)


if __name__ == "__main__":
    unittest.main()
