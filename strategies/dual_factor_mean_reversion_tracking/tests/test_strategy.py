import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_factor_mean_reversion_tracking import (
    DualFactorMeanReversionTracking,
    DualFactorMeanReversionTrackingConfig,
)
from strategies.dual_factor_mean_reversion_tracking.strategy import (
    combined_signal,
    keltner_state,
    reversal123_state,
    stochastic_value,
)


class StrategyTests(unittest.TestCase):
    def test_source_default_config_is_constructible(self) -> None:
        config = DualFactorMeanReversionTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            stochastic_period=14,
            stochastic_k_smoothing=1,
            stochastic_d_period=3,
            stochastic_level=50.0,
            keltner_period=10,
            trade_reverse=False,
        )
        strategy = DualFactorMeanReversionTracking(config)
        self.assertEqual(strategy.config.stochastic_period, 14)
        self.assertEqual(strategy.config.keltner_period, 10)
        self.assertFalse(strategy.config.trade_reverse)

    def test_reversal_state_matches_source_conditions(self) -> None:
        self.assertEqual(
            reversal123_state((10.0, 11.0, 12.0), fast=60.0, slow=70.0, level=50.0, previous=0),
            1,
        )
        self.assertEqual(
            reversal123_state((12.0, 11.0, 10.0), fast=40.0, slow=30.0, level=50.0, previous=0),
            -1,
        )
        self.assertEqual(
            reversal123_state((10.0, 11.0, 10.0), fast=60.0, slow=50.0, level=50.0, previous=1),
            1,
        )

    def test_keltner_state_is_sticky_inside_channel(self) -> None:
        self.assertEqual(
            keltner_state(close=88.0, typical_price_average=100.0, range_average=10.0, previous=1),
            -1,
        )
        self.assertEqual(
            keltner_state(close=112.0, typical_price_average=100.0, range_average=10.0, previous=-1),
            1,
        )
        self.assertEqual(
            keltner_state(close=100.0, typical_price_average=100.0, range_average=10.0, previous=-1),
            -1,
        )

    def test_combined_signal_requires_agreement(self) -> None:
        self.assertEqual(combined_signal(1, 1, trade_reverse=False), 1)
        self.assertEqual(combined_signal(-1, -1, trade_reverse=True), 1)
        self.assertEqual(combined_signal(1, -1, trade_reverse=False), 0)

    def test_stochastic_value(self) -> None:
        self.assertAlmostEqual(
            stochastic_value(15.0, (10.0, 20.0), (5.0, 10.0)),
            2.0 / 3.0 * 100.0,
        )
        self.assertIsNone(stochastic_value(10.0, (10.0, 10.0), (10.0, 10.0)))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = DualFactorMeanReversionTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            **{
                key: value
                for key, value in strategy_payload.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy("dual_factor_mean_reversion_tracking", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, DualFactorMeanReversionTrackingConfig)
        self.assertIs(descriptor.strategy_cls, DualFactorMeanReversionTracking)


if __name__ == "__main__":
    unittest.main()
