import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_factor_momentum_tracking_reversal import (
    DualFactorMomentumTrackingReversal,
    DualFactorMomentumTrackingReversalConfig,
)
from strategies.dual_factor_momentum_tracking_reversal.strategy import (
    _LaguerreRsi,
    reversal123_state,
    stochastic_value,
)


class DualFactorMomentumTrackingReversalTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualFactorMomentumTrackingReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            stochastic_period=14,
            stochastic_k_smoothing=1,
            stochastic_d_period=3,
            stochastic_level=50.0,
            gamma=0.5,
            buy_band=0.8,
            sell_band=0.2,
            trade_reverse=False,
        )
        strategy = DualFactorMomentumTrackingReversal(config)
        self.assertEqual(strategy.config.stochastic_period, 14)
        self.assertEqual(strategy.config.gamma, 0.5)
        self.assertFalse(strategy.config.trade_reverse)

    def test_reversal_state_preserves_direction_and_sticky_state(self):
        self.assertEqual(
            reversal123_state((98.0, 99.0, 100.0), fast=55.0, slow=60.0, level=50.0, previous=0),
            1,
        )
        self.assertEqual(
            reversal123_state((102.0, 101.0, 100.0), fast=45.0, slow=40.0, level=50.0, previous=0),
            -1,
        )
        self.assertEqual(
            reversal123_state((100.0, 100.0, 100.0), fast=50.0, slow=50.0, level=50.0, previous=-1),
            -1,
        )

    def test_stochastic_and_laguerre_helpers_match_source_rules(self):
        self.assertEqual(stochastic_value(18.0, (10.0, 20.0), (5.0, 8.0)), 86.66666666666667)
        indicator = _LaguerreRsi(gamma=0.5, buy_band=0.8, sell_band=0.2)
        value = indicator.update(100.0)
        self.assertAlmostEqual(value, 5.0 / 7.0)
        self.assertEqual(indicator.pos, 0)
        for close in (90.0, 80.0, 70.0, 60.0):
            indicator.update(close)
        self.assertIn(indicator.pos, (-1, 1))

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = DualFactorMomentumTrackingReversalConfig(
            **{
                **strategy_payload,
                "instrument_id": InstrumentId.from_str(strategy_payload["instrument_id"]),
                "bar_type": BarType.from_str(strategy_payload["bar_type"]),
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_local_discovery_resolves_package(self):
        resolved = resolve_strategy("dual_factor_momentum_tracking_reversal", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(resolved.strategy_cls, DualFactorMomentumTrackingReversal)
        self.assertIs(resolved.config_cls, DualFactorMomentumTrackingReversalConfig)


if __name__ == "__main__":
    unittest.main()
