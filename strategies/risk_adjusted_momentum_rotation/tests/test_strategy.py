from __future__ import annotations

from collections import deque
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.risk_adjusted_momentum_rotation import (
    RiskAdjustedCrossSectionalMomentum,
    RiskAdjustedCrossSectionalMomentumConfig,
)
from strategies.risk_adjusted_momentum_rotation.strategy import select_risk_balanced_targets


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = RiskAdjustedCrossSectionalMomentumConfig(
            instrument_ids=(
                InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            ),
            bar_types=(
                BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ),
            top_n=1,
        )
        strategy = RiskAdjustedCrossSectionalMomentum(config)
        self.assertEqual(strategy.config.rebalance_bars, 24)
        self.assertEqual(strategy.config.warmup_days, 14)
        self.assertEqual(strategy.config.notional_fraction, 1.0)

    def test_selects_market_neutral_inverse_volatility_baskets(self) -> None:
        histories = [
            deque([100.0, 105.0, 109.0, 116.0, 122.0]),
            deque([100.0, 97.0, 94.0, 89.0, 85.0]),
            deque([100.0, 120.0, 100.0, 120.0, 100.0]),
            deque([100.0, 80.0, 100.0, 80.0, 100.0]),
        ]
        target = select_risk_balanced_targets(
            histories,
            momentum_bars=4,
            top_n=1,
            minimum_score_spread=0.1,
            allow_short=True,
        )
        self.assertEqual(set(target), {0, 1})
        self.assertGreater(target[0], 0.0)
        self.assertLess(target[1], 0.0)
        self.assertAlmostEqual(sum(weight for weight in target.values() if weight > 0), 0.5)
        self.assertAlmostEqual(sum(-weight for weight in target.values() if weight < 0), 0.5)

    def test_stays_flat_when_cross_sectional_dispersion_is_small(self) -> None:
        histories = [deque([100.0, 101.0, 102.0, 103.0, 104.0]) for _ in range(4)]
        self.assertEqual(
            select_risk_balanced_targets(
                histories,
                momentum_bars=4,
                top_n=1,
                minimum_score_spread=0.1,
                allow_short=True,
            ),
            {},
        )


if __name__ == "__main__":
    unittest.main()
