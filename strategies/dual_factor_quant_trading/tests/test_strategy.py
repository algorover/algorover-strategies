import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_factor_quant_trading import (
    DualFactorQuantTrading,
    DualFactorQuantTradingConfig,
)
from strategies.dual_factor_quant_trading.strategy import (
    nearest_prime_difference,
    next_reversal_state,
)


class DualFactorQuantTradingTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = DualFactorQuantTradingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            stochastic_length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            prime_tolerance_pct=5.0,
            reverse=False,
        )
        strategy = DualFactorQuantTrading(config)
        self.assertEqual(strategy.config.stochastic_length, 14)
        self.assertEqual(strategy.config.prime_tolerance_pct, 5.0)
        self.assertFalse(strategy.config.reverse)

    def test_prime_difference_preserves_signed_nearest_candidate(self):
        self.assertEqual(nearest_prime_difference(10.0, 50.0), 1.0)
        self.assertEqual(nearest_prime_difference(12.0, 50.0), -1.0)
        self.assertEqual(nearest_prime_difference(13.0, 50.0), 0.0)

    def test_reversal_direction_and_persistence_match_source(self):
        self.assertEqual(next_reversal_state(10, 11, 12, 60, 65, 50, 0), 1)
        self.assertEqual(next_reversal_state(12, 11, 10, 40, 35, 50, 1), -1)
        self.assertEqual(next_reversal_state(10, 11, 10, 55, 55, 50, -1), -1)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualFactorQuantTradingConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy("dual_factor_quant_trading", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, DualFactorQuantTrading)
        self.assertIs(descriptor.config_cls, DualFactorQuantTradingConfig)


if __name__ == "__main__":
    unittest.main()
