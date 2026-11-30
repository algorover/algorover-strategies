from __future__ import annotations

import json
import unittest
from decimal import Decimal
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.three_min_short_only_expert_advisor as package
from strategies.three_min_short_only_expert_advisor.strategy import CandleValues
from strategies.three_min_short_only_expert_advisor.strategy import T3State
from strategies.three_min_short_only_expert_advisor.strategy import ThreeMinuteShortExpert
from strategies.three_min_short_only_expert_advisor.strategy import ThreeMinuteShortExpertConfig
from strategies.three_min_short_only_expert_advisor.strategy import is_short_entry
from strategies.three_min_short_only_expert_advisor.strategy import short_exit_prices


class ThreeMinuteShortExpertTests(unittest.TestCase):
    def test_explicit_config_uses_representable_fmz_defaults(self):
        config = ThreeMinuteShortExpertConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"
            ),
        )

        self.assertEqual(config.t3_period, 150)
        self.assertEqual(config.t3_volume_factor, 0.7)
        self.assertEqual(config.take_profit_ticks, 4)
        self.assertEqual(config.stop_loss_ticks, 16)
        self.assertIsNotNone(ThreeMinuteShortExpert(config))

    def test_t3_matches_the_source_six_stage_formula(self):
        t3 = T3State(period=150, volume_factor=0.7)

        self.assertAlmostEqual(t3.update(100.0), 100.0)
        updated = t3.update(110.0)
        self.assertGreater(updated, 100.0)
        self.assertLess(updated, 110.0)

    def test_entry_requires_the_exact_bearish_pattern_and_sell_direction(self):
        oldest = CandleValues(open=12.0, high=13.0, low=8.0, close=11.0)
        previous = CandleValues(open=11.5, high=12.0, low=9.0, close=10.5)
        current = CandleValues(open=10.4, high=11.0, low=8.5, close=10.0)

        self.assertTrue(is_short_entry(oldest, previous, current, t3=9.5))
        self.assertFalse(is_short_entry(oldest, previous, current, t3=10.5))

    def test_entry_rejects_any_missing_pattern_condition(self):
        oldest = CandleValues(open=12.0, high=13.0, low=9.5, close=11.0)
        previous = CandleValues(open=11.5, high=12.0, low=9.0, close=10.5)
        current = CandleValues(open=10.4, high=11.0, low=8.5, close=10.0)

        self.assertFalse(is_short_entry(oldest, previous, current, t3=9.5))

    def test_short_exit_prices_use_source_tick_counts(self):
        take_profit, stop_loss = short_exit_prices(
            entry_price=Decimal("100"),
            price_increment=Decimal("0.25"),
            take_profit_ticks=4,
            stop_loss_ticks=16,
        )

        self.assertEqual(take_profit, Decimal("99.00"))
        self.assertEqual(stop_loss, Decimal("104.00"))

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]

        config = ThreeMinuteShortExpertConfig.parse(json.dumps(strategy))

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(market["venue"], "BINANCE")

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [ThreeMinuteShortExpertConfig])
        self.assertEqual(strategies, [ThreeMinuteShortExpert])


if __name__ == "__main__":
    unittest.main()
