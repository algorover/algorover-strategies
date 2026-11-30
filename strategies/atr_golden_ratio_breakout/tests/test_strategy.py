from __future__ import annotations

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import json
from pathlib import Path
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.atr_golden_ratio_breakout as package
from strategies.atr_golden_ratio_breakout.strategy import AtrGoldenRatioBreakout
from strategies.atr_golden_ratio_breakout.strategy import AtrGoldenRatioBreakoutConfig
from strategies.atr_golden_ratio_breakout.strategy import channel_cross_signals


class AtrGoldenRatioBreakoutTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_defaults(self):
        config = AtrGoldenRatioBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            initial_capital=100000, order_fraction=0.3,
        )

        self.assertEqual(config.length, 52)
        self.assertEqual(config.upper_multiplier, 1.618)
        self.assertEqual(config.lower_multiplier, 2.618)
        self.assertEqual(config.warmup_days, 4)
        self.assertIsNotNone(AtrGoldenRatioBreakout(config))

    def test_signal_direction_matches_pine_crossunder_calls(self):
        self.assertEqual(
            channel_cross_signals(
                close=89.0,
                previous_close=92.0,
                upper_level=111.0,
                previous_upper_level=110.0,
                lower_level=90.0,
                previous_lower_level=91.0,
            ),
            (True, False),
        )
        self.assertEqual(
            channel_cross_signals(
                close=112.0,
                previous_close=108.0,
                upper_level=111.0,
                previous_upper_level=109.0,
                lower_level=90.0,
                previous_lower_level=91.0,
            ),
            (False, True),
        )

    def test_signal_requires_previous_initialized_levels(self):
        self.assertEqual(
            channel_cross_signals(
                close=89.0,
                previous_close=None,
                upper_level=111.0,
                previous_upper_level=None,
                lower_level=90.0,
                previous_lower_level=None,
            ),
            (False, False),
        )

    def test_default_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_values["instrument_id"])
        bar_type = BarType.from_str(strategy_values["bar_type"])
        config = AtrGoldenRatioBreakoutConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            length=strategy_values["length"],
            upper_multiplier=strategy_values["upper_multiplier"],
            lower_multiplier=strategy_values["lower_multiplier"],
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            order_fraction=strategy_values["order_fraction"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_values["max_equivalent_leverage"],
            warmup_days=strategy_values["warmup_days"],
        )

        self.assertEqual(config.instrument_id, instrument_id)
        self.assertEqual(config.bar_type.instrument_id, instrument_id)
        self.assertGreater(config.length, 0)
        self.assertGreater(config.upper_multiplier, 0.0)
        self.assertGreater(config.lower_multiplier, 0.0)
        self.assertGreaterEqual(config.warmup_days * 24, config.length)

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [AtrGoldenRatioBreakoutConfig])
        self.assertEqual(strategies, [AtrGoldenRatioBreakout])



class ExposureSizingTest(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=70001.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=100000,
                leverage=1.0,
                order_fraction=0.3,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=1.0,
                price=100.0,
                current_equity=100000,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=70001.0,
            )

if __name__ == "__main__":
    unittest.main()
