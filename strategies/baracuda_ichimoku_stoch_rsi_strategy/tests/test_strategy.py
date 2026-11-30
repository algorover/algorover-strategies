from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from strategies.baracuda_ichimoku_stoch_rsi_strategy.strategy import _DonchianMidpoint
from strategies.baracuda_ichimoku_stoch_rsi_strategy.strategy import _StochRsi
from strategies.baracuda_ichimoku_stoch_rsi_strategy.strategy import (
    BaracudaIchimokuStochRsiStrategyConfig,
)
from strategies.baracuda_ichimoku_stoch_rsi_strategy.strategy import weighted_signal


class WeightedSignalTests(unittest.TestCase):
    def test_strong_and_weak_long_weights_are_both_counted(self) -> None:
        signal = weighted_signal(
            conversion_line=11.0,
            base_line=10.0,
            lead_line_1=12.0,
            lead_line_2=9.0,
            stoch_k=50.0,
            stoch_d=50.0,
            decision_weight=50,
            ichimoku_strong_weight=35,
            ichimoku_weak_weight=20,
            stoch_rsi_weight=30,
            oversold=20,
            overbought=80,
        )
        self.assertEqual(signal, "LONG")

    def test_strong_and_weak_short_weights_are_both_counted(self) -> None:
        signal = weighted_signal(
            conversion_line=9.0,
            base_line=10.0,
            lead_line_1=8.0,
            lead_line_2=11.0,
            stoch_k=50.0,
            stoch_d=50.0,
            decision_weight=50,
            ichimoku_strong_weight=35,
            ichimoku_weak_weight=20,
            stoch_rsi_weight=30,
            oversold=20,
            overbought=80,
        )
        self.assertEqual(signal, "SHORT")

    def test_score_must_strictly_exceed_decision_weight(self) -> None:
        signal = weighted_signal(
            conversion_line=11.0,
            base_line=10.0,
            lead_line_1=10.0,
            lead_line_2=10.0,
            stoch_k=10.0,
            stoch_d=5.0,
            decision_weight=50,
            ichimoku_strong_weight=35,
            ichimoku_weak_weight=20,
            stoch_rsi_weight=30,
            oversold=20,
            overbought=80,
        )
        self.assertIsNone(signal)


class IndicatorTests(unittest.TestCase):
    def test_donchian_midpoint_waits_for_the_full_window(self) -> None:
        midpoint = _DonchianMidpoint(3)
        self.assertIsNone(midpoint.update(11.0, 8.0))
        self.assertIsNone(midpoint.update(13.0, 9.0))
        self.assertEqual(midpoint.update(12.0, 7.0), 10.0)

    def test_stoch_rsi_warms_up_and_returns_bounded_values(self) -> None:
        indicator = _StochRsi(8, 5, 3, 3)
        result = None
        closes = [100, 101, 99, 102, 100, 103, 101, 104, 102, 105] * 3
        for close in closes:
            result = indicator.update(float(close))
        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(0.0 <= result[0] <= 100.0)
        self.assertTrue(0.0 <= result[1] <= 100.0)


class ConfigurationTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = BaracudaIchimokuStochRsiStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            initial_capital=10000.0,
            order_fraction=1.0,
            decision_weight=50,
            ichimoku_strong_weight=35,
            ichimoku_standard_weight=20,
            ichimoku_weak_weight=20,
            stoch_rsi_weight=30,
            conversion_period=9,
            base_period=26,
            lagging_span_2_period=52,
            displacement=5,
            rsi_length=8,
            stoch_length=5,
            smooth_k=3,
            smooth_d=3,
            oversold=20,
            overbought=80,
        )
        self.assertEqual(config.decision_weight, 50)
        self.assertEqual(config.ichimoku_strong_weight, 35)
        self.assertEqual(config.ichimoku_standard_weight, 20)
        self.assertEqual(config.ichimoku_weak_weight, 20)
        self.assertEqual(config.stoch_rsi_weight, 30)
        self.assertEqual(config.conversion_period, 9)
        self.assertEqual(config.base_period, 26)
        self.assertEqual(config.lagging_span_2_period, 52)
        self.assertEqual(config.displacement, 5)
        self.assertEqual(config.rsi_length, 8)
        self.assertEqual(config.stoch_length, 5)
        self.assertEqual(config.smooth_k, 3)
        self.assertEqual(config.smooth_d, 3)
        self.assertEqual(config.oversold, 20)
        self.assertEqual(config.overbought, 80)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        config = BaracudaIchimokuStochRsiStrategyConfig(**preset["strategy"])
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days * 24, config.lagging_span_2_period)

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                initial_capital=10000.0,
                leverage=1.0,
                order_fraction=1.0,
                max_total_exposure_fraction=1.0,
                max_equivalent_leverage=5.0,
                price=100000.0,
                current_equity=10000.0,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=50000.0,
            )


if __name__ == "__main__":
    unittest.main()
