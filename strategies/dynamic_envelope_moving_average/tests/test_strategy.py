from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dynamic_envelope_moving_average as strategy_package
from strategies.dynamic_envelope_moving_average.strategy import DynamicEnvelopeMovingAverageConfig
from strategies.dynamic_envelope_moving_average.strategy import _RollingSma
from strategies.dynamic_envelope_moving_average.strategy import active_envelopes
from strategies.dynamic_envelope_moving_average.strategy import envelope_levels


class SignalMathTest(unittest.TestCase):
    def test_source_defaults_produce_three_equal_allocation_levels(self) -> None:
        values = active_envelopes((0.05, 0.10, 0.15, 0.0, 0.0))
        self.assertEqual(values, (0.05, 0.10, 0.15))
        self.assertEqual(
            envelope_levels(100.0, values),
            ((95.0, 105.0), (90.0, 110.00000000000001), (85.0, 114.99999999999999)),
        )

    def test_rolling_sma_uses_a_full_window(self) -> None:
        average = _RollingSma(5)
        for value in (1.0, 2.0, 3.0, 4.0):
            average.update_raw(value)
        self.assertFalse(average.initialized)
        average.update_raw(5.0)
        self.assertTrue(average.initialized)
        self.assertEqual(average.value, 3.0)
        average.update_raw(10.0)
        self.assertEqual(average.value, 4.8)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DynamicEnvelopeMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ma_window=5,
            envelope_1_pct=0.05,
            envelope_2_pct=0.10,
            envelope_3_pct=0.15,
            envelope_4_pct=0.0,
            envelope_5_pct=0.0,
            use_longs=True,
            use_shorts=True,
            fallback_equity=1000.0,
            warmup_days=1,
        )
        self.assertEqual(config.ma_window, 5)
        self.assertEqual(
            active_envelopes(
                (
                    config.envelope_1_pct,
                    config.envelope_2_pct,
                    config.envelope_3_pct,
                    config.envelope_4_pct,
                    config.envelope_5_pct,
                )
            ),
            (0.05, 0.10, 0.15),
        )
        self.assertTrue(config.use_longs)
        self.assertTrue(config.use_shorts)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DynamicEnvelopeMovingAverageConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days * 24, config.ma_window)
        self.assertTrue(active_envelopes((config.envelope_1_pct, config.envelope_2_pct, config.envelope_3_pct, config.envelope_4_pct, config.envelope_5_pct)))

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dynamic_envelope_moving_average", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "DynamicEnvelopeMovingAverage")
        self.assertEqual(descriptor.config_cls.__name__, "DynamicEnvelopeMovingAverageConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DynamicEnvelopeMovingAverage", "DynamicEnvelopeMovingAverageConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dynamic-envelope-moving-average")


if __name__ == "__main__":
    unittest.main()
