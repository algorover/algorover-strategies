from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.atr_parabolic_sar_trend_flip import AtrParabolicSarTrendFlip
from strategies.atr_parabolic_sar_trend_flip import AtrParabolicSarTrendFlipConfig
from strategies.atr_parabolic_sar_trend_flip.strategy import _AtrParabolicSar
from strategies.atr_parabolic_sar_trend_flip.strategy import _WilderAtr


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = AtrParabolicSarTrendFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            atr_length=14,
            start=0.02,
            increment=0.02,
            maximum=0.2,
            entry_bars=1,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = AtrParabolicSarTrendFlip(config)
        self.assertEqual(strategy.config.atr_length, 14)
        self.assertEqual(strategy.config.entry_bars, 1)
        self.assertAlmostEqual(strategy.config.maximum, 0.2)

    def test_first_candle_sets_second_bar_long_entry(self):
        state = _AtrParabolicSar(14, 0.02, 0.02, 0.2)
        self.assertEqual(state.update(100.0, 111.0, 99.0, 110.0), (False, False))
        self.assertEqual(state.update(110.0, 113.0, 108.0, 112.0), (True, False))
        self.assertEqual(state.trend_dir, 1)
        self.assertEqual(state.trend_bars, 1)
        self.assertEqual(state.psar, 99.0)

    def test_close_crossing_prior_stop_flips_short(self):
        state = _AtrParabolicSar(14, 0.02, 0.02, 0.2)
        state.update(100.0, 111.0, 99.0, 110.0)
        state.update(110.0, 113.0, 108.0, 112.0)
        previous_extreme = state.extreme
        self.assertEqual(state.update(112.0, 112.0, 95.0, 98.0), (False, True))
        self.assertEqual(state.trend_dir, -1)
        self.assertEqual(state.trend_bars, -1)
        self.assertEqual(state.psar, previous_extreme)
        self.assertEqual(state.acceleration, 0.02)

    def test_atr_falls_back_to_true_range_then_uses_wilder_average(self):
        atr = _WilderAtr(3)
        self.assertEqual(atr.update(12.0, 10.0, 11.0), 2.0)
        self.assertEqual(atr.update(14.0, 11.0, 13.0), 3.0)
        self.assertEqual(atr.update(16.0, 12.0, 15.0), 3.0)
        self.assertAlmostEqual(atr.update(18.0, 14.0, 17.0), 10.0 / 3.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = AtrParabolicSarTrendFlipConfig(
            **values,
        )
        AtrParabolicSarTrendFlip(config)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertLessEqual(config.start, config.maximum)
        self.assertGreaterEqual(config.warmup_days * 24, config.atr_length)

    def test_local_discovery(self):
        resolved = resolve_strategy("atr_parabolic_sar_trend_flip", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)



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
