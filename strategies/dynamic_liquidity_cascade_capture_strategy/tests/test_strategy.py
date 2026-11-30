import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
import strategies.dynamic_liquidity_cascade_capture_strategy as package
from strategies.dynamic_liquidity_cascade_capture_strategy import (
    DynamicLiquidityCascadeCapture,
    DynamicLiquidityCascadeCaptureConfig,
)
from strategies.dynamic_liquidity_cascade_capture_strategy.strategy import (
    _CascadeSignals,
    _PineAtr,
    _PineEma,
    _PineSma,
    trailing_stop_exit,
)


class PackageTests(unittest.TestCase):
    def test_package_exports_and_discovery(self) -> None:
        self.assertEqual(
            package.__all__,
            [
                "DynamicLiquidityCascadeCapture",
                "DynamicLiquidityCascadeCaptureConfig",
            ],
        )
        self.assertIsNotNone(
            resolve_strategy(
                "dynamic_liquidity_cascade_capture_strategy",
                strategies_root=Path(__file__).resolve().parents[2],
            )
        )

    def test_source_defaults_construct_explicitly(self) -> None:
        config = DynamicLiquidityCascadeCaptureConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            sma_length=15,
            ema_length=30,
            extreme_length=89,
            rebound_threshold=-1.0,
            atr_length=14,
            atr_multiplier=2.0,
            order_fraction=1.0,
            warmup_days=120,
        )
        strategy = DynamicLiquidityCascadeCapture(config)
        self.assertEqual(int(strategy.config.sma_length), 15)
        self.assertEqual(int(strategy.config.ema_length), 30)
        self.assertEqual(int(strategy.config.extreme_length), 89)
        self.assertEqual(float(strategy.config.rebound_threshold), -1.0)
        self.assertEqual(int(strategy.config.atr_length), 14)
        self.assertEqual(float(strategy.config.atr_multiplier), 2.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = DynamicLiquidityCascadeCaptureConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **values,
        )
        self.assertEqual(bar_type.instrument_id, instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.sma_length)
        self.assertGreater(config.extreme_length, config.atr_length)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)

    def test_moving_average_and_atr_seeding_match_pine(self) -> None:
        sma = _PineSma(3)
        self.assertEqual([sma.update(v) for v in (1.0, 2.0, 3.0)], [None, None, 2.0])
        ema = _PineEma(3)
        self.assertEqual([ema.update(v) for v in (1.0, 3.0, 5.0)], [1.0, 2.0, 3.5])
        atr = _PineAtr(2)
        self.assertIsNone(atr.update(12.0, 8.0, 10.0))
        self.assertEqual(atr.update(15.0, 9.0, 14.0), 5.0)

    def test_three_long_extremes_latch_buy_condition(self) -> None:
        signals = _CascadeSignals(sma_length=1, ema_length=3, extreme_length=4)
        outputs = [signals.update(close) for close in (100.0, 90.0, 80.0, 70.0, 75.0)]
        self.assertFalse(outputs[1][0])
        self.assertFalse(outputs[2][0])
        self.assertTrue(outputs[3][0])
        self.assertTrue(outputs[4][0])
        self.assertEqual(signals.long_liquidation_count, 3)

    def test_source_trailing_stop_formula_is_literal(self) -> None:
        self.assertFalse(trailing_stop_exit(close=100.0, atr=4.0, multiplier=2.0))
        self.assertTrue(trailing_stop_exit(close=100.0, atr=-1.0, multiplier=2.0))

    def test_invalid_order_fraction_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "order_fraction"):
            DynamicLiquidityCascadeCapture(
                DynamicLiquidityCascadeCaptureConfig(
                    instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
                    ),
                    order_fraction=1.1,
                )
            )


if __name__ == "__main__":
    unittest.main()
