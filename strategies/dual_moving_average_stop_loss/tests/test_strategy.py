import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_moving_average_stop_loss import (
    DualMovingAverageStopLoss,
    DualMovingAverageStopLossConfig,
)
from strategies.dual_moving_average_stop_loss.strategy import stop_levels


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(open_: float, high: float, low: float, close: float, index: int) -> Bar:
    timestamp = (index + 1) * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=timestamp,
        ts_init=timestamp,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualMovingAverageStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            long_enabled=True,
            short_enabled=False,
            ma_length=50,
            long_shift_pct=5.0,
            short_shift_pct=-5.0,
        )
        strategy = DualMovingAverageStopLoss(config)
        self.assertTrue(strategy.config.long_enabled)
        self.assertFalse(strategy.config.short_enabled)
        self.assertEqual(strategy.config.ma_length, 50)

    def test_stop_levels_preserve_source_formula(self):
        self.assertEqual(stop_levels(100.0, 5.0, -5.0), (105.0, 95.0))

    def test_average_uses_ohlc4(self):
        strategy = DualMovingAverageStopLoss(
            DualMovingAverageStopLossConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                ma_length=2,
            ),
        )
        strategy._update_average(_bar(90.0, 120.0, 80.0, 110.0, 0))
        strategy._update_average(_bar(110.0, 140.0, 100.0, 130.0, 1))
        self.assertTrue(strategy._average.initialized)
        self.assertEqual(float(strategy._average.value), 110.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        config = DualMovingAverageStopLossConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        self.assertEqual(str(config.instrument_id), str(config.bar_type.instrument_id))
        self.assertGreaterEqual(config.warmup_days, config.ma_length)
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], values["bar_type"])

    def test_invalid_shift_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "long_shift_pct"):
            DualMovingAverageStopLoss(
                DualMovingAverageStopLossConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BAR_TYPE,
                    long_shift_pct=-1.0,
                ),
            )


if __name__ == "__main__":
    unittest.main()
