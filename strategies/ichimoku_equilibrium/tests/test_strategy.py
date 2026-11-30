import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ichimoku_equilibrium import IchimokuEquilibrium
from strategies.ichimoku_equilibrium import IchimokuEquilibriumConfig
from strategies.ichimoku_equilibrium.strategy import signal_side


class IchimokuEquilibriumTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = IchimokuEquilibriumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            hull_period=12,
            tenkan_period=9,
            kijun_period=24,
            senkou_b_period=51,
            displacement=24,
            cloud_threshold=100.0,
            warmup_days=4,
        )
        strategy = IchimokuEquilibrium(config)
        self.assertEqual(config.hull_period, 12)
        self.assertEqual(config.tenkan_period, 9)
        self.assertEqual(config.kijun_period, 24)
        self.assertEqual(config.senkou_b_period, 51)
        self.assertEqual(config.displacement, 24)
        self.assertEqual(config.cloud_threshold, 100.0)
        self.assertEqual(strategy.ORDER_QUANTITY, 1.0)

    def test_thin_cloud_preserves_contrarian_directions(self) -> None:
        buy = signal_side(
            previous_tenkan=10.0,
            previous_kijun=11.0,
            previous_close=12.0,
            tenkan=10.0,
            kijun=11.0,
            close=9.0,
            cloud_thickness=99.0,
            cloud_threshold=100.0,
        )
        sell = signal_side(
            previous_tenkan=10.0,
            previous_kijun=11.0,
            previous_close=9.0,
            tenkan=10.0,
            kijun=11.0,
            close=12.0,
            cloud_thickness=99.0,
            cloud_threshold=100.0,
        )
        self.assertEqual(buy, OrderSide.BUY)
        self.assertEqual(sell, OrderSide.SELL)

    def test_thick_cloud_preserves_trend_directions(self) -> None:
        buy = signal_side(
            previous_tenkan=10.0,
            previous_kijun=11.0,
            previous_close=9.0,
            tenkan=10.0,
            kijun=11.0,
            close=12.0,
            cloud_thickness=100.0,
            cloud_threshold=100.0,
        )
        sell = signal_side(
            previous_tenkan=10.0,
            previous_kijun=11.0,
            previous_close=12.0,
            tenkan=10.0,
            kijun=11.0,
            close=9.0,
            cloud_thickness=100.0,
            cloud_threshold=100.0,
        )
        self.assertEqual(buy, OrderSide.BUY)
        self.assertEqual(sell, OrderSide.SELL)

    def test_both_lines_must_cross_on_the_same_bar(self) -> None:
        side = signal_side(
            previous_tenkan=10.0,
            previous_kijun=8.0,
            previous_close=9.0,
            tenkan=10.0,
            kijun=8.0,
            close=11.0,
            cloud_thickness=120.0,
            cloud_threshold=100.0,
        )
        self.assertIsNone(side)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = IchimokuEquilibriumConfig(**values)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.senkou_b_period + config.displacement)


if __name__ == "__main__":
    unittest.main()
