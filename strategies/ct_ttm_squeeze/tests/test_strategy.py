import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ct_ttm_squeeze import CtTtmSqueeze, CtTtmSqueezeConfig
from strategies.ct_ttm_squeeze.strategy import _linreg_endpoint, _signal_from_oscillator


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class CtTtmSqueezeTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = CtTtmSqueezeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.length, 20)
        self.assertEqual(config.warmup_days, 40)

    def test_linear_regression_returns_window_endpoint(self) -> None:
        self.assertAlmostEqual(_linreg_endpoint((1.0, 3.0, 5.0, 7.0)), 7.0)

    def test_signal_direction_matches_oscillator_sign(self) -> None:
        self.assertEqual(_signal_from_oscillator(0.25), (True, False))
        self.assertEqual(_signal_from_oscillator(-0.25), (False, True))
        self.assertEqual(_signal_from_oscillator(0.0), (False, False))
        self.assertEqual(_signal_from_oscillator(None), (False, False))

    def test_oscillator_waits_for_both_source_windows(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        config = CtTtmSqueezeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            length=3,
            warmup_days=6,
        )
        strategy = CtTtmSqueeze(config)
        values = [
            strategy._advance(_bar(bar_type, close + 1.0, close - 1.0, close, index))
            for index, close in enumerate((10.0, 11.0, 12.0, 13.0, 14.0))
        ]
        self.assertEqual(values[:4], [None, None, None, None])
        self.assertIsNotNone(values[4])
        self.assertGreater(values[4], 0.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_values = payload["strategy"]
        config = CtTtmSqueezeConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            length=strategy_values["length"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.length * 2)


if __name__ == "__main__":
    unittest.main()
