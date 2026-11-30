import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.keltner_channel_stop_flip import KeltnerChannelStopFlip
from strategies.keltner_channel_stop_flip import KeltnerChannelStopFlipConfig


def _bar(bar_type: BarType, close: float, index: int, *, spread: float = 1.0) -> Bar:
    ts = index * 3_600_000_000_000
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = KeltnerChannelStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            use_true_range=True,
            length=20,
            multiplier=1.0,
        )
        self.assertTrue(config.use_true_range)
        self.assertEqual(config.length, 20)
        self.assertEqual(config.multiplier, 1.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_config = KeltnerChannelStopFlipConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(strategy_config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), market["bar_type"])
        self.assertGreaterEqual(strategy_config.warmup_days * 24, strategy_config.length)

    def test_detects_upper_and_lower_crossovers(self) -> None:
        config = KeltnerChannelStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            use_true_range=False,
            length=2,
            multiplier=1.0,
        )
        strategy = KeltnerChannelStopFlip(config)
        self.assertIsNone(strategy._advance(_bar(self.bar_type, 100.0, 1, spread=0.1)))
        flat = strategy._advance(_bar(self.bar_type, 100.0, 2, spread=0.1))
        self.assertIsNotNone(flat)
        upper = strategy._advance(_bar(self.bar_type, 104.0, 3, spread=0.1))
        self.assertIsNotNone(upper)
        self.assertTrue(upper["cross_upper"])
        lower = strategy._advance(_bar(self.bar_type, 96.0, 4, spread=0.1))
        self.assertIsNotNone(lower)
        self.assertTrue(lower["cross_lower"])

    def test_true_range_uses_previous_close_gap(self) -> None:
        config = KeltnerChannelStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            length=2,
            multiplier=1.0,
        )
        strategy = KeltnerChannelStopFlip(config)
        strategy._advance(_bar(self.bar_type, 100.0, 1, spread=1.0))
        state = strategy._advance(_bar(self.bar_type, 110.0, 2, spread=1.0))
        self.assertIsNotNone(state)
        self.assertAlmostEqual(state["upper"], 111.5)


if __name__ == "__main__":
    unittest.main()
