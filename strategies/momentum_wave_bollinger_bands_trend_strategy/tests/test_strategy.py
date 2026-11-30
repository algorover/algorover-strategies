import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.momentum_wave_bollinger_bands_trend_strategy import (
    MomentumWaveBollingerBandsTrendStrategy,
    MomentumWaveBollingerBandsTrendStrategyConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _make_bar(index: int, close: float) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 14_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close:.2f}"),
        low=Price.from_str(f"{close:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


def _source_default_strategy() -> MomentumWaveBollingerBandsTrendStrategy:
    config = MomentumWaveBollingerBandsTrendStrategyConfig(
        instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        bar_type=BAR_TYPE,
        length=8,
        mult=1.0,
    )
    return MomentumWaveBollingerBandsTrendStrategy(config)


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        strategy = _source_default_strategy()
        self.assertEqual(strategy.config.length, 8)
        self.assertEqual(strategy.config.mult, 1.0)

    def test_close_crosses_above_upper_band(self):
        strategy = _source_default_strategy()
        for index in range(8):
            strategy._advance(_make_bar(index, 100.0), trade=False)
        signal = strategy._advance(_make_bar(8, 110.0), trade=True)
        self.assertEqual(signal, OrderSide.BUY)

    def test_close_crosses_below_lower_band(self):
        strategy = _source_default_strategy()
        for index in range(8):
            strategy._advance(_make_bar(index, 100.0), trade=False)
        signal = strategy._advance(_make_bar(8, 90.0), trade=True)
        self.assertEqual(signal, OrderSide.SELL)

    def test_default_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_payload = payload["strategy"]
        config = MomentumWaveBollingerBandsTrendStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            length=strategy_payload["length"],
            mult=strategy_payload["mult"],
            order_fraction=strategy_payload["order_fraction"],
            warmup_days=strategy_payload["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.length, 0)
        self.assertGreater(config.mult, 0.0)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertGreater(config.warmup_days * 24, config.length * 4)


if __name__ == "__main__":
    unittest.main()
