import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bollinger_band_momentum_breakout import (
    BollingerBandMomentumBreakout,
    BollingerBandMomentumBreakoutConfig,
)
from strategies.bollinger_band_momentum_breakout.strategy import _SignalState


def _bar(
    close: float,
    volume: int,
    ts: int,
    *,
    high_spread: float = 2.0,
    low_spread: float = 2.0,
) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + high_spread:.2f}"),
        low=Price.from_str(f"{close - low_spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(volume),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = BollingerBandMomentumBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=1000.0, leverage=1.0, order_fraction=0.2,
            max_total_exposure_fraction=0.2, max_equivalent_leverage=1.0,
            ma9_length=9,
            ma20_length=20,
            ma60_length=60,
            ma120_length=120,
            daily_volume_length=50,
            rsi_length=14,
            band_length=20,
            band_std_dev=2.0,
            supper_std_dev=1.5,
            upper1_std_dev=1.0,
            trade_size=1.0,
            warmup_days=6,
        )
        strategy = BollingerBandMomentumBreakout(config)
        self.assertEqual(strategy.config.ma120_length, 120)
        self.assertEqual(strategy.config.band_std_dev, 2.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config_values = dict(strategy_values)
        config_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        config_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = BollingerBandMomentumBreakoutConfig(**config_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.ma120_length)

    def test_long_entry_requires_breakout_and_buying_volume(self):
        config = BollingerBandMomentumBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=1000.0, leverage=1.0, order_fraction=0.2,
            max_total_exposure_fraction=0.2, max_equivalent_leverage=1.0,
        )
        state = _SignalState(config)
        result = None
        for index in range(120):
            result = state.update(_bar(100.0 + (index % 2), 100, index + 1))
        self.assertIsNotNone(result)
        result = state.update(_bar(106.0, 1000, 121, high_spread=1.0, low_spread=7.0))
        self.assertIsNotNone(result)
        self.assertTrue(result["long_entry"])

    def test_source_long_and_short_exit_rules(self):
        config = BollingerBandMomentumBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            initial_capital=1000.0, leverage=1.0, order_fraction=0.2,
            max_total_exposure_fraction=0.2, max_equivalent_leverage=1.0,
        )
        strategy = BollingerBandMomentumBreakout(config)
        strategy._entry_price = 100.0
        long_values = {"close": 102.01, "low": 101.0, "ma9": 100.0, "ma20": 100.0, "rsi": 60.0, "high": 103.0, "upper": 104.0}
        short_values = {"close": 97.99, "rsi": 50.0}
        self.assertTrue(strategy._long_exit(long_values))
        self.assertTrue(strategy._short_exit(short_values))


if __name__ == "__main__":
    unittest.main()
