import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.adx_filtered_chande_kroll_stop import (
    AdxFilteredChandeKrollStop,
    AdxFilteredChandeKrollStopConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(high: float, low: float, close: float, index: int) -> Bar:
    ts = (index + 1) * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = AdxFilteredChandeKrollStopConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            p_period=10,
            atr_multiplier=1,
            stop_lookback=9,
            adx_smoothing=14,
            di_length=14,
            adx_threshold=20,
        )
        strategy = AdxFilteredChandeKrollStop(config)
        self.assertEqual(strategy.config.p_period, 10)
        self.assertEqual(strategy.config.atr_multiplier, 1)
        self.assertEqual(strategy.config.stop_lookback, 9)
        self.assertEqual(strategy.config.adx_smoothing, 14)
        self.assertEqual(strategy.config.di_length, 14)
        self.assertEqual(strategy.config.adx_threshold, 20)

    def test_signal_direction_matches_source(self):
        strategy = AdxFilteredChandeKrollStop(
            AdxFilteredChandeKrollStopConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                p_period=2,
                atr_multiplier=1,
                stop_lookback=2,
                adx_smoothing=2,
                di_length=2,
                adx_threshold=1,
            ),
        )
        bars = [
            _bar(110, 90, 100, 0),
            _bar(112, 92, 105, 1),
            _bar(114, 94, 108, 2),
            _bar(116, 96, 110, 3),
            _bar(118, 98, 112, 4),
        ]
        for bar in bars:
            strategy._advance(bar, trade=False)

        strategy._previous_close = 120.0
        strategy._previous_stop_long = 100.0
        strategy._previous_stop_short = 200.0
        strategy._adx.value = 50.0
        strategy._update_adx = lambda high, low, true_range: 50.0
        strategy._first_low_stops.clear()
        strategy._first_low_stops.extend([100.0, 100.0])
        strategy._first_high_stops.clear()
        strategy._first_high_stops.extend([200.0, 200.0])
        long_signal, short_signal = strategy._advance(_bar(115, 80, 90, 5), trade=True)
        self.assertTrue(long_signal)
        self.assertFalse(short_signal)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = AdxFilteredChandeKrollStopConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            **{key: value for key, value in values.items() if key not in {"instrument_id", "bar_type"}},
        )
        self.assertEqual(str(config.instrument_id), str(config.bar_type.instrument_id))
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], values["bar_type"])


if __name__ == "__main__":
    unittest.main()
