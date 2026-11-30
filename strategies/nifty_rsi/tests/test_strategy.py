import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.nifty_rsi import NiftyRsi, NiftyRsiConfig
from strategies.nifty_rsi.strategy import _RsiState


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class NiftyRsiTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = NiftyRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            rsi_period=2,
            rsi_lower=20.0,
            rsi_upper=70.0,
            end_time_ns=1_701_302_400_000_000_000,
        )
        strategy = NiftyRsi(config)
        self.assertEqual(strategy.config.rsi_period, 2)
        self.assertEqual(strategy.config.rsi_lower, 20.0)
        self.assertEqual(strategy.config.rsi_upper, 70.0)

    def test_rsi_reports_both_source_crossings(self):
        state = _RsiState(period=2)
        signals = [state.update(close, 20.0, 70.0) for close in (100.0, 90.0, 80.0, 90.0, 110.0, 90.0)]
        self.assertEqual(signals[3], (True, False))
        self.assertEqual(signals[5], (False, True))

    def test_strategy_advances_from_daily_bars(self):
        config = NiftyRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = NiftyRsi(config)
        signals = [strategy._advance(_bar(close, index + 1)) for index, close in enumerate((100, 90, 80, 90))]
        self.assertEqual(signals[-1], (True, False))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = NiftyRsiConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            rsi_period=strategy_values["rsi_period"],
            rsi_lower=strategy_values["rsi_lower"],
            rsi_upper=strategy_values["rsi_upper"],
            end_time_ns=strategy_values["end_time_ns"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.rsi_lower, config.rsi_upper)
        self.assertGreaterEqual(config.warmup_days, config.rsi_period + 2)


if __name__ == "__main__":
    unittest.main()
