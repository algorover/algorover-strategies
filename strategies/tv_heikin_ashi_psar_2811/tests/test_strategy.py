import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.tv_heikin_ashi_psar_2811 import TvTvHeikinAshiPsar2811, TvTvTvTvHeikinAshiPsar28112811Config
from strategies.tv_heikin_ashi_psar_2811.strategy import _TvTvHeikinAshiPsar2811Signal


class TvTvHeikinAshiPsar2811Tests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = TvTvTvTvHeikinAshiPsar28112811Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            sar_start=0.02,
            sar_increment=0.02,
            sar_maximum=0.2,
            start_year=2018,
            start_month=1,
            start_day=1,
            end_year=2100,
            end_month=1,
            end_day=1,
        )
        strategy = TvTvHeikinAshiPsar2811(config)
        self.assertEqual(float(strategy.config.sar_start), 0.02)
        self.assertEqual(float(strategy.config.sar_increment), 0.02)
        self.assertEqual(float(strategy.config.sar_maximum), 0.2)

    def test_signal_initializes_on_second_bar_like_pine(self):
        signal = _TvTvHeikinAshiPsar2811Signal(0.02, 0.02, 0.2)
        first = signal.update(10.0, 20.0, 9.0, 12.0)
        second = signal.update(12.0, 15.0, 11.0, 14.0)
        self.assertIsNone(first.psar)
        self.assertEqual(first.trend_direction, 0)
        self.assertEqual(second.trend_direction, 1)
        self.assertEqual(second.psar, 9.0)

    def test_signal_emits_both_source_reversal_directions(self):
        signal = _TvTvHeikinAshiPsar2811Signal(0.02, 0.02, 0.2)
        bars = [
            (10.0, 20.0, 9.0, 12.0),
            (12.0, 15.0, 11.0, 14.0),
            (2.0, 3.0, 1.0, 2.0),
            (20.0, 22.0, 19.0, 21.0),
        ]
        updates = [signal.update(*bar) for bar in bars]
        self.assertEqual(updates[2].reversal, -1)
        self.assertEqual(updates[3].reversal, 1)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = TvTvTvTvHeikinAshiPsar28112811Config(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        TvTvHeikinAshiPsar2811(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])


if __name__ == "__main__":
    unittest.main()
