import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.macd_donchian_trend import MacdDonchianTrend, MacdDonchianTrendConfig
from strategies.macd_donchian_trend.strategy import _SignalEngine, _SignalState


class MacdDonchianTrendTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = MacdDonchianTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_period=12,
            slow_period=26,
            signal_period=9,
            oscillator_ma_type="EMA",
            signal_ma_type="EMA",
            donchian_upper_period=50,
            donchian_lower_period=50,
            atr_period=14,
            risk_per_trade=0.01,
            sizing_atr_multiplier=2.0,
            stop_atr_multiplier=4.0,
            sizing_capital=50000.0,
            max_entries=3,
        )
        strategy = MacdDonchianTrend(config)
        self.assertEqual(strategy.config.max_entries, 3)
        self.assertEqual(strategy.config.stop_atr_multiplier, 4.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        values = dict(document["strategy"])
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = MacdDonchianTrendConfig(
            **values,
            instrument_id=instrument_id,
            bar_type=bar_type,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(document["backtest"]["markets"][0]["bar_type"], str(config.bar_type))
        self.assertGreaterEqual(config.warmup_days * 24, config.donchian_upper_period)

    def test_donchian_uses_only_prior_bars(self) -> None:
        engine = _SignalEngine(2, 3, 2, 3, 3, 2)
        states = []
        for index, close in enumerate((10.0, 11.0, 12.0, 20.0, 19.0, 18.0)):
            states.append(engine.update(close + 1.0, close - 1.0, close))
        state = states[3]
        self.assertIsNotNone(state)
        assert state is not None
        self.assertEqual(state.upper, 13.0)
        self.assertEqual(state.lower, 9.0)

    def test_source_boolean_relations_and_cross_exits(self) -> None:
        bullish = _SignalState(100.0, 90.0, 2.0, 3.0, 2.0, 1.0, True, False)
        bearish = _SignalState(100.0, 90.0, 2.0, -3.0, -2.0, -1.0, False, True)
        self.assertTrue(bullish.long_entry)
        self.assertTrue(bullish.close_short)
        self.assertTrue(bearish.short_entry)
        self.assertTrue(bearish.close_long)

    def test_zero_macd_disables_source_boolean_gate(self) -> None:
        state = _SignalState(100.0, 90.0, 2.0, 0.0, -1.0, 1.0, False, False)
        self.assertFalse(state.long_entry)
        self.assertFalse(state.short_entry)


if __name__ == "__main__":
    unittest.main()
