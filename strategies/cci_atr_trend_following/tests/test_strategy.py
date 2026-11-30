import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.cci_atr_trend_following import (
    CciAtrTrendFollowing,
    CciAtrTrendFollowingConfig,
)
from strategies.cci_atr_trend_following.strategy import _CciAtrLine, _ThreeHourSignals


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = CciAtrTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            take_profit_pct=1.4,
            stop_loss_pct=0.7,
            cci_period=10,
            atr_period=2,
            atr_multiplier=1.0,
        )
        strategy = CciAtrTrendFollowing(config)
        self.assertEqual(strategy.config.cci_period, 10)
        self.assertEqual(strategy.config.atr_period, 2)
        self.assertEqual(strategy.config.take_profit_pct, 1.4)
        self.assertEqual(strategy.config.stop_loss_pct, 0.7)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = CciAtrTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        self.assertGreater(config.warmup_days * 24, config.cci_period * 3)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_wma_true_range_and_ratchet_produce_direction(self):
        line = _CciAtrLine(cci_period=3, atr_period=2, multiplier=1.0)
        swaps = [
            line.update(11.0, 9.0, 10.0),
            line.update(12.0, 10.0, 11.0),
            line.update(14.0, 12.0, 13.0),
            line.update(16.0, 14.0, 15.0),
        ]
        self.assertEqual(swaps[-1], 1)

    def test_three_hour_signal_only_emits_on_complete_chart_bar(self):
        signals = _ThreeHourSignals(cci_period=2, atr_period=1, multiplier=1.0)
        self.assertIsNone(signals.update(10.0, 11.0, 9.0, 10.0))
        self.assertIsNone(signals.update(10.0, 12.0, 9.0, 11.0))
        signals.update(11.0, 13.0, 10.0, 12.0)
        self.assertIsNone(signals.update(12.0, 13.0, 10.0, 11.0))
        self.assertIsNone(signals.update(11.0, 12.0, 9.0, 10.0))
        self.assertIsNone(signals.update(10.0, 11.0, 8.0, 9.0))
        self.assertIsNone(signals.update(9.0, 12.0, 8.0, 11.0))
        self.assertIsNone(signals.update(11.0, 14.0, 10.0, 13.0))
        signal = signals.update(13.0, 16.0, 12.0, 15.0)
        self.assertIsNotNone(signal)

    def test_percentage_exit_thresholds_match_source_direction(self):
        config = CciAtrTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            take_profit_pct=1.4,
            stop_loss_pct=0.7,
        )
        strategy = CciAtrTrendFollowing(config)
        strategy._entry_price = 100.0
        self.assertTrue(
            strategy._exit_reached(
                _bar(100.0, 101.4, 99.5, 101.0, 1), is_long=True, is_short=False
            )
        )
        self.assertTrue(
            strategy._exit_reached(
                _bar(100.0, 100.5, 98.6, 99.0, 2), is_long=False, is_short=True
            )
        )


if __name__ == "__main__":
    unittest.main()
