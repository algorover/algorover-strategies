import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.cci_dual_timeframe_trend_following import (
    CciDualTimeframeTrendFollowing,
    CciDualTimeframeTrendFollowingConfig,
)
from strategies.cci_dual_timeframe_trend_following.strategy import _CciDualSignals


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = CciDualTimeframeTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            short_length=14,
            long_length=56,
            falling_length=2,
            wt_length=10,
            turn_length=9,
            standard_length=26,
        )
        strategy = CciDualTimeframeTrendFollowing(config)
        self.assertEqual(strategy.config.short_length, 14)
        self.assertEqual(strategy.config.long_length, 56)
        self.assertEqual(strategy.config.falling_length, 2)
        self.assertEqual(strategy.config.wt_length, 10)
        self.assertEqual(strategy.config.turn_length, 9)
        self.assertEqual(strategy.config.standard_length, 26)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        config = CciDualTimeframeTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(values.pop("instrument_id")),
            bar_type=BarType.from_str(values.pop("bar_type")),
            **values,
        )
        self.assertLess(config.short_length, config.long_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.long_length)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_long_entry_requires_upward_long_cci_change(self):
        signals = _CciDualSignals(2, 3, 2, 2, 2, 2)
        emitted = [
            signals.update(close, long_losing=False, short_losing=False)
            for close in [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0]
        ]
        self.assertTrue(any(signal.enter_long for signal in emitted))
        self.assertFalse(any(signal.enter_short for signal in emitted))

    def test_short_entry_requires_falling_short_cci(self):
        signals = _CciDualSignals(3, 5, 2, 2, 2, 2)
        emitted = [
            signals.update(close, long_losing=False, short_losing=False)
            for close in [11.0, 5.0, 13.0, 2.0, 3.0, 18.0, 4.0, 12.0, 19.0, 2.0]
        ]
        self.assertTrue(any(signal.enter_short for signal in emitted))

    def test_primary_exits_do_not_require_an_open_loss(self):
        long_signals = _CciDualSignals(2, 3, 1, 2, 2, 2)
        long_exit = None
        for close in [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0]:
            long_exit = long_signals.update(close, long_losing=False, short_losing=False)
        self.assertIsNotNone(long_exit)
        self.assertTrue(long_exit.close_long)


if __name__ == "__main__":
    unittest.main()
