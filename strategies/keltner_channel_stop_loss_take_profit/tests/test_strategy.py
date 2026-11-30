import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.keltner_channel_stop_loss_take_profit import KeltnerChannelStopLossTakeProfit
from strategies.keltner_channel_stop_loss_take_profit import KeltnerChannelStopLossTakeProfitConfig
from strategies.keltner_channel_stop_loss_take_profit.strategy import _crossed_above
from strategies.keltner_channel_stop_loss_take_profit.strategy import _crossed_below


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = KeltnerChannelStopLossTakeProfitConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            channel_length=9,
            multiplier=1.0,
            source="close",
            use_ema=True,
            bands_style="average_true_range",
            atr_length=18,
            stop_loss_pct=22.0,
            take_profit_pct=21.0,
        )
        strategy = KeltnerChannelStopLossTakeProfit(config)
        self.assertEqual(strategy.config.channel_length, 9)
        self.assertEqual(strategy.config.atr_length, 18)

    def test_cross_helpers_preserve_signal_direction(self):
        self.assertTrue(_crossed_above(99.0, 102.0, 100.0, 101.0))
        self.assertFalse(_crossed_above(101.0, 102.0, 100.0, 101.0))
        self.assertTrue(_crossed_below(101.0, 98.0, 100.0, 99.0))
        self.assertFalse(_crossed_below(99.0, 98.0, 100.0, 99.0))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = KeltnerChannelStopLossTakeProfitConfig(
            instrument_id=InstrumentId.from_str(strategy_payload.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_payload.pop("bar_type")),
            **strategy_payload,
        )
        self.assertGreater(config.channel_length, 0)
        self.assertGreater(config.atr_length, 0)
        self.assertGreaterEqual(config.stop_loss_pct, 0)
        self.assertGreaterEqual(config.take_profit_pct, 0)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_local_discovery(self):
        resolved = resolve_strategy("keltner_channel_stop_loss_take_profit", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIsNotNone(resolved)


if __name__ == "__main__":
    unittest.main()
