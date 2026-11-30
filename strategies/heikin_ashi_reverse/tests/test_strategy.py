import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.heikin_ashi_reverse import HeikinAshiReverse, HeikinAshiReverseConfig
from strategies.heikin_ashi_reverse.strategy import HeikinAshiCalculator


class PackageTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = HeikinAshiReverseConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            use_ha_candles=True,
            warmup_days=2,
        )
        strategy = HeikinAshiReverse(config)
        self.assertTrue(strategy.config.use_ha_candles)
        self.assertEqual(strategy.config.order_fraction, 0.0007513)

    def test_double_heikin_ashi_color_changes(self):
        calculator = HeikinAshiCalculator(use_ha_candles=True)
        first = calculator.update(10.0, 12.0, 9.0, 11.0)
        second = calculator.update(11.0, 14.0, 10.0, 13.0)
        third = calculator.update(13.0, 13.0, 8.0, 9.0)

        self.assertFalse(first.turn_green)
        self.assertFalse(first.turn_red)
        self.assertTrue(second.turn_green)
        self.assertFalse(second.turn_red)
        self.assertFalse(third.turn_green)
        self.assertTrue(third.turn_red)

    def test_raw_source_mode_still_applies_final_heikin_ashi_layer(self):
        calculator = HeikinAshiCalculator(use_ha_candles=False)
        first = calculator.update(10.0, 12.0, 9.0, 11.0)
        second = calculator.update(11.0, 14.0, 10.0, 13.0)

        self.assertEqual(first.open, 10.5)
        self.assertEqual(first.close, 10.5)
        self.assertTrue(second.turn_green)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = HeikinAshiReverseConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            use_ha_candles=strategy_payload["use_ha_candles"],
            order_fraction=strategy_payload["order_fraction"],
            max_total_exposure_fraction=strategy_payload["max_total_exposure_fraction"],
            warmup_days=strategy_payload["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "heikin_ashi_reverse", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, HeikinAshiReverseConfig)
        self.assertIs(descriptor.strategy_cls, HeikinAshiReverse)


if __name__ == "__main__":
    unittest.main()
