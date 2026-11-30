from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.keltner_border_bounce as package
from strategies.keltner_border_bounce.strategy import ChannelPoint
from strategies.keltner_border_bounce.strategy import KeltnerBorderBounce
from strategies.keltner_border_bounce.strategy import KeltnerBorderBounceConfig
from strategies.keltner_border_bounce.strategy import keltner_signals


class KeltnerBorderBounceTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self):
        config = KeltnerBorderBounceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            keltner_length=20,
            keltner_deviation=2.0,
            close_on_ema_touch=False,
        )
        strategy = KeltnerBorderBounce(config)

        self.assertEqual(config.keltner_length, 20)
        self.assertEqual(config.keltner_deviation, 2.0)
        self.assertFalse(config.close_on_ema_touch)
        self.assertEqual(repr(strategy.atr), "AverageTrueRange(20, WILDER, True, 0.0)")

    def test_border_crossovers_preserve_source_direction(self):
        previous = ChannelPoint(price=80.0, center=100.0, top=110.0, bottom=90.0)
        long_signals = keltner_signals(
            current=ChannelPoint(price=92.0, center=100.0, top=110.0, bottom=90.0),
            previous=previous,
            close_on_center_touch=False,
        )
        short_signals = keltner_signals(
            current=ChannelPoint(price=108.0, center=100.0, top=110.0, bottom=90.0),
            previous=ChannelPoint(price=120.0, center=100.0, top=110.0, bottom=90.0),
            close_on_center_touch=False,
        )

        self.assertTrue(long_signals.enter_long)
        self.assertFalse(long_signals.enter_short)
        self.assertTrue(short_signals.enter_short)
        self.assertFalse(short_signals.enter_long)

    def test_optional_center_crossings_close_matching_side(self):
        long_exit = keltner_signals(
            current=ChannelPoint(price=101.0, center=100.0, top=120.0, bottom=80.0),
            previous=ChannelPoint(price=99.0, center=100.0, top=120.0, bottom=80.0),
            close_on_center_touch=True,
        )
        short_exit = keltner_signals(
            current=ChannelPoint(price=99.0, center=100.0, top=120.0, bottom=80.0),
            previous=ChannelPoint(price=101.0, center=100.0, top=120.0, bottom=80.0),
            close_on_center_touch=True,
        )

        self.assertTrue(long_exit.close_long)
        self.assertFalse(long_exit.close_short)
        self.assertTrue(short_exit.close_short)
        self.assertFalse(short_exit.close_long)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = KeltnerBorderBounceConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            keltner_length=strategy_data["keltner_length"],
            keltner_deviation=strategy_data["keltner_deviation"],
            close_on_ema_touch=strategy_data["close_on_ema_touch"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            warmup_days=strategy_data["warmup_days"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.keltner_length)
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [KeltnerBorderBounceConfig])
        self.assertEqual(strategies, [KeltnerBorderBounce])


if __name__ == "__main__":
    unittest.main()
