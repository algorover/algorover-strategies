import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.heikin_ashi_candle_long import (
    HeikinAshiCandleLong,
    HeikinAshiCandleLongConfig,
)
from strategies.heikin_ashi_candle_long.strategy import (
    is_long_signal,
    protective_exit_reason,
)


def _hour_bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        open=Price.from_str(str(open_)),
        high=Price.from_str(str(high)),
        low=Price.from_str(str(low)),
        close=Price.from_str(str(close)),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = HeikinAshiCandleLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            validation_period=3,
            take_profit_pct=1.0,
            stop_loss_pct=25.0,
            trailing_stop_pct=0.2,
            warmup_days=1,
        )
        strategy = HeikinAshiCandleLong(config)
        self.assertEqual(config.validation_period, 3)
        self.assertEqual(config.order_fraction, 0.00061146)
        self.assertEqual(config.take_profit_pct, 1.0)
        self.assertEqual(config.stop_loss_pct, 25.0)
        self.assertEqual(config.trailing_stop_pct, 0.2)
        self.assertIsInstance(strategy, HeikinAshiCandleLong)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = HeikinAshiCandleLongConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            validation_period=values["validation_period"],
            order_fraction=values["order_fraction"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
            take_profit_pct=values["take_profit_pct"],
            stop_loss_pct=values["stop_loss_pct"],
            trailing_stop_pct=values["trailing_stop_pct"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.validation_period, 0)
        self.assertGreater(config.warmup_days * 24, config.validation_period)

    def test_signal_requires_red_then_exact_green_run(self):
        self.assertFalse(is_long_signal([False, True, True], 3))
        self.assertTrue(is_long_signal([False, True, True, True], 3))
        self.assertFalse(is_long_signal([True, True, True, True], 3))

    def test_heikin_ashi_signal_path(self):
        config = HeikinAshiCandleLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = HeikinAshiCandleLong(config)
        bars = [
            _hour_bar(10, 11, 7, 8, 1),
            _hour_bar(8, 12, 8, 12, 2),
            _hour_bar(10, 14, 10, 14, 3),
            _hour_bar(12, 16, 12, 16, 4),
        ]
        signals = [strategy._advance(bar) for bar in bars]
        self.assertEqual(signals, [False, False, False, True])

    def test_protective_exit_prefers_stop_when_bar_crosses_both(self):
        reason = protective_exit_reason(
            bar_high=102.0,
            bar_low=74.0,
            take_profit_price=101.0,
            stop_price=75.0,
        )
        self.assertEqual(reason, "stop")

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "heikin_ashi_candle_long", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, HeikinAshiCandleLong)
        self.assertIs(descriptor.config_cls, HeikinAshiCandleLongConfig)


if __name__ == "__main__":
    unittest.main()
