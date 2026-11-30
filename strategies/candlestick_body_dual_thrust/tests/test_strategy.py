import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.candlestick_body_dual_thrust import CandlestickBodyDualThrust
from strategies.candlestick_body_dual_thrust import CandlestickBodyDualThrustConfig
from strategies.candlestick_body_dual_thrust.strategy import body_signals, ema_next


class CandlestickBodyDualThrustTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = CandlestickBodyDualThrustConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            body_avg_period=30,
            allow_long=True,
            allow_short=True,
            use_body=True,
            order_fraction=1.0,
            warmup_days=2,
        )
        strategy = CandlestickBodyDualThrust(config)
        self.assertEqual(strategy.config.body_avg_period, 30)
        self.assertEqual(strategy.config.order_fraction, 1.0)

    def test_ema_uses_recursive_source_semantics(self):
        value = ema_next(None, 10.0, 30)
        self.assertEqual(value, 10.0)
        self.assertAlmostEqual(ema_next(value, 20.0, 30), 10.0 + 20.0 / 31.0)

    def test_large_bearish_body_enters_long(self):
        signals = body_signals(
            open_price=110.0,
            close_price=100.0,
            average_body=5.0,
            use_body=True,
        )
        self.assertEqual(signals, (True, False, False))

    def test_large_bullish_body_enters_short(self):
        signals = body_signals(
            open_price=100.0,
            close_price=110.0,
            average_body=5.0,
            use_body=True,
        )
        self.assertEqual(signals, (False, True, False))

    def test_body_filter_can_be_disabled(self):
        signals = body_signals(
            open_price=100.0,
            close_price=100.1,
            average_body=5.0,
            use_body=False,
        )
        self.assertTrue(signals.enter_short)

    def test_profitable_opposite_color_exits(self):
        long_exit = body_signals(
            open_price=104.0,
            close_price=106.0,
            average_body=5.0,
            use_body=True,
            position_side=1,
            average_entry=100.0,
        )
        short_exit = body_signals(
            open_price=96.0,
            close_price=94.0,
            average_body=5.0,
            use_body=True,
            position_side=-1,
            average_entry=100.0,
        )
        self.assertTrue(long_exit.exit_position)
        self.assertTrue(short_exit.exit_position)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = CandlestickBodyDualThrustConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            body_avg_period=strategy_data["body_avg_period"],
            allow_long=strategy_data["allow_long"],
            allow_short=strategy_data["allow_short"],
            use_body=strategy_data["use_body"],
            order_fraction=strategy_data["order_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(str(config.instrument_id), payload["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), payload["backtest"]["markets"][0]["bar_type"])

    def test_local_discovery(self):
        descriptor = resolve_strategy("candlestick_body_dual_thrust", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, CandlestickBodyDualThrust)
        self.assertIs(descriptor.config_cls, CandlestickBodyDualThrustConfig)


if __name__ == "__main__":
    unittest.main()
