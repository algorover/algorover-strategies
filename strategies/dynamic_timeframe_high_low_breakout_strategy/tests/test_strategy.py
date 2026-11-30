import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.dynamic_timeframe_high_low_breakout_strategy import (
    DynamicTimeframeHighLowBreakoutStrategy,
    DynamicTimeframeHighLowBreakoutStrategyConfig,
)
from strategies.dynamic_timeframe_high_low_breakout_strategy.strategy import (
    _breakout_signals,
)


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicTimeframeHighLowBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            point_threshold=60,
            warmup_days=1,
        )
        strategy = DynamicTimeframeHighLowBreakoutStrategy(config)
        self.assertEqual(strategy.config.point_threshold, 60)
        self.assertEqual(strategy.config.stop_loss_pct, 10.0)

    def test_signal_direction_and_strict_threshold(self):
        self.assertEqual(_breakout_signals(161.0, 99.0, 100.0, 60.0), (True, False))
        self.assertEqual(_breakout_signals(101.0, 39.0, 100.0, 60.0), (False, True))
        self.assertEqual(_breakout_signals(160.0, 40.0, 100.0, 60.0), (False, False))
        self.assertEqual(_breakout_signals(170.0, 30.0, 100.0, 60.0), (True, True))

    def test_first_bar_only_seeds_previous_close(self):
        config = DynamicTimeframeHighLowBreakoutStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
        )
        strategy = DynamicTimeframeHighLowBreakoutStrategy(config)
        first = strategy._advance(_bar(config.bar_type, 120.0, 80.0, 100.0, 1), trade=True)
        second = strategy._advance(_bar(config.bar_type, 161.0, 90.0, 110.0, 2), trade=True)
        self.assertEqual(first, (False, False))
        self.assertEqual(second, (True, False))

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_config = payload["strategy"]
        config = DynamicTimeframeHighLowBreakoutStrategyConfig.parse(json.dumps(strategy_config))
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.point_threshold, 0)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dynamic_timeframe_high_low_breakout_strategy",
        )
        self.assertIs(
            descriptor.config_cls,
            DynamicTimeframeHighLowBreakoutStrategyConfig,
        )
        self.assertIs(
            descriptor.strategy_cls,
            DynamicTimeframeHighLowBreakoutStrategy,
        )


if __name__ == "__main__":
    unittest.main()
