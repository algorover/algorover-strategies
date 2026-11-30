import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_moving_average_tracking import (
    DynamicMovingAverageTracking,
    DynamicMovingAverageTrackingConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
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


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DynamicMovingAverageTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            period=3,
            active_start="2018-01-01T00:00:00+00:00",
            active_end="2041-12-31T00:00:00+00:00",
        )
        strategy = DynamicMovingAverageTracking(config)
        self.assertEqual(strategy.config.period, 3)

    def test_signal_preserves_long_entry_and_exit_direction(self) -> None:
        self.assertEqual(
            DynamicMovingAverageTracking._signal(95.0, 105.0, 100.0),
            (True, False),
        )
        self.assertEqual(
            DynamicMovingAverageTracking._signal(110.0, 105.0, 100.0),
            (False, True),
        )

    def test_ema_uses_current_high_and_low(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = DynamicMovingAverageTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            period=3,
            active_start="1970-01-01T00:00:00+00:00",
            active_end="2041-12-31T00:00:00+00:00",
        )
        strategy = DynamicMovingAverageTracking(config)
        bars = [
            _bar(bar_type, 110.0, 100.0, 105.0, 1),
            _bar(bar_type, 108.0, 98.0, 103.0, 2),
            _bar(bar_type, 106.0, 94.0, 95.0, 3),
        ]
        self.assertIsNone(strategy._advance(bars[0], trade=True))
        self.assertIsNone(strategy._advance(bars[1], trade=True))
        self.assertEqual(strategy._advance(bars[2], trade=True), (True, False))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = DynamicMovingAverageTrackingConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            period=strategy_data["period"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            warmup_days=strategy_data["warmup_days"],
            active_start=strategy_data["active_start"],
            active_end=strategy_data["active_end"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, config.period)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "dynamic_moving_average_tracking", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DynamicMovingAverageTracking)
        self.assertIs(descriptor.config_cls, DynamicMovingAverageTrackingConfig)


if __name__ == "__main__":
    unittest.main()
