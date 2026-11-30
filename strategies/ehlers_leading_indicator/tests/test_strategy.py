import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

import strategies.ehlers_leading_indicator as package
from strategies.ehlers_leading_indicator import (
    EhlersLeadingIndicator,
    EhlersLeadingIndicatorConfig,
)
from strategies.ehlers_leading_indicator.strategy import _CompletedDailyHl2, signal_direction


def _bar(bar_type: BarType, high: float, low: float, hour: int) -> Bar:
    ts = hour * 3_600_000_000_000
    mid = (high + low) / 2.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{mid:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{mid:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = EhlersLeadingIndicatorConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=7,
            reverse=False,
        )
        strategy = EhlersLeadingIndicator(config)
        self.assertEqual(strategy.config.length, 7)
        self.assertFalse(strategy.config.reverse)

    def test_signal_direction_preserves_sign_and_reverse(self) -> None:
        self.assertEqual(signal_direction(0.25, 0, False), 1)
        self.assertEqual(signal_direction(-0.25, 1, False), -1)
        self.assertEqual(signal_direction(0.0, -1, False), -1)
        self.assertEqual(signal_direction(0.25, 0, True), -1)

    def test_daily_hl2_is_completed_then_carried(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        feed = _CompletedDailyHl2()
        self.assertIsNone(feed.update(_bar(bar_type, 110.0, 90.0, 1)))
        self.assertIsNone(feed.update(_bar(bar_type, 120.0, 80.0, 23)))
        self.assertEqual(feed.update(_bar(bar_type, 210.0, 190.0, 24)), 100.0)
        self.assertEqual(feed.update(_bar(bar_type, 220.0, 180.0, 25)), 100.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = EhlersLeadingIndicatorConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            length=strategy_data["length"],
            reverse=strategy_data["reverse"],
            order_fraction=strategy_data["order_fraction"],
            initial_capital=strategy_data["initial_capital"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_and_discovery(self) -> None:
        self.assertEqual(
            package.__all__,
            ["EhlersLeadingIndicator", "EhlersLeadingIndicatorConfig"],
        )
        descriptor = resolve_strategy(
            "ehlers_leading_indicator", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, EhlersLeadingIndicator)
        self.assertIs(descriptor.config_cls, EhlersLeadingIndicatorConfig)


if __name__ == "__main__":
    unittest.main()
