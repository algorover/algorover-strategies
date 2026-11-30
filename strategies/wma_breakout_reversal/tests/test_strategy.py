import json
import unittest
from datetime import datetime, time, timezone
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.wma_breakout_reversal import (
    WmaBreakoutReversal,
    WmaBreakoutReversalConfig,
)
from strategies.wma_breakout_reversal.strategy import (
    breakout_signals,
    session_contains,
    weighted_moving_average,
)


class WmaBreakoutReversalTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = WmaBreakoutReversalConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            wma_length=20,
            price_drop=0.003,
            price_climb=0.003,
            trailing_stop=True,
            stop_ticks=10,
            profit_ticks=5,
            limit_time_of_day=True,
            order_quantity=1.0,
        )
        strategy = WmaBreakoutReversal(config)
        self.assertEqual(strategy.config.wma_length, 20)
        self.assertTrue(strategy.config.trailing_stop)

    def test_weighted_average_and_signal_direction(self) -> None:
        average = weighted_moving_average([1.0, 2.0, 3.0])
        self.assertAlmostEqual(average, 14.0 / 6.0)
        self.assertEqual(
            breakout_signals(
                low=2.0,
                high=2.7,
                average=average,
                price_drop=0.003,
                price_climb=0.003,
            ),
            (True, True),
        )
        self.assertEqual(
            breakout_signals(
                low=average,
                high=average,
                average=average,
                price_drop=0.003,
                price_climb=0.003,
            ),
            (False, False),
        )

    def test_overnight_exchange_session(self) -> None:
        self.assertTrue(
            session_contains(
                datetime(2026, 1, 2, 22, 0, tzinfo=timezone.utc),
                start=time(16, 0),
                end=time(5, 0),
                timezone_name="UTC",
            ),
        )
        self.assertFalse(
            session_contains(
                datetime(2026, 1, 2, 13, 0, tzinfo=timezone.utc),
                start=time(16, 0),
                end=time(5, 0),
                timezone_name="UTC",
            ),
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = WmaBreakoutReversalConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.wma_length)

    def test_discovery_resolves_exact_package_exports(self) -> None:
        descriptor = resolve_strategy("wma_breakout_reversal", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, WmaBreakoutReversal)
        self.assertIs(descriptor.config_cls, WmaBreakoutReversalConfig)


if __name__ == "__main__":
    unittest.main()
