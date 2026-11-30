import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.buy_monday_exit_tuesday import BuyMondayExitTuesday
from strategies.buy_monday_exit_tuesday import BuyMondayExitTuesdayConfig
from strategies.buy_monday_exit_tuesday.strategy import bracket_prices, weekday_signals


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _timestamp(year: int, month: int, day: int, hour: int = 0) -> int:
    return int(datetime(year, month, day, hour, tzinfo=timezone.utc).timestamp() * 1_000_000_000)


class BuyMondayExitTuesdayTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = BuyMondayExitTuesdayConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            stop_loss_pct=4.0,
            take_profit_pct=3.0,
        )
        strategy = BuyMondayExitTuesday(config)
        self.assertEqual(float(strategy.config.stop_loss_pct), 4.0)
        self.assertEqual(float(strategy.config.take_profit_pct), 3.0)

    def test_weekday_signals_match_source_direction(self) -> None:
        self.assertEqual(weekday_signals(_timestamp(2026, 8, 17)), (True, False))
        self.assertEqual(weekday_signals(_timestamp(2026, 8, 18)), (False, True))
        self.assertEqual(weekday_signals(_timestamp(2026, 8, 19)), (False, False))

    def test_bracket_prices_use_percentage_points(self) -> None:
        self.assertEqual(bracket_prices(100.0, 4.0, 3.0), (96.0, 103.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_payload = payload["strategy"]
        config = BuyMondayExitTuesdayConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            stop_loss_pct=strategy_payload["stop_loss_pct"],
            take_profit_pct=strategy_payload["take_profit_pct"],
            order_fraction=strategy_payload["order_fraction"],
            warmup_days=strategy_payload["warmup_days"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(float(config.stop_loss_pct), 0.0)
        self.assertGreater(float(config.take_profit_pct), 0.0)

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("buy_monday_exit_tuesday", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.strategy_cls, BuyMondayExitTuesday)
        self.assertIs(descriptor.config_cls, BuyMondayExitTuesdayConfig)


if __name__ == "__main__":
    unittest.main()
