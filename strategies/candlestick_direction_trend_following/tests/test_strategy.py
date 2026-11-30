import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.candlestick_direction_trend_following import (
    CandlestickDirectionTrendFollowing,
    CandlestickDirectionTrendFollowingConfig,
)
from strategies.candlestick_direction_trend_following.strategy import (
    _WilderAtr,
    _entry_direction,
    _pine_exit_prices,
)


class CandlestickDirectionTrendFollowingTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = CandlestickDirectionTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            start_hour=9,
            activate_long=True,
            activate_short=True,
            take_profit_ratio=1.5,
            atr_length=14,
        )
        self.assertEqual(config.start_hour, 9)
        self.assertEqual(config.take_profit_ratio, 1.5)
        self.assertEqual(config.atr_length, 14)

    def test_entry_direction_preserves_candle_and_hour_rules(self) -> None:
        self.assertEqual(_entry_direction(100.0, 101.0, 9, 9, True, True), 1)
        self.assertEqual(_entry_direction(101.0, 100.0, 9, 9, True, True), -1)
        self.assertEqual(_entry_direction(100.0, 101.0, 8, 9, True, True), 0)
        self.assertEqual(_entry_direction(100.0, 100.0, 12, 9, True, True), 0)
        self.assertEqual(_entry_direction(100.0, 101.0, 12, 9, False, True), 0)

    def test_wilder_atr_seeds_and_smooths(self) -> None:
        atr = _WilderAtr(3)
        self.assertIsNone(atr.update(11.0, 9.0, 10.0))
        self.assertIsNone(atr.update(13.0, 10.0, 12.0))
        self.assertAlmostEqual(atr.update(14.0, 11.0, 13.0), 8.0 / 3.0)
        self.assertAlmostEqual(atr.update(15.0, 12.0, 14.0), 25.0 / 9.0)

    def test_pine_exit_arguments_remain_tick_distances(self) -> None:
        stop, target = _pine_exit_prices(100.0, 105.0, 5.0, 1.5, 0.1, True)
        self.assertAlmostEqual(stop, 90.0)
        self.assertAlmostEqual(target, 111.25)
        stop, target = _pine_exit_prices(100.0, 105.0, 5.0, 1.5, 0.1, False)
        self.assertAlmostEqual(stop, 110.0)
        self.assertAlmostEqual(target, 88.75)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = CandlestickDirectionTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            start_hour=values["start_hour"],
            activate_long=values["activate_long"],
            activate_short=values["activate_short"],
            take_profit_ratio=values["take_profit_ratio"],
            atr_length=values["atr_length"],
            order_fraction=values["order_fraction"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24, config.atr_length)
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            values["bar_type"],
        )

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "candlestick_direction_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, CandlestickDirectionTrendFollowing)
        self.assertIs(descriptor.config_cls, CandlestickDirectionTrendFollowingConfig)

    def test_marketplace_version_and_slug(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["slug"], "candlestick-direction-trend-following")


if __name__ == "__main__":
    unittest.main()
