from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timezone
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import dynamic_trend_momentum as strategy_package
from strategies.dynamic_trend_momentum.strategy import _DailyVwap
from strategies.dynamic_trend_momentum.strategy import _WilderRsi
from strategies.dynamic_trend_momentum.strategy import DynamicTrendMomentumConfig
from strategies.dynamic_trend_momentum.strategy import trend_momentum_signal


def signal(
    *,
    previous_macd: float,
    previous_signal: float,
    macd: float,
    macd_signal: float,
    close: float,
    ema: float,
    rsi: float,
    vwap: float,
    position: str,
) -> str | None:
    """Call the signal helper with the source RSI thresholds."""
    return trend_momentum_signal(
        previous_macd,
        previous_signal,
        macd,
        macd_signal,
        close,
        ema,
        rsi,
        vwap,
        70.0,
        30.0,
        position,
    )


class SignalRulesTest(unittest.TestCase):
    def test_bullish_cross_enters_long_only_when_all_filters_pass(self) -> None:
        self.assertEqual(
            signal(
                previous_macd=-1.0,
                previous_signal=-0.5,
                macd=0.2,
                macd_signal=0.1,
                close=110.0,
                ema=100.0,
                rsi=60.0,
                vwap=105.0,
                position="FLAT",
            ),
            "ENTER_LONG",
        )
        self.assertIsNone(
            signal(
                previous_macd=-1.0,
                previous_signal=-0.5,
                macd=0.2,
                macd_signal=0.1,
                close=110.0,
                ema=100.0,
                rsi=70.0,
                vwap=105.0,
                position="FLAT",
            )
        )

    def test_bearish_cross_enters_short_only_when_all_filters_pass(self) -> None:
        self.assertEqual(
            signal(
                previous_macd=1.0,
                previous_signal=0.5,
                macd=-0.2,
                macd_signal=-0.1,
                close=90.0,
                ema=100.0,
                rsi=40.0,
                vwap=95.0,
                position="FLAT",
            ),
            "ENTER_SHORT",
        )
        self.assertIsNone(
            signal(
                previous_macd=1.0,
                previous_signal=0.5,
                macd=-0.2,
                macd_signal=-0.1,
                close=90.0,
                ema=100.0,
                rsi=30.0,
                vwap=95.0,
                position="FLAT",
            )
        )

    def test_opposite_cross_reverses_an_open_position(self) -> None:
        self.assertEqual(
            signal(
                previous_macd=-1.0,
                previous_signal=-0.5,
                macd=0.2,
                macd_signal=0.1,
                close=110.0,
                ema=100.0,
                rsi=60.0,
                vwap=105.0,
                position="SHORT",
            ),
            "ENTER_LONG",
        )

    def test_ema_breach_exits_without_a_macd_cross(self) -> None:
        self.assertEqual(
            signal(
                previous_macd=0.3,
                previous_signal=0.1,
                macd=0.4,
                macd_signal=0.2,
                close=99.0,
                ema=100.0,
                rsi=50.0,
                vwap=100.0,
                position="LONG",
            ),
            "EXIT_LONG",
        )
        self.assertEqual(
            signal(
                previous_macd=-0.3,
                previous_signal=-0.1,
                macd=-0.4,
                macd_signal=-0.2,
                close=101.0,
                ema=100.0,
                rsi=50.0,
                vwap=100.0,
                position="SHORT",
            ),
            "EXIT_SHORT",
        )


class IndicatorSemanticsTest(unittest.TestCase):
    def test_wilder_rsi_initializes_after_the_source_period(self) -> None:
        rsi = _WilderRsi(14)
        for close in range(100, 115):
            rsi.update_raw(float(close))
        self.assertTrue(rsi.initialized)
        self.assertEqual(rsi.value, 100.0)

    def test_vwap_is_close_weighted_and_resets_each_utc_day(self) -> None:
        vwap = _DailyVwap()
        first = int(datetime(2026, 8, 18, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        second = int(datetime(2026, 8, 18, 4, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        next_day = int(datetime(2026, 8, 19, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        vwap.update_raw(100.0, 1.0, first)
        vwap.update_raw(110.0, 3.0, second)
        self.assertEqual(vwap.value, 107.5)
        vwap.update_raw(90.0, 2.0, next_day)
        self.assertEqual(vwap.value, 90.0)


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = DynamicTrendMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
            ema_length=50,
            macd_short=12,
            macd_long=26,
            macd_signal=9,
            rsi_length=14,
            rsi_overbought=70.0,
            rsi_oversold=30.0,
            risk_percentage=1.0,
            trail_offset_ticks=0.5,
            order_quantity=1.0,
            warmup_days=9,
        )
        self.assertEqual(config.ema_length, 50)
        self.assertEqual((config.macd_short, config.macd_long, config.macd_signal), (12, 26, 9))
        self.assertEqual((config.rsi_length, config.rsi_overbought, config.rsi_oversold), (14, 70.0, 30.0))
        self.assertEqual((config.risk_percentage, config.trail_offset_ticks), (1.0, 0.5))

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = DynamicTrendMomentumConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.macd_short, config.macd_long)
        self.assertLess(config.rsi_oversold, config.rsi_overbought)
        self.assertGreaterEqual(config.warmup_days * 6, config.ema_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("dynamic_trend_momentum", strategies_root=Path(__file__).resolve().parents[2])
        self.assertEqual(descriptor.strategy_cls.__name__, "DynamicTrendMomentum")
        self.assertEqual(descriptor.config_cls.__name__, "DynamicTrendMomentumConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["DynamicTrendMomentum", "DynamicTrendMomentumConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "dynamic-trend-momentum")


if __name__ == "__main__":
    unittest.main()
