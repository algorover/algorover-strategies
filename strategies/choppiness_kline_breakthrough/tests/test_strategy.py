import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.choppiness_kline_breakthrough import (
    ChoppinessKlineBreakthrough,
    ChoppinessKlineBreakthroughConfig,
)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _bar(
    index: int,
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    volume: float,
) -> Bar:
    ts = (index + 1) * 7_200_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_price:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


def _strategy(**overrides) -> ChoppinessKlineBreakthrough:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BAR_TYPE,
    }
    values.update(overrides)
    return ChoppinessKlineBreakthrough(ChoppinessKlineBreakthroughConfig(**values))


class ChoppinessKlineBreakthroughTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = ChoppinessKlineBreakthroughConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            market_session="0915-1455",
            long_take_profit_pct=5.0,
            short_take_profit_pct=5.0,
            long_stop_loss_pct=5.0,
            short_stop_loss_pct=5.0,
            trend_factor=50.0,
            oversold=25.0,
            overbought=75.0,
            length=14,
        )
        self.assertEqual(config.market_session, "0915-1455")
        self.assertEqual(config.length, 14)
        self.assertEqual(config.long_take_profit_pct, 5.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = ChoppinessKlineBreakthroughConfig(**values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_discovery_resolves_exact_exports(self):
        descriptor = resolve_strategy("choppiness_kline_breakthrough", strategies_root=Path(__file__).parents[2])
        self.assertIs(descriptor.strategy_cls, ChoppinessKlineBreakthrough)
        self.assertIs(descriptor.config_cls, ChoppinessKlineBreakthroughConfig)

    def test_bearish_low_flow_bar_preserves_long_direction(self):
        strategy = _strategy(length=3, trend_factor=100.0)
        bars = [
            _bar(0, open_price=100, high=101, low=99, close=100, volume=10),
            _bar(1, open_price=95, high=96, low=93, close=94, volume=11),
            _bar(2, open_price=90, high=91, low=87, close=88, volume=12),
        ]
        signals = [strategy._advance(bar) for bar in bars]
        self.assertEqual(signals[-1], (True, False))

    def test_bullish_high_flow_bar_preserves_short_direction(self):
        strategy = _strategy(length=3, trend_factor=100.0)
        bars = [
            _bar(0, open_price=100, high=101, low=99, close=100, volume=10),
            _bar(1, open_price=104, high=107, low=103, close=106, volume=11),
            _bar(2, open_price=109, high=112, low=108, close=111, volume=12),
        ]
        signals = [strategy._advance(bar) for bar in bars]
        self.assertEqual(signals[-1], (False, True))

    def test_session_uses_two_hour_bar_open_in_utc(self):
        strategy = _strategy()
        event_ns = int(datetime(2026, 8, 18, 12, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        self.assertTrue(strategy._in_session(event_ns))
        outside_ns = int(datetime(2026, 8, 18, 10, 0, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
        self.assertFalse(strategy._in_session(outside_ns))

    def test_percent_brackets_are_side_specific(self):
        strategy = _strategy(
            long_take_profit_pct=4.0,
            long_stop_loss_pct=2.0,
            short_take_profit_pct=3.0,
            short_stop_loss_pct=1.0,
        )
        strategy._set_bracket(100.0, is_long=True)
        self.assertEqual((strategy._stop_price, strategy._take_profit_price), (98.0, 104.0))
        strategy._set_bracket(100.0, is_long=False)
        self.assertEqual((strategy._stop_price, strategy._take_profit_price), (101.0, 97.0))


if __name__ == "__main__":
    unittest.main()
