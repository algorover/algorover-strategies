import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.daily_open_ema_trail_flip import DailyOpenEmaTrailFlip, DailyOpenEmaTrailFlipConfig
from strategies.daily_open_ema_trail_flip.strategy import _price_value


def _hour_bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_price_value_accepts_runtime_float(self) -> None:
        self.assertEqual(_price_value(1691.05), 1691.05)

    def test_default_daily_market_matches_strategy_instrument(self) -> None:
        preset = json.loads(
            (Path(__file__).parents[1] / "configs/default.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            preset["strategy"]["daily_bar_type"].split("-1-DAY", 1)[0],
            preset["strategy"]["instrument_id"],
        )

    def test_config_constructs(self) -> None:
        config = DailyOpenEmaTrailFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            daily_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = DailyOpenEmaTrailFlip(config)
        self.assertEqual(strategy.config.ema_fast, 38)

    def test_advance_runs_without_exception(self) -> None:
        strategy = DailyOpenEmaTrailFlip(
            DailyOpenEmaTrailFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                daily_bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                ema_fast=5,
                ema_slow=8,
            )
        )
        strategy._prev_daily_open = 99.0
        strategy._prev_daily_close = 101.0
        price = 100.0
        for i in range(20):
            price += 0.4
            strategy._advance(
                _hour_bar(price - 0.2, price + 0.5, price - 0.5, price, i * 3_600_000_000_000),
                trade=False,
            )


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace, MethodType
from unittest.mock import Mock
import pytest


@pytest.mark.parametrize('long', [True, False])
@pytest.mark.parametrize('timeout', [True, False])
def test_trail_or_unarmed_timeout_closes_without_reentry(long, timeout):
    scalar = lambda v: SimpleNamespace(as_double=lambda: v)
    strategy = SimpleNamespace(instrument=object(), signal_bar_type='hour', daily_bar_type='day',
        id='strategy', config=SimpleNamespace(instrument_id='id', allow_long=True, allow_short=True,
            max_hold_bars=168, trail_activation_pct=.1, trail_offset_pct=.01),
        portfolio=SimpleNamespace(is_net_long=lambda _: long, is_net_short=lambda _: not long),
        cache=SimpleNamespace(positions_open=lambda **_: [SimpleNamespace(avg_px_open=100)]),
        _held_bars=167 if timeout else 0, _exit_pending=False, _trail_stop=0, _trail_armed=False,
        _advance=Mock(return_value=(False, False)), _has_pending=lambda: True,
        cancel_all_orders=Mock(), close_all_positions=Mock(), _enter=Mock())
    strategy._update_trail = MethodType(DailyOpenEmaTrailFlip._update_trail, strategy)
    high, low = ((99, 98) if long else (102, 101)) if timeout else (102, 98)
    bar = SimpleNamespace(bar_type='hour', close=scalar((high+low)/2), high=scalar(high), low=scalar(low))
    DailyOpenEmaTrailFlip.on_bar(strategy, bar)
    assert strategy._exit_pending
    assert strategy._trail_armed is (not timeout)
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.close_all_positions.assert_called_once_with('id', reduce_only=True)
    strategy._enter.assert_not_called()
