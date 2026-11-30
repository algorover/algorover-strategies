import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_macd_trend_following import (
    DualMovingAverageMacdTrendFollowing,
    DualMovingAverageMacdTrendFollowingConfig,
)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualMovingAverageMacdTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            stop_loss_pips=5.0,
            take_profit_pips=10.0,
            use_fixed_take_profit=True,
            fast_ma_period=50,
            slow_ma_period=200,
            macd_fast_length=12,
            macd_slow_length=26,
            macd_signal_length=9,
            min_bars_between_trades=5,
            trend_strength_period=10,
            min_trend_strength=0.4,
            macd_threshold=0.00005,
            leverage=2.0,
            order_fraction=1.0,
        )
        strategy = DualMovingAverageMacdTrendFollowing(config)
        self.assertEqual(strategy.config.stop_loss_pips, 5.0)
        self.assertEqual(strategy.config.take_profit_pips, 10.0)
        self.assertEqual(strategy.config.fast_ma_period, 50)
        self.assertEqual(strategy.config.slow_ma_period, 200)
        self.assertEqual(strategy.config.macd_fast_length, 12)
        self.assertEqual(strategy.config.macd_slow_length, 26)
        self.assertEqual(strategy.config.macd_signal_length, 9)
        self.assertEqual(strategy.config.min_bars_between_trades, 5)
        self.assertEqual(strategy.config.trend_strength_period, 10)
        self.assertEqual(strategy.config.min_trend_strength, 0.4)
        self.assertEqual(strategy.config.macd_threshold, 0.00005)
        self.assertEqual(strategy.config.leverage * strategy.config.order_fraction, 2.0)

    def test_crossover_helpers_preserve_threshold_direction(self) -> None:
        config = DualMovingAverageMacdTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = DualMovingAverageMacdTrendFollowing(config)
        strategy._previous_macd = -0.2
        strategy._previous_signal = -0.1
        self.assertTrue(strategy._crossed_up(0.2, 0.1))
        self.assertFalse(strategy._crossed_down(0.2, 0.1))
        strategy._previous_macd = 0.2
        strategy._previous_signal = 0.1
        self.assertTrue(strategy._crossed_down(-0.2, -0.1))
        self.assertFalse(strategy._crossed_up(-0.2, -0.1))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualMovingAverageMacdTrendFollowingConfig(**strategy_data)
        self.assertEqual(config.instrument_id, strategy_data["instrument_id"])
        self.assertEqual(config.bar_type, strategy_data["bar_type"])
        self.assertLess(config.fast_ma_period, config.slow_ma_period)
        self.assertLess(config.macd_fast_length, config.macd_slow_length)
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_ma_period)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "dual_moving_average_macd_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAverageMacdTrendFollowing)
        self.assertIs(descriptor.config_cls, DualMovingAverageMacdTrendFollowingConfig)


# --- Restart protection ------------------------------------------------------------

from types import MethodType, SimpleNamespace  # noqa: E402

import pytest  # noqa: E402

from nautilus_trader.model.enums import OrderSide, OrderType  # noqa: E402

INSTRUMENT = "BTCUSDT-PERP.BINANCE"
CLS = DualMovingAverageMacdTrendFollowing


def _restart_stub(*, long=True, orders=(), inflight=False, positions=None):
    calls = []
    position = SimpleNamespace(avg_px_open=100.0, is_long=long, quantity=3.0)
    stub = SimpleNamespace(
        id="S-1", _exit_pending=False,
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pips=5.0,
                               take_profit_pips=10.0, use_fixed_take_profit=True),
        instrument=SimpleNamespace(make_price=lambda p: round(p, 6),
                                   price_increment=SimpleNamespace(as_double=lambda: 0.1)),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: not long),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [object()] if inflight else [],
            orders_open=lambda **kw: list(orders),
            positions_open=lambda **kw: [position] if positions is None else positions,
        ),
        order_factory=SimpleNamespace(stop_market=lambda **kw: ("stop", kw),
                                      limit=lambda **kw: ("limit", kw)),
        submit_order=lambda order: calls.append(order),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _has_pending_orders=lambda: True,
    )
    for name in ("_protection_prices", "_submit_protection", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls


def test_restart_missing_stop_is_resubmitted_reduce_only_from_avg_px_open():
    stub, calls = _restart_stub(long=False)
    assert CLS._restart_guard(stub, 101.0) is False
    (kind, stop), (_, target) = calls
    assert kind == "stop" and stop["trigger_price"] == 105.0 and stop["reduce_only"] is True
    assert stop["order_side"] == OrderSide.BUY and stop["quantity"] == 3.0
    assert target["price"] == 90.0 and target["reduce_only"] is True
    resting = SimpleNamespace(is_reduce_only=True, order_type=OrderType.STOP_MARKET)
    for present in (_restart_stub(orders=[resting]), _restart_stub(inflight=True)):
        assert CLS._restart_guard(present[0], 99.0) is False and present[1] == []


@pytest.mark.parametrize("kwargs, close", [({"positions": []}, 99.0), ({}, 95.0)])
def test_restart_without_record_or_crossed_stop_latches_close(kwargs, close):
    stub, calls = _restart_stub(**kwargs)
    assert CLS._restart_guard(stub, close) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


if __name__ == "__main__":
    unittest.main()
