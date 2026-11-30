import json
import unittest
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import instantiate_config_class, resolve_strategy
from algorover_backtest_core.order_sizing import ExposureSnapshot
from nautilus_trader.model.enums import OrderSide, PositionSide

PACKAGE = Path(__file__).resolve().parents[1]
DESCRIPTOR = resolve_strategy(PACKAGE.name, strategies_root=PACKAGE.parent)
Strategy = DESCRIPTOR.strategy_cls
MOD = __import__(Strategy.__module__, fromlist=["Strategy"])


def config(**overrides):
    preset = json.loads((PACKAGE / "configs/default.json").read_text())
    return instantiate_config_class(DESCRIPTOR.config_cls, preset["strategy"] | overrides)


def harness(settings):
    """交易所桩只负责记录指令。测试显式推进成交、终结和实际仓位。"""
    submitted = []
    positions = []
    working = []
    inflight = []
    strategy = SimpleNamespace(
        config=settings,
        id="strategy-unit-test",
        instrument=SimpleNamespace(
            multiplier=1.0, min_quantity=0.01, min_notional=5.0,
            make_qty=lambda raw, *, round_down: int(raw * 100 + 1e-9) / 100,
        ),
        portfolio=object(),
        cache=SimpleNamespace(
            positions_open=lambda **_: positions,
            orders_open=lambda **_: working,
            orders_inflight=lambda **_: inflight,
        ),
        order_factory=SimpleNamespace(
            market=lambda **kwargs: ("MARKET", kwargs["order_side"], kwargs["quantity"], False),
        ),
        submit_order=submitted.append,
        cancel_order=lambda order: submitted.append(("CANCEL", order.client_order_id)),
        close_position=lambda position, *, reduce_only: submitted.append(
            ("MARKET", OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY, position.quantity, reduce_only),
        ),
    )
    for name in ("on_reset", "on_bar", "_process_bar", "_submit_entry"):
        setattr(strategy, name, MethodType(getattr(Strategy, name), strategy))
    strategy.on_reset()
    return strategy, submitted, positions, working, inflight


def bar(settings, index, prices):
    opening, high, low, close, volume = prices
    return SimpleNamespace(
        bar_type=settings.bar_type, ts_event=1767225600000000000 + index * 86400000000000,
        open=opening, high=high, low=low, close=close, volume=volume,
    )


class ContractTest(unittest.TestCase):
    def test_default_discovery_and_declarations(self):
        settings = config()
        instance = Strategy(settings)
        manifest = json.loads((PACKAGE / "marketplace.json").read_text())
        preset = json.loads((PACKAGE / "configs/default.json").read_text())
        fields = {entry["name"]: entry for entry in manifest["parameter_definitions"]}
        self.assertEqual(set(fields), set(preset["strategy"]))
        from nautilus_trader.adapters.alpaca.data import alpaca_interval_from_bar_type
        self.assertEqual(str(settings.instrument_id), 'SPY:ARCA.ALPACA')
        self.assertEqual(alpaca_interval_from_bar_type(settings.bar_type), '1Day')
        venue = preset["backtest"]["venues"]["ALPACA"]
        self.assertEqual(venue["account_type"], 'CASH')
        self.assertTrue(venue["use_regular_trading_hours"])
        self.assertEqual(venue["adjustment"], "all")
        self.assertEqual(manifest["execution_profile"]["shorting_required"], False)
        self.assertEqual(instance.config.stop_loss_pct, 10.0)
        self.assertEqual(fields["max_equivalent_leverage"]["role"], "public_runtime")
        self.assertFalse(fields["max_total_exposure_fraction"]["editable"])
        self.assertEqual(set(manifest["translations"]), {"zh-CN", "zh-TW", "ko"})
        self.assertEqual(manifest["required_order_types"], ["MARKET"])
        self.assertEqual(manifest["distribution"], "all")
        self.assertEqual(
            preset["backtest"]["venues"]["ALPACA"]["taker_fee_bps"], 0,
        )
        with self.assertRaises(ValueError):
            Strategy(config(stop_loss_pct=0.0))




    def test_cancel_racing_partial_entry_before_reduce_only_stop(self):
        strategy, submitted, positions, working, _ = harness(config())
        positions.append(SimpleNamespace(avg_px_open=100, quantity=0.75, side=PositionSide.LONG))
        working.append(SimpleNamespace(is_reduce_only=False, client_order_id="E1"))
        strategy.on_bar(bar(strategy.config, 1, (90, 91, 88, 89, 10)))
        self.assertFalse(submitted)
        strategy.on_bar(bar(strategy.config, 2, (99, 100, 98, 99, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1")])
        # E1 取消竞争期间额外成交，终结后以剩余真实仓位退出。
        positions[0].quantity = 1.0
        working.clear()
        strategy.on_bar(bar(strategy.config, 3, (99, 100, 98, 99, 10)))
        self.assertEqual(submitted, [("CANCEL", "E1"), ("MARKET", OrderSide.SELL, 1.0, True)])

    @patch.object(MOD, "account_exposure_snapshot")
    def test_hard_cap_counts_equity_position_and_reserved(self, snapshot):
        strategy, submitted, _, _, _ = harness(config())
        for gross, reserved in ((99, 0), (0, 99)):
            snapshot.return_value = ExposureSnapshot(100, gross, reserved)
            from contextlib import redirect_stdout
            from io import StringIO
            output = StringIO()
            with redirect_stdout(output):
                strategy._submit_entry(100)
            event = json.loads(output.getvalue().removeprefix("EDGE_EVENT "))
            self.assertEqual(event["schema"], "algorover.runtime-event/v1")
            self.assertEqual(event["error"]["code"], "order_sizing_exposure_limit_exceeded")
            self.assertEqual(event["error"]["effect"], "known_no_effect")
            self.assertFalse(event["error"]["retry_safe"])
        self.assertFalse(submitted)

    @staticmethod
    def daily(settings, day, high, close):
        stamp = datetime.combine(day, time(), tzinfo=ZoneInfo("America/New_York"))
        return SimpleNamespace(
            bar_type=settings.bar_type, ts_event=int(stamp.timestamp()) * 10**9,
            open=close, high=high, low=close, close=close, volume=100,
        )

    @patch.object(MOD, "account_exposure_snapshot", return_value=ExposureSnapshot(1000, 0, 0))
    @patch.object(MOD, "emit_order_sizing_approved")
    def test_january_high_then_february_breakout_and_december_close(self, approved, snapshot):
        settings = config(stop_loss_pct=50)
        strategy, submitted, positions, _, _ = harness(settings)
        holiday_dates = {
            date(2025, 12, 25), date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16),
            date(2026, 4, 3), date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3),
            date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25), date(2027, 1, 1),
        }
        day = date(2025, 12, 1)
        while day <= date(2027, 1, 4):
            if day.weekday() < 5 and day not in holiday_dates:
                close, high = (105, 110) if day.month == 1 else (112, 115)
                if day == date(2026, 3, 2):
                    close, high = 500, 501  # 本日尚未收盘，不影响此前二月的信号。
                strategy.on_bar(self.daily(settings, day, high, close))
                if day < date(2026, 3, 2):
                    self.assertFalse(submitted)
                if day == date(2026, 3, 2):
                    self.assertEqual(submitted, [("MARKET", OrderSide.BUY, 1, False)])
                    self.assertEqual(snapshot.call_args.kwargs["fallback_price"], 112)
                    positions.append(SimpleNamespace(avg_px_open=112, quantity=1, side=PositionSide.LONG))
                if day == date(2026, 12, 31):
                    self.assertEqual(len(submitted), 1)
            day += timedelta(days=1)
        self.assertEqual(submitted[-1], ("MARKET", OrderSide.SELL, 1, True))

    def test_incomplete_january_and_dst_boundaries(self):
        settings = config()
        for missing in (None, 5, 23):
            signal = MOD.CompletedStockPeriod(monthly=True)
            for day in (2, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 20, 21, 22, 23, 26, 27, 28, 29, 30):
                if day == missing:
                    continue
                bar = self.daily(settings, date(2026, 1, day), 120 + day, 110 + day)
                self.assertIsNone(signal.update(bar.ts_event, bar.high, bar.close))
            bar = self.daily(settings, date(2026, 2, 2), 999, 999)
            result = signal.update(bar.ts_event, bar.high, bar.close)
            self.assertEqual(result, (date(2026, 1, 1), 150, 140) if missing is None else None)
        self.assertNotEqual(
            self.daily(settings, date(2026, 3, 6), 100, 100).ts_event % (86400 * 10**9),
            self.daily(settings, date(2026, 3, 9), 100, 100).ts_event % (86400 * 10**9),
        )
