from __future__ import annotations

import json
import unittest
from datetime import datetime
from datetime import timezone
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.double_ema_price_channel_trend import DoubleEmaPriceChannelTrend
from strategies.double_ema_price_channel_trend import DoubleEmaPriceChannelTrendConfig
from strategies.double_ema_price_channel_trend.strategy import decide_action
from strategies.double_ema_price_channel_trend.strategy import entry_session_open
from strategies.double_ema_price_channel_trend.strategy import price_channel_trend
from strategies.double_ema_price_channel_trend.strategy import protective_exit_hit


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> DoubleEmaPriceChannelTrendConfig:
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "channel_period": 34,
        "fast_ema_period": 89,
        "medium_ema_period": 200,
        "slow_ema_period": 600,
        "take_profit_fraction": 0.0032,
        "stop_loss_fraction": 0.001,
        "warmup_days": 26,
    }
    values.update(overrides)
    return DoubleEmaPriceChannelTrendConfig(**values)


class DoubleEmaPriceChannelTrendTests(unittest.TestCase):
    def test_explicit_fmz_defaults_construct_strategy(self) -> None:
        config = make_config()
        strategy = DoubleEmaPriceChannelTrend(config)
        self.assertEqual(config.channel_period, 34)
        self.assertEqual(config.fast_ema_period, 89)
        self.assertEqual(config.medium_ema_period, 200)
        self.assertEqual(config.slow_ema_period, 600)
        self.assertAlmostEqual(float(config.take_profit_fraction), 0.0032)
        self.assertAlmostEqual(float(config.stop_loss_fraction), 0.001)
        self.assertEqual(strategy.config.bar_type, BAR_TYPE)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DoubleEmaPriceChannelTrendConfig(**strategy_values)
        strategy = DoubleEmaPriceChannelTrend(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)
        self.assertIsInstance(strategy, DoubleEmaPriceChannelTrend)

    def test_discovery_resolves_exact_exports(self) -> None:
        descriptor = resolve_strategy(
            "double_ema_price_channel_trend", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DoubleEmaPriceChannelTrend)
        self.assertIs(descriptor.config_cls, DoubleEmaPriceChannelTrendConfig)

    def test_price_channel_trend_preserves_signal_direction(self) -> None:
        self.assertEqual(
            price_channel_trend(
                fast_ema=102.0,
                medium_ema=100.0,
                channel_low_ema=101.0,
                channel_high_ema=103.0,
            ),
            1,
        )
        self.assertEqual(
            price_channel_trend(
                fast_ema=98.0,
                medium_ema=100.0,
                channel_low_ema=97.0,
                channel_high_ema=99.0,
            ),
            -1,
        )
        self.assertEqual(
            price_channel_trend(
                fast_ema=102.0,
                medium_ema=100.0,
                channel_low_ema=99.0,
                channel_high_ema=103.0,
            ),
            0,
        )

    def test_entries_require_neutral_to_trend_transition(self) -> None:
        self.assertEqual(
            decide_action(
                current_trend=1,
                previous_trend=0,
                in_session=True,
                is_long=False,
                is_short=False,
                risk_hit=False,
            ),
            "enter_long",
        )
        self.assertEqual(
            decide_action(
                current_trend=-1,
                previous_trend=0,
                in_session=True,
                is_long=False,
                is_short=False,
                risk_hit=False,
            ),
            "enter_short",
        )
        self.assertIsNone(
            decide_action(
                current_trend=1,
                previous_trend=-1,
                in_session=True,
                is_long=False,
                is_short=False,
                risk_hit=False,
            ),
        )

    def test_position_lifecycle_exits_on_neutral_session_or_risk(self) -> None:
        for current_trend, in_session, risk_hit in (
            (0, True, False),
            (1, False, False),
            (1, True, True),
        ):
            with self.subTest(
                current_trend=current_trend,
                in_session=in_session,
                risk_hit=risk_hit,
            ):
                self.assertEqual(
                    decide_action(
                        current_trend=current_trend,
                        previous_trend=1,
                        in_session=in_session,
                        is_long=True,
                        is_short=False,
                        risk_hit=risk_hit,
                    ),
                    "exit",
                )

    def test_protective_exit_uses_source_fractional_distances(self) -> None:
        common = {
            "entry_price": 100.0,
            "reference_close": 100.0,
            "take_profit_fraction": 0.0032,
            "stop_loss_fraction": 0.001,
        }
        self.assertTrue(protective_exit_hit(high=100.32, low=100.0, is_long=True, **common))
        self.assertTrue(protective_exit_hit(high=100.0, low=99.90, is_long=True, **common))
        self.assertTrue(protective_exit_hit(high=100.0, low=99.68, is_long=False, **common))
        self.assertTrue(protective_exit_hit(high=100.10, low=100.0, is_long=False, **common))
        self.assertFalse(protective_exit_hit(high=100.05, low=99.95, is_long=True, **common))

    def test_source_session_uses_bar_open_hour(self) -> None:
        def ns(hour: int) -> int:
            return int(
                datetime(2026, 8, 21, hour, tzinfo=timezone.utc).timestamp()
                * 1_000_000_000,
            )

        self.assertTrue(entry_session_open(ns(0)))
        self.assertTrue(entry_session_open(ns(15)))
        self.assertFalse(entry_session_open(ns(16)))
        self.assertFalse(entry_session_open(ns(23)))

    def test_invalid_config_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DoubleEmaPriceChannelTrend(make_config(fast_ema_period=200))
        with self.assertRaises(ValueError):
            DoubleEmaPriceChannelTrend(make_config(medium_ema_period=600))
        with self.assertRaises(ValueError):
            DoubleEmaPriceChannelTrend(make_config(order_fraction=1.0))
        with self.assertRaises(ValueError):
            DoubleEmaPriceChannelTrend(make_config(warmup_days=24))



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.double_ema_price_channel_trend import strategy as v3_module

V3_PACKAGE = _V3Path(__file__).resolve().parents[1]
V3_STRATEGY = v3_module.DoubleEmaPriceChannelTrend
V3_CONFIG = v3_module.DoubleEmaPriceChannelTrendConfig
V3_QTY = "_position_quantity"
V3_PENDING = "_has_pending_orders"
V3_INSTRUMENT = "INSTR-PERP.BINANCE"


def _v3_preset() -> dict:
    return _v3_json.loads((V3_PACKAGE / "configs/default.json").read_text())


def _v3_manifest() -> dict:
    return _v3_json.loads((V3_PACKAGE / "marketplace.json").read_text())


def _v3_sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _v3_size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(v3_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(V3_STRATEGY, V3_QTY)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _v3_event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _v3_size(_v3_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _v3_event(capsys)
    two = _v3_size(_v3_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _v3_event(capsys)
    cfg = _v3_preset()["strategy"]
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _v3_manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _v3_sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _v3_size(stub, **kwargs) is None
    event = _v3_event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((V3_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}
    direct = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
              and isinstance(n.func, _v3_ast.Attribute) and n.func.attr == "submit_order"]
    assert len(direct) == 1  # the single managed _enter path


def _v3_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"long": long, "short": short, "pending": pending,
             "positions": positions if open_positions is None else open_positions}
    cfg = _v3_preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(**{**cfg, "instrument_id": V3_INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    setattr(stub, V3_PENDING, lambda: state["pending"])
    for name, value in globals().get("V3_STUB_ATTRS", {}).items():
        setattr(stub, name, value)
    for name in ("_risk_guard", "_stop_hit", "_latch_exit", "_is_flat", "_open_when_flat",
                 "on_position_closed", "_size_multiplier"):
        if hasattr(V3_STRATEGY, name):
            setattr(stub, name, MethodType(getattr(V3_STRATEGY, name), stub))
    return stub, calls, state


V3_STOP = "stop_loss_fraction"
V3_SHORTS = True
V3_TARGET_FRACTION = 0.3


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


def _v3_invalid_overrides():
    env = _v3_preset()["strategy"]["max_total_exposure_fraction"]
    return [
        {"order_fraction": min(1.0, env * 1.5)},
        {"max_total_exposure_fraction": 1.5},
        {V3_STOP: 0.00001},
        {V3_STOP: 100.0},
    ]


@pytest.mark.parametrize("index", range(4))
def test_v3_invalid_config_rejected(index):
    with pytest.raises(ValueError):
        V3_STRATEGY(_v3_config(**_v3_invalid_overrides()[index]))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = V3_STRATEGY(_v3_config())
    manifest = _v3_manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(V3_TARGET_FRACTION)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    constraints = definitions[V3_STOP]["constraints"]
    assert constraints.get("minimum", constraints.get("exclusive_minimum", 0)) > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert profile["shorting_required"] is V3_SHORTS
    assert (manifest["taxonomy"]["directionality"] == "long_short") is V3_SHORTS


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _v3_stub(pending=True)
    stub._exit_pending = True
    assert stub._risk_guard(101.0, 99.0) is True
    assert stub._exit_pending is True and calls == [("cancel", V3_INSTRUMENT)]
    state["pending"] = False
    assert stub._risk_guard(101.0, 99.0) is False
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_latched_position_keeps_closing_reduce_only():
    stub, calls, _ = _v3_stub(long=True, avg_px_open=100.0)
    stub._exit_pending = True
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    assert stub._risk_guard(120.0, 110.0) is True
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry is None


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _v3_stub(long=True, open_positions=[])
    assert stub._risk_guard(101.0, 99.0) is True
    assert ("close", V3_INSTRUMENT, True) in calls


def test_v3_opposite_side_closes_first_and_opens_only_after_flat():
    stub, calls, state = _v3_stub(short=V3_SHORTS, long=not V3_SHORTS)
    stub._open_when_flat(OrderSide.BUY, 101.0)
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    # Still exposed: the deferred entry must not open.
    stub.on_position_closed(SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    state.update(long=False, short=False, positions=[])
    stub.on_position_closed(SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._deferred_entry is None


def test_v3_deferred_entry_blocked_by_pending_orders_or_exit_latch():
    stub, calls, state = _v3_stub(pending=True)
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    stub.on_position_closed(SimpleNamespace(instrument_id=V3_INSTRUMENT))
    state["pending"] = False
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    stub._exit_pending = True
    stub.on_position_closed(SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_v3_pending_close_defers_without_second_close():
    stub, calls, _ = _v3_stub(long=True, pending=True)
    stub._open_when_flat(OrderSide.BUY, 101.0)
    assert calls == [] and stub._deferred_entry == (OrderSide.BUY, 101.0)


def test_v3_flat_entry_goes_to_managed_enter():
    stub, calls, _ = _v3_stub()
    stub._open_when_flat(OrderSide.BUY, 50.0)
    assert calls == [("enter", OrderSide.BUY, 50.0)]


def _v3_bar(high, low, close, bar_type="BAR", **extra):
    def num(value):
        return SimpleNamespace(as_double=lambda: value)
    return SimpleNamespace(bar_type=bar_type, high=num(high), low=num(low), close=num(close),
                           open=num(close), **extra)



V3_STUB_ATTRS = {"_risk_reference_close": 0.0}


def test_v3_protective_loss_exit_uses_actual_entry_and_latches():
    stub, calls, _ = _v3_stub(long=True, avg_px_open=100.0)
    stub._risk_reference_close = 100.0
    assert stub._risk_guard(100.2, 99.95) is False and calls == []
    assert stub._risk_guard(100.2, 99.9) is True
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_short_protective_loss_exit():
    stub, calls, _ = _v3_stub(short=True, avg_px_open=100.0)
    stub._risk_reference_close = 100.0
    assert stub._risk_guard(100.1, 99.8) is True
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def _v3_on_bar_stub(trend, previous, **kwargs):
    stub, calls, state = _v3_stub(**kwargs)
    stub.config = SimpleNamespace(**{**vars(stub.config), "bar_type": BAR_TYPE, "slow_ema_period": 1})
    stub._previous_trend = previous
    stub._bars_seen = 5
    stub._update_emas = lambda bar: trend
    return stub, calls, state


def _v3_session_bar(high, low, close, hour=5):
    ts = int(datetime(2026, 8, 21, hour, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    return _v3_bar(high, low, close, bar_type=BAR_TYPE, ts_event=ts + 3_600_000_000_000)


def test_v3_on_bar_flat_transition_enters_through_managed_path():
    stub, calls, _ = _v3_on_bar_stub(1, 0)
    DoubleEmaPriceChannelTrend.on_bar(stub, _v3_session_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub._risk_reference_close == 100.0


def test_v3_on_bar_loss_exit_blocks_entry_and_latches():
    stub, calls, _ = _v3_on_bar_stub(1, 0, long=True, avg_px_open=100.0)
    stub._risk_reference_close = 100.0
    DoubleEmaPriceChannelTrend.on_bar(stub, _v3_session_bar(100.1, 99.0, 99.5))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_on_bar_neutral_trend_closes_reduce_only():
    stub, calls, _ = _v3_on_bar_stub(0, 1, long=True, avg_px_open=100.0)
    stub._risk_reference_close = 100.0
    DoubleEmaPriceChannelTrend.on_bar(stub, _v3_session_bar(100.05, 99.95, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]


if __name__ == "__main__":
    unittest.main()
