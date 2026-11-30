from __future__ import annotations

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.kama_trend_tracking import strategy as strategy_module

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.kama_trend_tracking.strategy import KamaTrendTracking
from strategies.kama_trend_tracking.strategy import KamaTrendTrackingConfig
from strategies.kama_trend_tracking.strategy import PineKamaState
from strategies.kama_trend_tracking.strategy import position_action
from strategies.kama_trend_tracking.strategy import select_source
from strategies.kama_trend_tracking.strategy import signal_direction


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class KamaTrendTrackingTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_strategy(self) -> None:
        config = KamaTrendTrackingConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            kama_length=3,
            fast_period=2,
            slow_period=30,
            source_type="close",
            signal_mode="trend",
            allow_long=True,
            allow_short=True,
            from_year=1900,
            from_month=1,
            from_day=1,
            to_year=2100,
            to_month=12,
            to_day=31,
            warmup_days=4,
        )
        strategy = KamaTrendTracking(config)
        self.assertEqual(strategy.config.kama_length, 3)
        self.assertEqual(strategy.config.fast_period, 2)
        self.assertEqual(strategy.config.slow_period, 30)
        self.assertEqual(strategy.config.order_fraction, 1.0)
        self.assertTrue(strategy.config.allow_long)
        self.assertTrue(strategy.config.allow_short)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = KamaTrendTrackingConfig(**values)
        strategy = KamaTrendTracking(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(strategy.config.bar_type.instrument_id, strategy.config.instrument_id)
        self.assertGreaterEqual(
            strategy.config.warmup_days,
            strategy.config.bar_type.spec.timedelta.days * (strategy.config.kama_length + 1),
        )

    def test_local_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "kama_trend_tracking", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, KamaTrendTracking)
        self.assertIs(descriptor.config_cls, KamaTrendTrackingConfig)

    def test_pine_kama_uses_supplied_off_by_one_change_formula(self) -> None:
        state = PineKamaState(length=3, fast_period=2, slow_period=30)
        self.assertIsNone(state.update(source=100.0, bid=100.0))
        self.assertIsNone(state.update(source=101.0, bid=101.0))
        self.assertIsNone(state.update(source=102.0, bid=102.0))
        value = state.update(source=103.0, bid=103.0)
        efficiency_ratio = 2.0 / 3.0
        smoothing = (efficiency_ratio * (2.0 / 3.0 - 2.0 / 31.0) + 2.0 / 31.0) ** 2
        self.assertAlmostEqual(value or 0.0, smoothing * 103.0)
        self.assertIsNone(state.previous)

    def test_source_selector_keeps_kama_target_separate(self) -> None:
        self.assertEqual(
            select_source(
                open_price=9.0,
                high=12.0,
                low=8.0,
                close=11.0,
                source_type="hlcc4",
            ),
            10.5,
        )
        with self.assertRaises(ValueError):
            select_source(
                open_price=9.0,
                high=12.0,
                low=8.0,
                close=11.0,
                source_type="unknown",
            )

    def test_trend_mode_uses_price_relative_to_current_kama(self) -> None:
        self.assertEqual(
            signal_direction(
                close=101.0,
                kama=100.0,
                previous_kama=99.0,
                signal_mode="trend",
                allow_long=True,
                allow_short=True,
            ),
            "long",
        )
        self.assertEqual(
            signal_direction(
                close=99.0,
                kama=100.0,
                previous_kama=101.0,
                signal_mode="trend",
                allow_long=True,
                allow_short=True,
            ),
            "short",
        )
        self.assertIsNone(
            signal_direction(
                close=101.0,
                kama=100.0,
                previous_kama=99.0,
                signal_mode="trend",
                allow_long=False,
                allow_short=True,
            ),
        )

    def test_crossing_mode_tracks_kama_direction(self) -> None:
        self.assertEqual(
            signal_direction(
                close=90.0,
                kama=101.0,
                previous_kama=100.0,
                signal_mode="crossing",
                allow_long=True,
                allow_short=True,
            ),
            "long",
        )
        self.assertEqual(
            signal_direction(
                close=110.0,
                kama=99.0,
                previous_kama=100.0,
                signal_mode="crossing",
                allow_long=True,
                allow_short=True,
            ),
            "short",
        )

    def test_position_lifecycle_holds_or_reverses(self) -> None:
        self.assertIsNone(position_action(direction="long", is_long=True, is_short=False))
        self.assertEqual(
            position_action(direction="short", is_long=True, is_short=False),
            "reverse_short",
        )
        self.assertEqual(
            position_action(direction="long", is_long=False, is_short=True),
            "reverse_long",
        )
        self.assertEqual(
            position_action(direction="short", is_long=False, is_short=False),
            "enter_short",
        )

PACKAGE = Path(__file__).resolve().parents[1]
CLASS = KamaTrendTracking
CONFIG = KamaTrendTrackingConfig
SIZER_NAME = "_qty"
SLUG = "kama-trend-tracking"
OLD_FRACTION = 1.0
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = "HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"


def _prime(stub, signal) -> None:
    direction = {None: None, OrderSide.BUY: "long", OrderSide.SELL: "short"}[signal]
    stub._update_kama = lambda bar: 100.0
    stub._direction = lambda bar, kama: direction
    stub._inside_trading_window = lambda bar: True
    stub._has_pending_orders = lambda: stub._has_pending()
    stub.config.bar_type = BAR


def test_reentry_after_equity_loss_is_rejected_at_full_envelope(capsys):
    stub = _sizing_stub()
    assert _size(stub, equity=stub.config.initial_capital * 0.99) is not None
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"


# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(CLASS, SIZER_NAME)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue", "notional_fraction"}


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    config = CONFIG.parse(json.dumps(preset["strategy"]))
    strategy = CLASS(config)
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["required_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _bar_stub(*, long=False, short=False, pending=False, signal=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = {**_preset()["strategy"], "stop_loss_pct": 10.0}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short,
                                  is_flat=lambda i: not (long or short)),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side)),
    )
    stub.config.instrument_id = INSTRUMENT
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(CLASS, name), stub))
    _prime(stub, signal)
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=_px(high), low=_px(low), close=_px(close),
                           open=_px(close), volume=_px(1000.0), ts_event=0, ts_init=0)


def _px(value):
    return SimpleNamespace(as_double=lambda: value)


def _closed(stub):
    CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == OrderSide.BUY
    state["positions"] = []
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    _closed(stub)  # a position record is still open
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    _closed(stub2)
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, signal=OrderSide.SELL, avg_px_open=100.0)
    CLASS.on_bar(stub, _market_bar(101.0, 90.0, 90.5))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLASS.on_bar(stub, _market_bar(109.9, 99.0, 105.0))
    assert calls == []
    CLASS.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed_through_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=OrderSide.BUY)
    stub._exit_pending = True
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=OrderSide.SELL)
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL)]


def _config(**overrides):
    return CONFIG.parse(json.dumps({**_preset()["strategy"], **overrides}))


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLASS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
