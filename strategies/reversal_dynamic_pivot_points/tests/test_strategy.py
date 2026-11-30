import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.reversal_dynamic_pivot_points import (
    ReversalDynamicPivotPoints,
    ReversalDynamicPivotPointsConfig,
)
from strategies.reversal_dynamic_pivot_points.strategy import (
    _DailyPivotTracker,
    _combined_direction,
    _reversal_direction,
)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = ReversalDynamicPivotPointsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50,
            reverse=False,
        )
        strategy = ReversalDynamicPivotPoints(config)
        self.assertEqual(strategy.config.length, 14)
        self.assertFalse(strategy.config.reverse)

    def test_reversal_events_match_source_conditions(self):
        self.assertEqual(_reversal_direction(10, 11, 12, 60, 70, 50), 1)
        self.assertEqual(_reversal_direction(12, 11, 10, 40, 30, 50), -1)
        self.assertEqual(_reversal_direction(10, 11, 10, 60, 70, 50), 0)

    def test_daily_floor_pivot_retains_last_direction(self):
        tracker = _DailyPivotTracker()
        tracker.update_daily(high=12, low=6, close=9)
        self.assertEqual(tracker.support, 6)
        self.assertEqual(tracker.resistance, 12)
        self.assertEqual(tracker.update_signal(13), 1)
        self.assertEqual(tracker.update_signal(9), 1)
        self.assertEqual(tracker.update_signal(5), -1)

    def test_combined_signal_requires_alignment(self):
        self.assertEqual(_combined_direction(1, 1, False), 1)
        self.assertEqual(_combined_direction(-1, -1, False), -1)
        self.assertEqual(_combined_direction(1, -1, False), 0)
        self.assertEqual(_combined_direction(1, 1, True), -1)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        instrument_id = InstrumentId.from_str(values["instrument_id"])
        bar_type = BarType.from_str(values["bar_type"])
        config = ReversalDynamicPivotPointsConfig(
            **{
                **values,
                "instrument_id": instrument_id,
                "bar_type": bar_type,
            },
        )
        ReversalDynamicPivotPoints(config)
        self.assertTrue(str(bar_type).startswith(f"{instrument_id}-"))
        required_hours = int(config.length) + int(config.k_smoothing) + int(config.d_length) - 2
        self.assertGreaterEqual(int(config.warmup_days) * 24, required_hours)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], values["instrument_id"])
        self.assertEqual(market["bar_type"], values["bar_type"])


import json  # noqa: E402,F811
from pathlib import Path  # noqa: E402,F811

from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.reversal_dynamic_pivot_points import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.ReversalDynamicPivotPoints
CONFIG_CLS = strategy_module.ReversalDynamicPivotPointsConfig
SIZE_METHOD = "_qty"
SLUG = "reversal-dynamic-pivot-points"
LEGACY_NOTIONAL = 0.3
INVALID = [{"order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- Stop / latch / flip behaviour (stubbed engine) ---------------------------------

INSTRUMENT = "TEST-PERP.BINANCE"
PCT = float(_preset()["strategy"]["stop_loss_pct"])
BOUND = ["_apply_direction", "_stop_hit", "_latch_exit", "_is_flat", "on_position_closed"]


def _flow_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=PCT),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_long_stop_from_actual_average_entry_latches_without_entry():
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(None, 100.0, 100.0 - PCT + 0.01, 100.0)
    assert calls == []
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(-1, 100.0, 100.0 - PCT, 100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None and not _entries(calls)


def test_short_stop_from_actual_average_entry():
    stub, calls, _ = _flow_stub(short=True)
    stub._apply_direction(None, 100.0 + PCT - 0.01, 100.0, 100.0)
    assert calls == []
    stub._apply_direction(1, 100.0 + PCT, 100.0, 100.0)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not _entries(calls)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _flow_stub(short=True)
    stub._apply_direction(1, 100.0, 100.0, 100.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"], state["short"] = [], False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(-1, 100.0, 100.0, 100.0)
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub, calls, state = _flow_stub(long=True)
    stub._apply_direction(-1, 100.0, 100.0, 100.0)
    state["positions"], state["long"], state["pending"] = [], False, True
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)


def test_restart_rebuilds_stop_from_average_entry():
    stub, calls, _ = _flow_stub(long=True, avg_px_open=200.0)
    stub._apply_direction(None, 200.0, 200.0 * (100.0 - PCT) / 100.0, 190.0)
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _flow_stub(long=True, open_positions=[])
    stub._apply_direction(None, 100.0, 100.0, 100.0)
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _flow_stub(short=True, avg_px_open=0.0)
    stub._apply_direction(None, 100.0, 100.0, 100.0)
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _flow_stub(pending=True)
    stub._exit_pending = True
    stub._apply_direction(1, 100.0, 100.0, 100.0)
    assert stub._exit_pending is True and not _entries(calls)
    state["pending"] = False
    stub._apply_direction(None, 100.0, 100.0, 100.0)
    assert stub._exit_pending is False


def test_flat_signal_closes_reduce_only():
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(0, 100.0, 100.0, 100.0)
    assert calls == [("close", INSTRUMENT, True)]


def test_same_side_signal_does_not_add_exposure_and_flat_enters():
    stub, calls, _ = _flow_stub(long=True)
    stub._apply_direction(1, 100.0, 100.0, 100.0)
    assert calls == []
    stub, calls, _ = _flow_stub()
    stub._apply_direction(-1, 100.0, 100.0, 100.0)
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def _px(value):
    return SimpleNamespace(as_double=lambda: value)


def test_only_live_signal_bars_reach_managed_flow():
    seen = []
    stub = SimpleNamespace(
        config=SimpleNamespace(reverse=False),
        _reversal=SimpleNamespace(update=lambda h, l, c: 1),
        _pivot=SimpleNamespace(update_signal=lambda c: 1),
        _apply_direction=lambda *args: seen.append(args),
    )
    bar = SimpleNamespace(high=_px(102.0), low=_px(99.0), close=_px(101.0))
    Strategy._update_signal(stub, bar, trade=False)
    assert seen == []
    Strategy._update_signal(stub, bar, trade=True)
    assert seen == [(1, 102.0, 99.0, 101.0)]


if __name__ == "__main__":
    unittest.main()
