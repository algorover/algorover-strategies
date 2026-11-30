import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.wave_trend_pct_bracket_long import WaveTrendPctBracketLong, WaveTrendPctBracketLongConfig


def _bar(bar_type: BarType, price: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{price:.2f}"),
        high=Price.from_str(f"{price + 2:.2f}"),
        low=Price.from_str(f"{price - 2:.2f}"),
        close=Price.from_str(f"{price + 0.5:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = WaveTrendPctBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )
        strategy = WaveTrendPctBracketLong(config)
        self.assertEqual(strategy.config.tp1_pct, 3.0)

    def test_update_synthetic_bars(self):
        config = WaveTrendPctBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )
        strategy = WaveTrendPctBracketLong(config)
        bar_type = config.bar_type
        for i in range(30):
            strategy._update(_bar(bar_type, 100.0 + i * 0.1, i + 1))
        snap = strategy._snapshot()
        self.assertIsNotNone(snap)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.wave_trend_pct_bracket_long import strategy as _module
from strategies.wave_trend_pct_bracket_long.strategy import WaveTrendPctBracketLong as _Strategy
from strategies.wave_trend_pct_bracket_long.strategy import WaveTrendPctBracketLongConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "wave-trend-pct-bracket-long"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_every_self_method_call_is_defined():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    called = {n.func.attr for n in _ast.walk(tree) if isinstance(n, _ast.Call)
              and isinstance(n.func, _ast.Attribute) and isinstance(n.func.value, _ast.Name)
              and n.func.value.id == "self" and n.func.attr.startswith("_")}
    assert called <= set(dir(_Strategy)), called - set(dir(_Strategy))


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Source sizing mapping: notional_fraction 0.3 of balance at venue leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- reversal, stop, restart and latch behaviour -----------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


_RANGE = 1.0  # default bar half-range; a hook may narrow it below the preset stop distance


def _mbar(high=None, low=None, close=100.0, open_=100.0):
    high = 100.0 + _RANGE if high is None else high
    low = 100.0 - _RANGE if low is None else low
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal="none"):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg, quantity=10.0)] if (long or short) and record else []}
    real = _v3_config()
    cfg = {field: getattr(real, field) for field in _Config.__struct_fields__}
    cfg.update(instrument_id=_INSTR, bar_type="BT")
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=_NS(make_qty=lambda raw, round_down: raw),
        config=_NS(**cfg),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price=None, *a: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_on_flat") + _BOUND:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    _init_stub(stub, live)
    _signal(stub, live, signal)
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters():
    stub, calls, _ = _stub(signal="long")
    _Strategy.on_bar(stub, _mbar())
    assert _entries(calls) == [("enter", _Side.BUY, 100.0)]


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True)
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT + 0.01))
    assert not [c for c in calls if c[0] in ("cancel", "enter")]
    calls.clear()
    _signal(stub, live, "long")
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _signal(stub, live, "long")
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _signal(stub, live, "none")
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not _entries(calls)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0))
    assert not [c for c in calls if c[0] in ("cancel", "enter")]
    calls.clear()
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal="long")
    _Strategy.on_bar(stub, _mbar())
    assert not _entries(calls)


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


# --- strategy-specific signal hooks -----------------------------------------------
_BOUND = ("_set_brackets", "_clear_brackets", "_check_partial_tp", "_close_fraction")


def _init_stub(stub, live):
    stub._entry_price = stub._stop_price = 0.0
    stub._tp_levels, stub._tp_hit = [], []
    live["snaps"] = [None, None]
    live["i"] = 0

    def _snapshot():
        value = live["snaps"][live["i"] % 2]
        live["i"] += 1
        return value

    stub._snapshot = _snapshot
    stub._update = lambda bar: None
    stub.order_factory = _NS(market=lambda **kw: kw)
    stub.instrument = _NS(make_qty=lambda raw, round_down: _NS(as_double=lambda: raw, raw=raw))
    stub.submit_order = lambda order: live.setdefault("orders", []).append(order)


def _signal(stub, live, kind):
    # long: crossover with wt1 below -40; short: bearish crossover with wt1 above 0
    live["i"] = 0
    live["snaps"] = {
        "long": [{"wt1": -60.0, "wt2": -55.0}, {"wt1": -50.0, "wt2": -55.0}],
        "short": [{"wt1": 20.0, "wt2": 15.0}, {"wt1": 10.0, "wt2": 15.0}],
    }.get(kind, [{"wt1": 1.0, "wt2": 0.0}, {"wt1": 2.0, "wt2": 0.0}])


def test_bearish_cross_above_zero_closes_long():
    stub, calls, _ = _stub(long=True, signal="short")
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._stop_price == 0.0


def test_partial_take_profit_closes_fraction_of_actual_position_reduce_only():
    stub, calls, live = _stub(long=True)
    _Strategy.on_bar(stub, _mbar(high=103.0, low=99.0))
    orders = live["orders"]
    assert len(orders) == 1
    assert orders[0]["reduce_only"] is True and orders[0]["order_side"] == _Side.SELL
    assert orders[0]["quantity"].raw == pytest.approx(10.0 * _v3_preset()["strategy"]["tp_close_fraction"])
    assert stub._tp_hit == [True, False, False, False]


def test_entry_sets_brackets_only_after_submission():
    stub, calls, live = _stub(signal="long")
    stub._enter = lambda side, price: False
    _Strategy.on_bar(stub, _mbar())
    assert stub._stop_price == 0.0
    stub._enter = lambda side, price: True
    _signal(stub, live, "long")
    _Strategy.on_bar(stub, _mbar())
    assert stub._stop_price == pytest.approx(100.0 * (1 - _PCT / 100.0))
    assert stub._tp_levels[0] == pytest.approx(103.0)


if __name__ == "__main__":
    unittest.main()
