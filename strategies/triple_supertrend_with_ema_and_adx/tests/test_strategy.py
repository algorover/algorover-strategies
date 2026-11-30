from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.triple_supertrend_with_ema_and_adx.strategy import PineDmi
from strategies.triple_supertrend_with_ema_and_adx.strategy import PineSupertrend
from strategies.triple_supertrend_with_ema_and_adx.strategy import ReentryGate
from strategies.triple_supertrend_with_ema_and_adx.strategy import TripleSupertrendWithEmaAndAdxStrategy
from strategies.triple_supertrend_with_ema_and_adx.strategy import TripleSupertrendWithEmaAndAdxStrategyConfig
from strategies.triple_supertrend_with_ema_and_adx.strategy import entry_signal


class TripleSupertrendRulesTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = TripleSupertrendWithEmaAndAdxStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            supertrend_factor_1=1.0,
            supertrend_period_1=10,
            supertrend_factor_2=2.0,
            supertrend_period_2=15,
            supertrend_factor_3=3.0,
            supertrend_period_3=20,
            ema_length=200,
            adx_length=14,
            di_length=14,
            adx_threshold=25.0,
            use_adx_ema_filter=False,
            allow_reentry=True,
        )
        self.assertEqual(config.supertrend_period_3, 20)
        self.assertFalse(config.use_adx_ema_filter)

    def test_entry_direction_and_optional_filter_match_source(self) -> None:
        self.assertEqual(entry_signal((-1, -1, -1), 101.0, 100.0, None, 25.0, False), "LONG")
        self.assertEqual(entry_signal((1, 1, 1), 99.0, 100.0, None, 25.0, False), "SHORT")
        self.assertEqual(entry_signal((-1, -1, -1), 101.0, 100.0, 26.0, 25.0, True), "LONG")
        self.assertIsNone(entry_signal((-1, -1, -1), 99.0, 100.0, 26.0, 25.0, True))
        self.assertIsNone(entry_signal((1, 1, -1), 99.0, 100.0, 26.0, 25.0, False))

    def test_reentry_gate_preserves_initial_and_opposite_side_behavior(self) -> None:
        gate = ReentryGate()
        self.assertIsNone(gate.allow("SHORT", allow_reentry=False))
        self.assertEqual(gate.allow("LONG", allow_reentry=False), "LONG")
        self.assertIsNone(gate.allow("LONG", allow_reentry=False))
        self.assertEqual(gate.allow("SHORT", allow_reentry=False), "SHORT")
        self.assertEqual(gate.allow("SHORT", allow_reentry=True), "SHORT")

    def test_supertrend_uses_pine_direction_signs(self) -> None:
        indicator = PineSupertrend(factor=0.1, atr_period=1)
        self.assertEqual(indicator.update(11.0, 9.0, 10.0), 1)
        self.assertEqual(indicator.update(14.0, 12.0, 13.0), -1)
        self.assertEqual(indicator.update(10.0, 8.0, 9.0), 1)

    def test_dmi_waits_for_di_and_adx_smoothing(self) -> None:
        indicator = PineDmi(di_length=2, adx_length=2)
        self.assertIsNone(indicator.update(11.0, 9.0, 10.0))
        self.assertIsNone(indicator.update(12.0, 10.0, 11.0))
        self.assertIsNone(indicator.update(13.0, 11.0, 12.0))
        self.assertEqual(indicator.update(14.0, 12.0, 13.0), 100.0)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = TripleSupertrendWithEmaAndAdxStrategyConfig(**strategy)
        self.assertEqual(str(config.instrument_id), strategy["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 12, config.ema_length)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy["bar_type"])

    def test_local_discovery_resolves_exact_classes(self) -> None:
        descriptor = resolve_strategy(
            "triple_supertrend_with_ema_and_adx",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(descriptor)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.triple_supertrend_with_ema_and_adx import strategy as _module
from strategies.triple_supertrend_with_ema_and_adx.strategy import TripleSupertrendWithEmaAndAdxStrategy as _Strategy
from strategies.triple_supertrend_with_ema_and_adx.strategy import TripleSupertrendWithEmaAndAdxStrategyConfig as _Config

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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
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
    assert event["strategy_slug"] == "triple-supertrend-with-ema-and-adx"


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
    for name in called:
        assert hasattr(_Strategy, name), name


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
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
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["required_leverage"] == strategy.config.leverage
    # Source sizing mapping.
    c = strategy.config
    assert c.order_fraction * c.initial_capital * c.leverage == pytest.approx(1.0 * 75.13)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    assert c.max_equivalent_leverage >= c.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    if "stop_loss_pct" in definitions:
        assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    for entry in manifest["limitations"] + manifest["capabilities"]:
        assert len(entry) <= 256


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"
_STUB_DEFAULTS: dict = {}
_BIND_EXTRA: tuple = ()


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, *a, **k: calls.append(("enter", side)),
    )
    for key, value in {**_STUB_DEFAULTS, **extra}.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "on_position_closed",
                 "_stop_hit", "_take_profit_hit", *_BIND_EXTRA, *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _sig(long=False, short=False, exit_long=False, exit_short=False):
    return {"long": long, "short": short, "exit_long": exit_long, "exit_short": exit_short}


_LONG, _SHORT, _NONE = _sig(long=True), _sig(short=True), _sig()


def _sbar():
    return _mbar(high=101.0, low=99.0, close=100.0)


def _s(signal=_NONE, **kw):
    stub, calls, live = _stub(**kw)
    stub.signal = signal
    stub._signals = lambda *a, **k: stub.signal
    return stub, calls, live


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=_LONG)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.BUY)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(signal=_LONG, long=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_LONG, pending=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls)


_PCT = float(_v3_preset()["strategy"]["stop_loss_pct"])


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=101.0, low=100.0 - _PCT + 0.01, close=100.0))
    assert calls == []
    stub.signal = _LONG
    _Strategy.on_bar(stub, _mbar(high=101.0, low=100.0 - _PCT, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _sbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _sbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.5, low=200.0 - 2 * _PCT + 0.01, close=200.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.5, low=200.0 - 2 * _PCT, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_short_stop_at_exact_boundary():
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _mbar(high=100.0 + _PCT - 0.01, low=99.0, close=100.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0 + _PCT, low=99.0, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=_LONG, short=True)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())  # flat but an order is pending -> no entry
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)


def test_short_signal_when_flat_enters_short():
    stub, calls, _ = _s(signal=_SHORT)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.SELL)]


def test_exit_signal_closes_reduce_only_without_entry():
    stub, calls, _ = _s(signal=_sig(exit_long=True), long=True)
    _Strategy.on_bar(stub, _sbar())
    assert ("close", True) in calls and not _entries(calls)


if __name__ == "__main__":
    unittest.main()
