from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies import ml_alerts_template as strategy_package
from strategies.ml_alerts_template.strategy import MlAlertsTemplateConfig
from strategies.ml_alerts_template.strategy import TradeLineState
from strategies.ml_alerts_template.strategy import source_signals


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class SignalRulesTest(unittest.TestCase):
    def test_source_long_signal_preserves_ema_atr_and_histogram_rules(self) -> None:
        signals = source_signals(
            open_price=101.0,
            high=103.0,
            low=100.0,
            close=102.0,
            ema=101.0,
            previous_ema=100.0,
            atr_basis=100.0,
            atr=2.0,
            histogram=1.0,
            previous_histogram=0.5,
            trade_exit_signals=True,
        )
        self.assertEqual(signals, (True, False, False, False))

    def test_source_short_reversal_rule_is_preserved(self) -> None:
        signals = source_signals(
            open_price=105.0,
            high=108.0,
            low=101.0,
            close=103.0,
            ema=101.0,
            previous_ema=100.0,
            atr_basis=104.0,
            atr=2.0,
            histogram=-1.0,
            previous_histogram=-0.5,
            trade_exit_signals=True,
        )
        self.assertEqual(signals, (False, False, True, False))

    def test_trade_line_suppresses_duplicate_direction_changes(self) -> None:
        state = TradeLineState()
        first = state.update(
            trade_up=True,
            trade_exit=False,
            trade_down=False,
            exit_short=False,
            trade_shorts=True,
            trade_exit_signals=True,
        )
        continuation = state.update(
            trade_up=True,
            trade_exit=False,
            trade_down=False,
            exit_short=False,
            trade_shorts=True,
            trade_exit_signals=True,
        )
        short = state.update(
            trade_up=False,
            trade_exit=True,
            trade_down=True,
            exit_short=False,
            trade_shorts=True,
            trade_exit_signals=True,
        )
        self.assertEqual((first, continuation, short), (1000, 1000, -1000))


class PackageContractTest(unittest.TestCase):
    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = MlAlertsTemplateConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            trade_shorts=True,
            trade_exit_signals=True,
            ema_length=10,
            reference_ema_length=200,
            atr_length=12,
            hist_fast_length=12,
            hist_slow_length=26,
            hist_signal_length=9,
            warmup_days=18,
        )
        self.assertEqual(
            (
                config.trade_shorts,
                config.trade_exit_signals,
                config.ema_length,
                config.reference_ema_length,
                config.atr_length,
                config.hist_fast_length,
                config.hist_slow_length,
                config.hist_signal_length,
            ),
            (True, True, 10, 200, 12, 12, 26, 9),
        )

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = dict(payload["strategy"])
        strategy["instrument_id"] = InstrumentId.from_str(strategy["instrument_id"])
        strategy["bar_type"] = BarType.from_str(strategy["bar_type"])
        config = MlAlertsTemplateConfig(**strategy)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.hist_fast_length, config.hist_slow_length)
        self.assertGreaterEqual(config.warmup_days * 12, config.reference_ema_length)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("ml_alerts_template")
        self.assertEqual(descriptor.strategy_cls.__name__, "MlAlertsTemplate")
        self.assertEqual(descriptor.config_cls.__name__, "MlAlertsTemplateConfig")

    def test_package_exports_exactly_one_strategy_and_config(self) -> None:
        self.assertEqual(
            strategy_package.__all__,
            ["MlAlertsTemplate", "MlAlertsTemplateConfig"],
        )

    def test_marketplace_keeps_assigned_identity(self) -> None:
        path = Path(__file__).parents[1] / "marketplace.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["slug"], "ml-alerts-template")
        self.assertRegex(payload["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.ml_alerts_template import strategy as _module
from strategies.ml_alerts_template.strategy import MlAlertsTemplate as _Strategy
from strategies.ml_alerts_template.strategy import MlAlertsTemplateConfig as _Config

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
    assert event["strategy_slug"] == "ml-alerts-template"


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


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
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
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.015013)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- trade line, risk exit, latch ---------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _tstub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT,
                 "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False,
    )
    stub._submit_entry = lambda side, price: calls.append(("enter", side))
    for name in ("on_bar", "_risk_gate", "_risk_exit_hit", "_latch_exit", "_is_flat",
                 "_has_pending_orders", "_reconcile_target"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _run(stub, target, bar=None):
    stub._process_bar = lambda b, trade: stub._reconcile_target(target, 100.0) if trade else None
    stub.on_bar(bar or _vbar())


def test_flat_target_enters():
    stub, calls, _ = _tstub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_opposite_target_closes_first_without_opening():
    stub, calls, _ = _tstub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _tstub(long=True, avg=100.0)
    _run(stub, 1, _vbar(low=95.01))
    assert calls == []
    _run(stub, 1, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _tstub(short=True, avg=100.0)
    _run(stub, -1, _vbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _tstub(long=True, record=False)
    _run(stub, 1)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _tstub(long=True, avg=200.0)
    _run(stub, 1, _vbar(high=201.0, low=190.01, close=195.0))
    assert calls == []
    _run(stub, 1, _vbar(high=201.0, low=190.0, close=195.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _tstub(pending=True)
    _run(stub, 1)
    assert calls == []
