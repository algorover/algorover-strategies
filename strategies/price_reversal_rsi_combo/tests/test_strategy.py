from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.price_reversal_rsi_combo.strategy import ComboSignalEngine
from strategies.price_reversal_rsi_combo.strategy import PriceReversalRsiComboStrategyConfig


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class ComboSignalEngineTest(unittest.TestCase):
    def test_matching_persistent_states_open_and_mismatch_closes(self) -> None:
        engine = ComboSignalEngine(
            stochastic_length=2,
            k_smoothing=1,
            d_length=2,
            reversal_level=50.0,
            rsi_length=2,
            oversold=30.0,
            overbought=70.0,
            reverse=False,
        )
        engine.reversal_state = 1
        engine.rsi_state = 1
        matching = engine.update(high=12.0, low=8.0, close=11.0)
        self.assertEqual(matching.direction, 1)
        engine.rsi_state = -1
        mismatched = engine.update(high=12.0, low=8.0, close=10.0)
        self.assertEqual(mismatched.direction, 0)

    def test_reverse_option_only_inverts_the_combined_direction(self) -> None:
        engine = ComboSignalEngine(
            stochastic_length=2,
            k_smoothing=1,
            d_length=2,
            reversal_level=50.0,
            rsi_length=2,
            oversold=30.0,
            overbought=70.0,
            reverse=True,
        )
        engine.reversal_state = -1
        engine.rsi_state = -1
        signal = engine.update(high=12.0, low=8.0, close=10.0)
        self.assertEqual(signal.direction, 1)

    def test_rsi_state_persists_between_threshold_events(self) -> None:
        engine = ComboSignalEngine(
            stochastic_length=2,
            k_smoothing=1,
            d_length=2,
            reversal_level=50.0,
            rsi_length=2,
            oversold=30.0,
            overbought=70.0,
            reverse=False,
        )
        engine.update(high=10.0, low=9.0, close=9.0)
        engine.update(high=11.0, low=9.0, close=10.0)
        overbought = engine.update(high=12.0, low=10.0, close=11.0)
        self.assertEqual(overbought.rsi_state, 1)
        persistent = engine.update(high=12.0, low=10.0, close=11.0)
        self.assertEqual(persistent.rsi_state, 1)


class PackageContractTest(unittest.TestCase):
    def test_source_defaults_are_representable_by_explicit_config(self) -> None:
        config = PriceReversalRsiComboStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            stochastic_length=14,
            k_smoothing=1,
            d_length=3,
            reversal_level=50.0,
            rsi_length=12,
            oversold=30.0,
            overbought=70.0,
            reverse=False,
        )
        self.assertEqual(config.stochastic_length, 14)
        self.assertEqual(config.k_smoothing, 1)
        self.assertEqual(config.d_length, 3)
        self.assertEqual(config.reversal_level, 50.0)
        self.assertEqual(config.rsi_length, 12)
        self.assertEqual(config.oversold, 30.0)
        self.assertEqual(config.overbought, 70.0)
        self.assertFalse(config.reverse)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = PriceReversalRsiComboStrategyConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.overbought, config.oversold)
        required_bars = config.stochastic_length + config.k_smoothing + config.d_length - 2
        self.assertGreaterEqual(config.warmup_days * 1440, required_bars)

    def test_local_discovery_resolves_public_classes(self) -> None:
        descriptor = resolve_strategy("price_reversal_rsi_combo")
        self.assertIs(descriptor.config_cls, PriceReversalRsiComboStrategyConfig)
        self.assertEqual(descriptor.strategy_cls.__name__, "PriceReversalRsiComboStrategy")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.price_reversal_rsi_combo import strategy as _module
from strategies.price_reversal_rsi_combo.strategy import PriceReversalRsiComboStrategy as _Strategy
from strategies.price_reversal_rsi_combo.strategy import PriceReversalRsiComboStrategyConfig as _Config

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
    assert event["strategy_slug"] == "price-reversal-rsi-combo"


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
    {'order_fraction': 0.001},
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


# --- exits, latch and reversal ---------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False,
    )
    stub._submit_entry = lambda side, price: calls.append(("enter", side))
    for name in ("_risk_exit_hit", "_latch_exit", "_is_flat", "_has_pending_orders", "_process_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _run(stub, direction, bar=None):
    stub.signal = _NS(update=lambda **kw: _NS(direction=direction))
    stub._process_bar(bar or _vbar(), allow_orders=True)


def test_flat_signal_enters():
    stub, calls, _ = _stub()
    _run(stub, -1)
    assert calls == [("enter", _Side.SELL)]


def test_opposite_signal_only_closes_and_does_not_open():
    stub, calls, _ = _stub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]


def test_disagreement_closes_without_latch():
    stub, calls, _ = _stub(long=True)
    _run(stub, 0)
    assert calls == [("close", True)] and not stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _run(stub, 1)
    assert calls == []


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _stub(long=True, avg=100.0)
    _run(stub, 1, _vbar(low=98.01))
    assert calls == []
    _run(stub, 1, _vbar(low=98.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _stub(short=True, avg=100.0)
    _run(stub, -1, _vbar(high=102.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub, 1)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _run(stub, 1, _vbar(low=196.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, 1, _vbar(low=196.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_order_fraction_maps_fixed_one_unit_at_median_close():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(75.065, rel=1e-3)


def test_stop_cancels_and_closes_reduce_only():
    calls = []
    stub = _NS(config=_NS(instrument_id=_INSTRUMENT), signal_bar_type="BT",
               cancel_all_orders=lambda i: calls.append(("cancel",)),
               close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
               unsubscribe_bars=lambda b: calls.append(("unsub",)))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsub",)]
