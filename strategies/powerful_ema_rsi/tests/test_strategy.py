import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
import strategies.powerful_ema_rsi as package
from strategies.powerful_ema_rsi import PowerfulEmaRsi, PowerfulEmaRsiConfig
from strategies.powerful_ema_rsi.strategy import _PineRsi, signal_side


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class PackageTests(unittest.TestCase):
    def test_package_exports_and_discovery(self) -> None:
        self.assertEqual(package.__all__, ["PowerfulEmaRsi", "PowerfulEmaRsiConfig"])
        self.assertIsNotNone(resolve_strategy("powerful_ema_rsi"))

    def test_source_defaults_construct_explicitly(self) -> None:
        config = PowerfulEmaRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            rsi_length=14,
            demand_zone=True,
            supply_zone=True,
            order_fraction=1.0,
            warmup_days=60,
        )
        strategy = PowerfulEmaRsi(config)
        self.assertEqual(int(strategy.config.rsi_length), 14)
        self.assertTrue(strategy.config.demand_zone)
        self.assertTrue(strategy.config.supply_zone)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = PowerfulEmaRsiConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **values,
        )
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertGreaterEqual(config.warmup_days, 50)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertLessEqual(config.max_total_exposure_fraction, 1.0)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(bar_type))

    def test_signal_conditions_and_direction_switches(self) -> None:
        self.assertEqual(
            signal_side(101.0, 100.0, 56.0, demand_zone=True, supply_zone=True),
            OrderSide.BUY,
        )
        self.assertEqual(
            signal_side(99.0, 100.0, 44.0, demand_zone=True, supply_zone=True),
            OrderSide.SELL,
        )
        self.assertIsNone(
            signal_side(101.0, 100.0, 56.0, demand_zone=False, supply_zone=True)
        )
        self.assertIsNone(
            signal_side(99.0, 100.0, 44.0, demand_zone=True, supply_zone=False)
        )

    def test_signal_thresholds_are_strict(self) -> None:
        self.assertIsNone(
            signal_side(101.0, 100.0, 55.0, demand_zone=True, supply_zone=True)
        )
        self.assertIsNone(
            signal_side(99.0, 100.0, 45.0, demand_zone=True, supply_zone=True)
        )
        self.assertIsNone(
            signal_side(100.0, 100.0, 60.0, demand_zone=True, supply_zone=True)
        )

    def test_rsi_uses_wilder_seed_and_extremes(self) -> None:
        rising = _PineRsi(3)
        values = [rising.update(value) for value in (1.0, 2.0, 3.0, 4.0)]
        self.assertEqual(values, [None, None, None, 100.0])
        falling = _PineRsi(3)
        values = [falling.update(value) for value in (4.0, 3.0, 2.0, 1.0)]
        self.assertEqual(values, [None, None, None, 0.0])

    def test_invalid_order_fraction_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "order_fraction"):
            PowerfulEmaRsi(
                PowerfulEmaRsiConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
                    ),
                    order_fraction=1.1,
                )
            )



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.powerful_ema_rsi import strategy as _module
from strategies.powerful_ema_rsi.strategy import PowerfulEmaRsi as _Strategy
from strategies.powerful_ema_rsi.strategy import PowerfulEmaRsiConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "powerful-ema-rsi"


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


def _v3_config(**overrides):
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
        result = _Strategy._quantity(stub, 100.0)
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
    assert event["strategy_slug"] == _SLUG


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
    {"max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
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
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy notional_fraction 1.0 at the original venue leverage 1 (not raised).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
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
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert profile["shorting_supported"] is True


# --- exits, latch, reversal and restart ---------------------------------------------

_INSTRUMENT = "X.BINANCE"


def _gstub(*, long=False, short=False, avg=100.0, record=True, pending=False):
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
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, *a, **k: (calls.append(("enter", side)), True)[1]
    for name in ("_risk_exit_hit", "_flip", "on_position_closed", "_latch_exit", "_is_flat",
                 "_has_pending", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _run(stub, signal, bar=None):
    stub._advance = lambda b: signal
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters():
    stub, calls, _ = _gstub()
    _run(stub, OrderSide.SELL)
    assert calls == [("enter", OrderSide.SELL)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _gstub(pending=True)
    _run(stub, OrderSide.BUY)
    assert calls == []


def test_same_side_signal_does_not_add():
    stub, calls, _ = _gstub(long=True)
    _run(stub, OrderSide.BUY)
    assert calls == []


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _gstub(long=True, avg=100.0)
    _run(stub, None, _vbar(low=90.01))
    assert calls == []
    _run(stub, OrderSide.BUY, _vbar(low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    _run(stub, OrderSide.BUY)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, OrderSide.BUY)
    assert not stub._exit_pending and calls[-1] == ("enter", OrderSide.BUY)


def test_short_stop_loss():
    stub, calls, _ = _gstub(short=True, avg=100.0)
    _run(stub, None, _vbar(high=110.0, low=99.9))
    assert calls == [("cancel",), ("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _gstub(short=True)
    _run(stub, OrderSide.BUY)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == OrderSide.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache -> no entry
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state.update(long=False, short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _gstub(long=True, record=False)
    _run(stub, None)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _gstub(long=True, avg=200.0)
    _run(stub, None, _vbar(low=180.5, high=200.5, close=200.0))
    assert calls == []
    _run(stub, None, _vbar(low=180.0, high=200.5, close=200.0))
    assert calls == [("cancel",), ("close", True)]
