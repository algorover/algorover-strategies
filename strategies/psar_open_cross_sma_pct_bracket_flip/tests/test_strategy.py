import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.psar_open_cross_sma_pct_bracket_flip import (
    PsarOpenCrossSmaPctBracketFlip,
    PsarOpenCrossSmaPctBracketFlipConfig,
)


def _bar(bar_type: BarType, open_: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 40:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 40:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("8.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = PsarOpenCrossSmaPctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            sma_length=5,
            warmup_days=20,
        )
        self.strategy = PsarOpenCrossSmaPctBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.take_profit_pct, 0.5)

    def test_advance_numeric_path(self) -> None:
        price = 51000.0
        for index in range(35):
            open_px = price
            price += 90.0 if index % 2 == 0 else -30.0
            result = self.strategy._advance(
                _bar(self.bar_type, open_px, price, index + 1),
                trade=False,
            )
            if index < 12:
                self.assertIsNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.psar_open_cross_sma_pct_bracket_flip import strategy as _module
from strategies.psar_open_cross_sma_pct_bracket_flip.strategy import PsarOpenCrossSmaPctBracketFlip as _Strategy
from strategies.psar_open_cross_sma_pct_bracket_flip.strategy import PsarOpenCrossSmaPctBracketFlipConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "psar-open-cross-sma-pct-bracket-flip"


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
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.001},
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
    # Source sizing mapping: notional_fraction 0.3 at leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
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


# --- exits, latch, reversal and restart ---------------------------------------------

_INSTRUMENT = "X.BINANCE"


def _gstub(*, long=False, short=False, avg=100.0, record=True, pending=False, **attrs):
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
    for key, value in attrs.items():
        setattr(stub, key, value)
    stub._qty = lambda price: calls.append(("enter",)) or 1.0
    stub.submit_order = lambda order: calls.append(("submit", order.side))
    stub.order_factory = _NS(market=lambda instrument_id, order_side, quantity: _NS(side=order_side))
    for name, member in vars(_Strategy).items():
        if callable(member) and not name.startswith("__") and name not in (
            "_qty", "on_start", "on_stop", "on_reset",
        ):
            setattr(stub, name, _MethodType(member, stub))
    return stub, calls, state


def _entries(calls):
    return [c[1] for c in calls if c[0] == "submit"]


def _vbar(high=100.5, low=99.5, close=100.0, open_=100.0, ts=0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts, ts_init=ts)


def _gstub(_base=_gstub, **kw):
    stub, calls, state = _base(**kw)
    stub._take_profit = None
    stub._stop_loss = None
    return stub, calls, state


def _run(stub, direction, bar=None):
    stub._advance = lambda b, **kw: {"long": direction == 1, "short": direction == -1}
    stub.on_bar(bar or _vbar(high=100.1, low=99.9))


def test_entry_sets_signal_price_bracket_and_take_profit_exits():
    stub, calls, state = _gstub()
    _run(stub, 1, _vbar(high=100.1, low=99.9, open_=100.0))
    assert _entries(calls) == [_Side.BUY]
    cfg = _v3_config()
    assert stub._take_profit == pytest.approx(100.0 * (1 + cfg.take_profit_pct / 100))
    assert stub._stop_loss == pytest.approx(100.0 * (1 - cfg.stop_loss_pct / 100))
    state.update(long=True, positions=[_NS(avg_px_open=100.0)])
    calls.clear()
    _run(stub, 0, _vbar(high=stub._take_profit, low=99.9))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def _stop_low(avg=100.0):
    return avg * (100.0 - _v3_config().stop_loss_pct) / 100.0


def test_flat_signal_enters():
    stub, calls, _ = _gstub()
    _run(stub, 1)
    assert _entries(calls) == [_Side.BUY]


def test_pending_order_blocks_entry():
    stub, calls, _ = _gstub(pending=True)
    _run(stub, 1)
    assert not _entries(calls)


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _gstub(long=True, avg=100.0)
    _run(stub, 0, _vbar(high=100.1, low=_stop_low() + 0.01))
    assert calls == []
    _run(stub, 1, _vbar(high=100.1, low=_stop_low()))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, short=False, positions=[], pending=True)
    _run(stub, 1)
    assert stub._exit_pending and not _entries(calls)
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and _entries(calls) == [_Side.BUY]


def test_short_stop_loss():
    stub, calls, _ = _gstub(short=True, avg=100.0)
    high = 100.0 * (100.0 + _v3_config().stop_loss_pct) / 100.0
    _run(stub, 0, _vbar(high=high, low=99.9, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _gstub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(long=False, short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert _entries(calls) == [_Side.BUY]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _gstub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _gstub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=_stop_low(200.0) + 0.5, high=200.5, close=200.0, open_=200.0))
    assert calls == []
    _run(stub, 0, _vbar(low=_stop_low(200.0), high=200.5, close=200.0, open_=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _gstub(long=True)
    _run(stub, 1)
    assert calls == []

if __name__ == "__main__":
    unittest.main()
