import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_rsi_hl_stop_flip import MacdRsiHlStopFlip, MacdRsiHlStopFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MacdRsiHlStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.rsi_threshold, 50.0)

    def test_advance_numeric_path(self) -> None:
        strategy = MacdRsiHlStopFlip(
            MacdRsiHlStopFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                fast_length=3,
                slow_length=5,
                signal_length=3,
                rsi_length=5,
                stop_lookback=3,
            ),
        )
        bar_type = strategy.signal_bar_type
        price = 50000.0
        for index in range(30):
            close = price + index * 20
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{close + 500:.2f}"),
                low=Price.from_str(f"{price - 500:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100.0"),
                ts_event=index * 86_400_000_000_000,
                ts_init=index * 86_400_000_000_000,
            )
            result = strategy._advance(bar, trade=True)
            if index >= 10:
                self.assertIsNot(result, None)
            price += 15.0


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.macd_rsi_hl_stop_flip import strategy as _module
from strategies.macd_rsi_hl_stop_flip.strategy import MacdRsiHlStopFlip as _Strategy
from strategies.macd_rsi_hl_stop_flip.strategy import MacdRsiHlStopFlipConfig as _Config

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
    assert event["strategy_slug"] == "macd-rsi-hl-stop-flip"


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
    {'entry_stop_loss_pct': 0.05},
    {'stop_loss_pct': 1e-05},
    {'stop_loss_pct': 1.0},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["entry_stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- stops, latch and reversal --------------------------------------------------------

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
        _exit_pending=False, _deferred_entry=None, _deferred_stop=0.0, _stop_price=0.0,
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), True)[1]
    for name in ("_risk_exit_hit", "_latch_exit", "_is_flat", "_has_pending", "on_bar", "_open",
                 "_flip", "on_position_closed"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=0)


def _run(stub, direction, bar=None, stops=(95.0, 105.0)):
    stub._advance = lambda b, trade: (direction == 1, direction == -1, stops[0], stops[1])
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters_with_rolling_stop():
    stub, calls, _ = _stub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)] and stub._stop_price == 95.0


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(short=True)
    stub._stop_price = 110.0
    _run(stub, 1)
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    state.update(short=False, positions=[])
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY) and stub._stop_price == 95.0


def test_rolling_stop_latches_reduce_only_close():
    stub, calls, state = _stub(long=True)
    stub._stop_price = 99.0
    _run(stub, 0, _vbar(low=99.01), stops=(99.0, 105.0))
    assert calls == [] and stub._stop_price == 99.0
    _run(stub, 1, _vbar(low=99.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_entry_stop_from_actual_fill_without_rolling_stop():
    stub, calls, _ = _stub(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=109.99), stops=(0.0, 0.0))
    assert calls == []
    _run(stub, 0, _vbar(high=110.0), stops=(0.0, 0.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_uses_avg_px_open_entry_stop():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _run(stub, 0, _vbar(high=201.0, low=180.01, close=190.0), stops=(0.0, 0.0))
    assert calls == []
    _run(stub, 0, _vbar(high=201.0, low=180.0, close=190.0), stops=(0.0, 0.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True)
    _run(stub, 1)
    assert calls == []
