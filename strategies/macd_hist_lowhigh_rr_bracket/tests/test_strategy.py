import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_hist_lowhigh_rr_bracket import MacdHistLowhighRrBracket, MacdHistLowhighRrBracketConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(i: int, close: float) -> Bar:
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 100:.2f}"),
        high=Price.from_str(f"{close + 200:.2f}"),
        low=Price.from_str(f"{close - 200:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.00"),
        ts_event=i,
        ts_init=i,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MacdHistLowhighRrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(MacdHistLowhighRrBracket(config).config.macd_fast, 12)

    def test_advance_smoke(self) -> None:
        config = MacdHistLowhighRrBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = MacdHistLowhighRrBracket(config)
        n_bars = min(3000, config.warmup_days * 1)
        price = 50000.0
        for i in range(n_bars):
            price += (i % 9 - 4) * 150.0
            strategy._advance(_bar(i, price), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.macd_hist_lowhigh_rr_bracket import strategy as _module
from strategies.macd_hist_lowhigh_rr_bracket.strategy import MacdHistLowhighRrBracket as _Strategy
from strategies.macd_hist_lowhigh_rr_bracket.strategy import MacdHistLowhighRrBracketConfig as _Config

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
    assert event["strategy_slug"] == "macd-hist-lowhigh-rr-bracket"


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
    {'leverage': 0.5},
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
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- Behaviour: entries, loss exit latch, restart and reversal --------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"
_LONG = (True, False)
_SHORT = (False, True)
_NONE = (False, False)


def _behaviour_stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    fields = {k: getattr(full, k) for k in full.__struct_fields__}
    fields.update(instrument_id=_INSTRUMENT, bar_type="BT")
    stub = _NS(
        id="S-1", config=_NS(**fields), instrument=_NS(multiplier=1.0), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only=False: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    for key, value in {"_lows": [98.0, 97.0, 99.0], "_highs": [101.0, 103.0, 102.0], "_stop_price": 0.0, "_take_profit_price": 0.0}.items():
        setattr(stub, key, value)
    stub._enter = lambda side, price, *a, **k: calls.append(("enter", side)) or True
    for name in ['_bracket_hit', '_clear_brackets', '_has_pending', '_latch_exit', 'on_bar']:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _run(stub, signals, bar=None):
    stub._advance = lambda b, trade=True: signals
    stub.on_bar(bar or _vbar())


def _flat(state):
    state.update(long=False, short=False, positions=[])


def test_flat_signal_enters():
    stub, calls, _ = _behaviour_stub()
    _run(stub, _LONG)
    assert calls == [("enter", _Side.BUY)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _behaviour_stub(pending=True)
    _run(stub, _LONG)
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_position_without_record_is_closed_by_latch():
    stub, calls, _ = _behaviour_stub(long=True, record=False)
    _run(stub, _NONE)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_entry_records_source_brackets():
    stub, calls, _ = _behaviour_stub()
    _run(stub, _LONG)
    assert calls == [("enter", _Side.BUY)]
    assert stub._stop_price == 97.0 and stub._take_profit_price == pytest.approx(100.0 + 3.0 * 1.5)
    stub, calls, _ = _behaviour_stub()
    _run(stub, _SHORT)
    assert calls == [("enter", _Side.SELL)]
    assert stub._stop_price == 103.0 and stub._take_profit_price == pytest.approx(100.0 - 3.0 * 1.5)


def test_bracket_stop_latches_and_blocks_entry_while_positioned():
    stub, calls, state = _behaviour_stub(long=True)
    stub._stop_price, stub._take_profit_price = 95.0, 110.0
    _run(stub, _LONG, _vbar(low=95.01))
    assert calls == []
    _run(stub, _LONG, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, _LONG)
    assert not [c for c in calls if c[0] == "enter"]


def test_short_bracket_stop():
    stub, calls, _ = _behaviour_stub(short=True)
    stub._stop_price, stub._take_profit_price = 105.0, 90.0
    _run(stub, _NONE, _vbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]
