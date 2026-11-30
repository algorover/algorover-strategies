import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.opening_bell_hl_trail_bracket_flip import (
    OpeningBellHlTrailBracketFlip,
    OpeningBellHlTrailBracketFlipConfig,
)

BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL")


def _make_bar(
    close: float,
    *,
    hour: int,
    minute: int,
    day: int = 1,
    high: float | None = None,
    low: float | None = None,
) -> Bar:
    ts = int(datetime(2026, 1, day, hour, minute, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    hi = high if high is not None else close + 2.0
    lo = low if low is not None else close - 2.0
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = OpeningBellHlTrailBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = OpeningBellHlTrailBracketFlip(config)
        self.assertEqual(strategy.config.bell_hour, 13)

    def test_advance_warmup_path(self):
        config = OpeningBellHlTrailBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = OpeningBellHlTrailBracketFlip(config)
        price = 3000.0
        strategy._advance(
            _make_bar(price, hour=13, minute=30, high=price + 10, low=price - 10),
            trade=False,
        )
        for minute in (35, 40, 45):
            strategy._advance(_make_bar(price, hour=13, minute=minute), trade=False)
        strategy._advance(
            _make_bar(price + 20, hour=13, minute=50, high=price + 25),
            trade=False,
        )
        self.assertIsNotNone(strategy._bell_high)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.opening_bell_hl_trail_bracket_flip import strategy as _module
from strategies.opening_bell_hl_trail_bracket_flip.strategy import OpeningBellHlTrailBracketFlip as _Strategy
from strategies.opening_bell_hl_trail_bracket_flip.strategy import OpeningBellHlTrailBracketFlipConfig as _Config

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
    assert event["strategy_slug"] == "opening-bell-hl-trail-bracket-flip"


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
    {'trailing_stop_pct': 0.001},
    {'take_profit_pct': 0.001},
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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- percent exits, latch and restart ------------------------------------------------

from datetime import datetime as _dt, timezone as _tz
from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _ostub(*, long=False, short=False, avg=100.0, record=True, pending=False):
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
        _exit_pending=False, _session_date=None, _bell_high=None, _bell_low=None,
        _trade_taken_today=False, _stop_price=0.0, _take_profit_price=0.0, _trail_stop=0.0,
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), True)[1]
    for name in ("_advance", "_ensure_exits", "_latch_exit", "_has_pending", "_reset_session", "_clear_exits"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _obar(close, *, hour=14, minute=0, high=None, low=None, day=2):
    ts = int(_dt(2026, 1, day, hour, minute, tzinfo=_tz.utc).timestamp() * 1_000_000_000)
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(high=f(high if high is not None else close), low=f(low if low is not None else close),
               close=f(close), ts_event=ts)


def _bell(stub):
    stub._advance(_obar(100.0, hour=13, minute=30, high=101.0, low=99.0), trade=True)


def test_breakout_enters_once_and_fixes_percent_exits():
    stub, calls, _ = _ostub()
    _bell(stub)
    stub._advance(_obar(102.0), trade=True)
    assert calls == [("enter", _Side.BUY)]
    assert stub._stop_price == pytest.approx(102.0 * 0.99)
    stub._advance(_obar(102.0, minute=5), trade=True)
    assert calls == [("enter", _Side.BUY)]  # one trade per session day


def test_stop_latches_reduce_only_close_until_flat():
    stub, calls, state = _ostub(long=True, avg=100.0)
    stub._stop_price, stub._take_profit_price, stub._trail_stop = 99.0, 100.3, 98.0
    stub._advance(_obar(99.5, low=99.0), trade=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub._advance(_obar(99.5, minute=5), trade=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._advance(_obar(99.5, minute=10), trade=True)
    assert not stub._exit_pending and stub._stop_price == 0.0


def test_short_stop():
    stub, calls, _ = _ostub(short=True, avg=100.0)
    stub._stop_price, stub._take_profit_price, stub._trail_stop = 101.0, 99.7, 102.0
    stub._advance(_obar(100.5, high=101.0), trade=True)
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_exits_from_avg_px_open_before_bell():
    stub, calls, _ = _ostub(long=True, avg=200.0)
    stub._advance(_obar(199.0, hour=3, low=198.1), trade=True)
    assert calls == []
    assert stub._stop_price == pytest.approx(198.0) and stub._take_profit_price == pytest.approx(200.6)
    stub._advance(_obar(199.0, hour=3, minute=5, low=198.0), trade=True)
    assert calls == [("cancel",), ("close", True)]


def test_date_roll_rebuilds_cleared_exits_from_avg_px_open():
    stub, calls, _ = _ostub(long=True, avg=100.0)
    stub._session_date = _dt(2026, 1, 1).date()
    stub._stop_price, stub._take_profit_price = 95.0, 130.0
    stub._advance(_obar(99.8, hour=0, low=99.5, day=2), trade=True)
    assert stub._stop_price == pytest.approx(99.0) and calls == []


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _ostub(long=True, record=False)
    stub._advance(_obar(100.0, hour=3), trade=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _ostub(pending=True)
    _bell(stub)
    stub._advance(_obar(102.0), trade=True)
    assert calls == []
