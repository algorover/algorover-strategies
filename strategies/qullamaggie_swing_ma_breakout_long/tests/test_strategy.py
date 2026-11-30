import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.qullamaggie_swing_ma_breakout_long import (
    QullamaggieSwingMaBreakoutLong,
    QullamaggieSwingMaBreakoutLongConfig,
)


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("15"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_defaults(self) -> None:
        config = QullamaggieSwingMaBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.pivot_left, 3)
        self.assertTrue(config.use_ma_filter)

    def test_advance_warms_pivot_and_ma_path(self) -> None:
        strategy = QullamaggieSwingMaBreakoutLong(
            QullamaggieSwingMaBreakoutLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                ma1_length=3,
                ma2_length=3,
                ma3_length=3,
                stop_lookback=2,
            )
        )
        state = None
        close = 100.0
        for i in range(20):
            close += 0.5
            state = strategy._advance(_bar(close + 1, close - 1, close, i + 1), trade=True)
        if state is not None:
            self.assertIn("buy_conditions", state)
            self.assertIn("trail_ma", state)

    def test_breakout_crossover_uses_previous_high(self) -> None:
        strategy = QullamaggieSwingMaBreakoutLong(
            QullamaggieSwingMaBreakoutLongConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                ma1_length=3,
                ma2_length=3,
                ma3_length=3,
                stop_lookback=2,
                use_ma_filter=False,
            )
        )
        for i in range(10):
            strategy._advance(_bar(100 + i, 99 + i, 100 + i, i + 1), trade=False)
        strategy._buy_level = 105.0
        strategy._prev_high = 104.0
        strategy._prev_low = 103.0
        strategy._prev_close = 104.0
        state = strategy._advance(_bar(106.0, 104.5, 105.5, 11), trade=True)
        self.assertIsNotNone(state)
        assert state is not None
        self.assertTrue(state["buy_conditions"])
        self.assertLessEqual(104.0, state["buy_level"])
        self.assertGreater(106.0, state["buy_level"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.qullamaggie_swing_ma_breakout_long import strategy as _module
from strategies.qullamaggie_swing_ma_breakout_long.strategy import QullamaggieSwingMaBreakoutLong as _Strategy
from strategies.qullamaggie_swing_ma_breakout_long.strategy import QullamaggieSwingMaBreakoutLongConfig as _Config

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
    assert event["strategy_slug"] == "qullamaggie-swing-ma-breakout-long"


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


# --- swing stop, latch and restart ---------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _sstub(*, long=False, record=True, pending=False, in_position=None, stop=None):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [_NS(avg_px_open=100.0)] if long and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _in_position=long if in_position is None else in_position,
        _stop_level=stop, _prev_high=99.0, _prev_low=None, _prev_close=None,
    )
    stub._enter = lambda side, price: (calls.append(("enter", side)), True)[1]
    for name in ("on_bar", "_missing_stop_state", "_latch_exit", "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def _run(stub, bar=None, *, buy_level=None, stop_level=95.0):
    levels = {"buy_level": buy_level, "buy_conditions": buy_level is not None,
              "stop_level": stop_level, "trail_ma": None, "prev_close": 100.0}
    stub._advance = lambda b, trade: levels
    stub.on_bar(bar or _vbar())


def test_breakout_enters_and_records_swing_stop():
    stub, calls, _ = _sstub()
    _run(stub, _vbar(high=101.0), buy_level=100.0, stop_level=95.0)
    assert calls == [("enter", _Side.BUY)]
    assert stub._in_position and stub._stop_level == 95.0


def test_rejected_entry_does_not_record_position_state():
    stub, calls, _ = _sstub()
    stub._enter = lambda side, price: False
    _run(stub, _vbar(high=101.0), buy_level=100.0)
    assert not stub._in_position and stub._stop_level is None


def test_pending_order_blocks_entry():
    stub, calls, _ = _sstub(pending=True)
    _run(stub, _vbar(high=101.0), buy_level=100.0)
    assert calls == []


def test_swing_stop_latches_reduce_only_close():
    stub, calls, state = _sstub(long=True, stop=95.0)
    _run(stub, _vbar(low=95.01))
    assert calls == []
    _run(stub, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    _run(stub, _vbar(high=101.0), buy_level=100.0)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, _vbar(high=101.0), buy_level=100.0)
    assert not stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    _run(stub, _vbar(high=101.0), buy_level=100.0)
    assert calls[-1] == ("enter", _Side.BUY)


def test_restart_without_stop_state_is_closed():
    stub, calls, _ = _sstub(long=True, in_position=False, stop=None)
    stub._advance = lambda b, trade: None  # even before indicators are warm
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _sstub(long=True, record=False, stop=95.0)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
