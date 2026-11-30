import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ut_bot_trend_ema_bracket_flip import (
    UtBotTrendEmaBracketFlip,
    UtBotTrendEmaBracketFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = UtBotTrendEmaBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            long_atr_period=3,
            short_atr_period=3,
            signal_ema_length=3,
            trend_ema_length=3,
            use_heikin_ashi=False,
        )
        self.strategy = UtBotTrendEmaBracketFlip(self.config)
        self.strategy._trend_ema_value = 50000.0

    def test_config_constructs(self) -> None:
        self.assertFalse(self.config.use_heikin_ashi)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(35):
            close += 200.0 if index % 2 else -100.0
            bar = _bar(self.bar_type, close + 500.0, close - 500.0, close, index)
            self.strategy._advance(bar, trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.ut_bot_trend_ema_bracket_flip import strategy as _module
from strategies.ut_bot_trend_ema_bracket_flip.strategy import UtBotTrendEmaBracketFlip as _Strategy
from strategies.ut_bot_trend_ema_bracket_flip.strategy import UtBotTrendEmaBracketFlipConfig as _Config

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
    assert event["strategy_slug"] == "ut-bot-trend-ema-bracket-flip"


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
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"sl_pct": 0.05},
    {"sl_pct": 100.0},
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
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy notional_fraction 0.3 -> leverage x order_fraction.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert "notional_fraction" not in preset["strategy"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["sl_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

_INSTR = "X-PERP.BINANCE"
_NONE = (False, False)


def _mbar(high=100.1, low=99.9, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=_NONE, armed=True):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", trend_bar_type="TT", instrument=object(),
        config=_NS(instrument_id=_INSTR, tp1_pct=0.5, tp2_pct=1.0, sl_pct=1.0, trade_type="Both"),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _stop_price=0.0, _tp1_price=0.0, _tp2_price=0.0, _tp1_done=False, _bracket_side=None,
        _advance=lambda *a, **kw: live["signal"],
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_bracket_hit", "_latch_exit", "_is_flat", "_open", "_arm_brackets", "_clear_brackets"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    if armed and (long or short):
        stub._arm_brackets(entry=avg, long=long)
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters_and_arms_bracket():
    stub, calls, _ = _stub(signal=(False, True))
    _Strategy.on_bar(stub, _mbar())
    assert _entries(calls) == [("enter", _Side.SELL, 100.0)]
    assert stub._stop_price == pytest.approx(101.0) and stub._tp2_price == pytest.approx(99.0)


def test_trade_type_filter_blocks_disallowed_side():
    stub, calls, _ = _stub(signal=(False, True))
    stub.config.trade_type = "Buy Only"
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry == (_Side.BUY, 100.0)
    live["pending"] = True
    _flat(live)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert _entries(calls) == [("enter", _Side.BUY, 100.0)]


def test_stop_leg_latches_reduce_only_close_without_entry():
    stub, calls, live = _stub(long=True, signal=(False, True))
    _Strategy.on_bar(stub, _mbar(low=99.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._deferred_entry is None
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    live["signal"] = _NONE
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not _entries(calls)


def test_tp1_raises_stop_then_stop_exits():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_bar(stub, _mbar(high=100.5, low=100.2))
    assert calls == [] and stub._tp1_done and stub._stop_price == pytest.approx(100.5)
    _Strategy.on_bar(stub, _mbar(high=100.6, low=100.4))
    assert calls == [("cancel",), ("close", True)]


def test_tp2_target_closes_and_defers_same_bar_signal():
    stub, calls, live = _stub(short=True, signal=(False, True))
    _Strategy.on_bar(stub, _mbar(high=99.5, low=99.0, close=99.2))
    assert calls == [("close", True)] and stub._deferred_entry == (_Side.SELL, 99.2)
    assert not stub._exit_pending
    _flat(live)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert _entries(calls) == [("enter", _Side.SELL, 99.2)]


def test_restart_rebuilds_bracket_from_avg_px_open():
    stub, calls, _ = _stub(short=True, avg=200.0, armed=False)
    _Strategy.on_bar(stub, _mbar(high=201.9, low=200.5, close=201.0))
    assert calls == [] and stub._stop_price == pytest.approx(202.0)
    _Strategy.on_bar(stub, _mbar(high=202.0, low=200.5, close=201.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False, armed=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe", bt))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe", "BT"), ("unsubscribe", "TT")]


if __name__ == "__main__":
    unittest.main()
