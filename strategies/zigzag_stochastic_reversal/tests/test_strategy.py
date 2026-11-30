import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.discovery import resolve_strategy
from strategies.zigzag_stochastic_reversal import (
    ZigzagStochasticReversal,
    ZigzagStochasticReversalConfig,
)


def _bar(open_price: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        open=Price.from_str(f"{open_price:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


def _config(**overrides) -> ZigzagStochasticReversalConfig:
    values = {
        "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
    }
    values.update(overrides)
    return ZigzagStochasticReversalConfig(**values)


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = _config(
            percent_method="MANUAL",
            manual_reversal_percent=0.25,
            percent_multiplier=1.0,
            stochastic_k_length=9,
            stochastic_k_smoothing=3,
            stop_loss_ticks=100,
            take_profit_ticks=300,
        )
        strategy = ZigzagStochasticReversal(config)
        self.assertAlmostEqual(strategy._reversal_fraction(100.0, None), 0.0025)

    def test_zigzag_preserves_same_bar_branch_order(self):
        strategy = ZigzagStochasticReversal(_config())
        strategy._update_zigzag(101.0, 99.0, 100.0, 0.0025)
        strategy._update_zigzag(102.0, 98.0, 100.0, 0.0025)
        self.assertTrue(strategy._direction_up)
        self.assertEqual(strategy._pivot, 98.0)
        self.assertEqual(strategy._reverse_line, 98.0)

    def test_smoothed_stochastic_emits_source_direction(self):
        strategy = ZigzagStochasticReversal(
            _config(stochastic_k_length=2, stochastic_k_smoothing=1),
        )
        strategy._advance(_bar(100.0, 110.0, 90.0, 100.0, 1), trade=False)
        strategy._reverse_line = 95.0
        signal = strategy._advance(_bar(100.0, 111.0, 91.0, 96.0, 2), trade=True)
        self.assertEqual(signal, (True, False))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = ZigzagStochasticReversalConfig(**strategy_values)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "zigzag_stochastic_reversal",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, ZigzagStochasticReversal)
        self.assertIs(descriptor.config_cls, ZigzagStochasticReversalConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.zigzag_stochastic_reversal import strategy as _module
from strategies.zigzag_stochastic_reversal.strategy import ZigzagStochasticReversal as _Strategy
from strategies.zigzag_stochastic_reversal.strategy import ZigzagStochasticReversalConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "zigzag-stochastic-reversal"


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
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_ticks": 0},
    {"percent_method": "BOGUS"},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: fixed 1 SOL at median close 75.065 over 2026-05-22..2026-08-20, 100000 x leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(75.065 / 100000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_ticks"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- reversal, brackets, restart and latch behaviour -------------------------------

_INSTR = "X-PERP.BINANCE"
_TICK = 0.01
_SL = _v3_preset()["strategy"]["stop_loss_ticks"] * _TICK
_TP = _v3_preset()["strategy"]["take_profit_ticks"] * _TICK


def _mbar(high=100.2, low=99.8, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _stub(*, side=0, avg=100.0, record=True, pending=False, signal=None, qty=1.5):
    calls = []
    live = {"side": side, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if side and record else []}
    cfg = _v3_preset()["strategy"]
    stub = _NS(
        id="S-1", signal_bar_type="BT",
        instrument=_NS(price_increment=_NS(as_double=lambda: _TICK)),
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_ticks=cfg["stop_loss_ticks"],
                   take_profit_ticks=cfg["take_profit_ticks"]),
        portfolio=_NS(is_net_long=lambda i: live["side"] == 1, is_net_short=lambda i: live["side"] == -1),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _bracket_side=0, _stop_price=0.0, _take_profit_price=0.0,
        _advance=lambda bar, trade: live["signal"],
        _has_pending=lambda: live["pending"],
        _qty=lambda price: calls.append(("size", price)) or qty,
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("enter", order["order_side"], order["quantity"])),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    for name in ("_brackets_hit", "_rebuild_brackets", "_set_brackets", "_clear_brackets",
                 "_latch_exit", "_reverse", "_open"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_signal_opens_sized_position_with_source_brackets():
    stub, calls, _ = _stub(signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("size", 100.0), ("enter", _Side.BUY, 1.5)]
    assert stub._bracket_side == 1
    assert stub._stop_price == pytest.approx(100.0 - _SL)
    assert stub._take_profit_price == pytest.approx(100.0 + _TP)


def test_rejected_sizing_submits_nothing():
    stub, calls, _ = _stub(signal=(False, True), qty=None)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("size", 100.0)] and stub._bracket_side == 0


def test_same_side_signal_refreshes_brackets_without_adding():
    stub, calls, _ = _stub(side=1, signal=(True, False))
    stub._set_brackets(1, 90.0, 120.0)
    _Strategy.on_bar(stub, _mbar(close=101.0, high=101.1, low=100.9))
    assert calls == []
    assert stub._stop_price == pytest.approx(101.0 - _SL)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, live = _stub(side=1, signal=(False, True))
    stub._set_brackets(1, 90.0, 120.0)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._bracket_side == 0
    deferred = stub._deferred_entry
    assert deferred[0] == _Side.SELL
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls == [("close", True)]  # still long
    stub._deferred_entry = deferred
    live.update(side=0, positions=[], pending=True)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls == [("close", True)]  # pending order
    stub._deferred_entry = deferred
    live["pending"] = False
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls[-2:] == [("size", 100.0), ("enter", _Side.SELL, 1.5)]
    assert stub._bracket_side == -1 and stub._stop_price == pytest.approx(100.0 + _SL)


def test_bracket_stop_closes_reduce_only_and_latches_until_flat():
    stub, calls, live = _stub(side=1)
    stub._set_brackets(1, 99.0, 103.0)
    _Strategy.on_bar(stub, _mbar(high=102.9, low=99.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0, low=99.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(side=0, positions=[], pending=True, signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live.update(pending=False, signal=None)
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and stub._bracket_side == 0


def test_short_bracket_stop_uses_high():
    stub, calls, _ = _stub(side=-1)
    stub._set_brackets(-1, 101.0, 97.0)
    _Strategy.on_bar(stub, _mbar(high=101.0, low=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_brackets_from_avg_px_open():
    stub, calls, _ = _stub(side=1, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.5, low=200.0 - _SL + 0.01, close=200.0))
    assert calls == [] and stub._bracket_side == 1
    assert stub._stop_price == pytest.approx(200.0 - _SL)
    _Strategy.on_bar(stub, _mbar(high=200.5, low=200.0 - _SL, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(side=-1, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(side=1)
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True)]


if __name__ == "__main__":
    unittest.main()
