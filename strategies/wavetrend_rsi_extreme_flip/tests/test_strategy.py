import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.wavetrend_rsi_extreme_flip import WavetrendRsiExtremeFlip, WavetrendRsiExtremeFlipConfig


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = WavetrendRsiExtremeFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            wt_channel_length=5,
            wt_average_length=5,
            rsi_period=5,
        )
        self.strategy = WavetrendRsiExtremeFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.rsi_oversold, 25.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(40):
            close += (-50.0 if index % 2 else 30.0)
            bar = _bar(
                self.bar_type,
                open_=close + 10.0,
                high=close + 100.0,
                low=close - 100.0,
                close=close,
                ts=index,
            )
            result = self.strategy._advance(bar, trade=False)
            if index >= 4:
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

from strategies.wavetrend_rsi_extreme_flip import strategy as _module
from strategies.wavetrend_rsi_extreme_flip.strategy import WavetrendRsiExtremeFlip as _Strategy
from strategies.wavetrend_rsi_extreme_flip.strategy import WavetrendRsiExtremeFlipConfig as _Config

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
    assert event["strategy_slug"] == "wavetrend-rsi-extreme-flip"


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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: notional_fraction 0.3 of balance at venue leverage 1.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- entries, zone exit, stop, restart and latch behaviour ------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


def _sig(long=False, short=False, exit=False):
    return {"long": long, "short": short, "exit": exit}


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal or _sig(),
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_pct=_PCT,
                   allow_long=True, allow_short=True),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False,
        _advance=lambda bar, trade: live["signal"],
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_avg_open_px"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_extreme_enters_long_or_short():
    stub, calls, _ = _stub(signal=_sig(long=True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY, 100.0)]
    stub, calls, _ = _stub(signal=_sig(short=True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.SELL, 100.0)]


def test_same_side_signal_never_adds():
    stub, calls, _ = _stub(long=True, signal=_sig(long=True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_opposite_signal_closes_first_without_opening():
    stub, calls, _ = _stub(short=True, signal=_sig(long=True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]


def test_zone_exit_closes_reduce_only():
    stub, calls, _ = _stub(long=True, signal=_sig(exit=True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]


def test_long_stop_from_actual_fill_latches_until_flat():
    stub, calls, live = _stub(long=True)
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT + 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True, signal=_sig(long=True))
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live.update(pending=False, signal=_sig())
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not [c for c in calls if c[0] == "enter"]


def test_short_stop_uses_high_against_actual_fill():
    stub, calls, _ = _stub(short=True)
    _Strategy.on_bar(stub, _mbar(high=100.0 + _PCT - 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0 + _PCT))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_sig(long=True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
