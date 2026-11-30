import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.golden_ratio_range_breakout_long import (
    GoldenRatioRangeBreakoutLong,
    GoldenRatioRangeBreakoutLongConfig,
)


def _bar(close: float, *, low: float | None = None, open_: float | None = None, ts: int = 1) -> Bar:
    low = close - 50.0 if low is None else low
    open_ = close - 10.0 if open_ is None else open_
    high = close + 50.0
    return Bar(
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = GoldenRatioRangeBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            high_lookback=5,
            low_lookback=5,
        )
        self.strategy = GoldenRatioRangeBreakoutLong(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.entry_ratio, 0.382)

    def test_advance_numeric_path(self) -> None:
        close = 70000.0
        for index in range(12):
            close += 500.0
            result = self.strategy._advance(_bar(close, ts=index + 1), trade=True)
            if index < 4:
                self.assertIsNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType as _V3MethodType
from types import SimpleNamespace as _V3NS
from unittest.mock import patch as _v3_patch

import pytest as _v3_pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.golden_ratio_range_breakout_long import strategy as _v3_module

_V3_PACKAGE = _V3Path(__file__).resolve().parents[1]
_V3_CLASS = _v3_module.GoldenRatioRangeBreakoutLong
_V3_CONFIG = _v3_module.GoldenRatioRangeBreakoutLongConfig


def _v3_preset() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "configs/default.json").read_text())


def _v3_sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _V3NS(
        config=_V3NS(**cfg), portfolio=object(), cache=object(),
        instrument=_V3NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                         make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _v3_size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _V3NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _v3_patch.object(_v3_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _V3_CLASS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _v3_event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _v3_size(_v3_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _v3_event(capsys)
    two = _v3_size(_v3_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _v3_event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _v3_pytest.approx(expected, abs=0.01)
    assert float(two) == _v3_pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())["slug"]


@_v3_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _v3_sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _v3_size(stub, **kwargs) is None
    event = _v3_event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((_V3_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return _V3_CONFIG(**cfg)


@_v3_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_v3_invalid_config_rejected(overrides):
    with _v3_pytest.raises(ValueError):
        _V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _V3_CLASS(_v3_config())
    manifest = _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _v3_pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


_V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
_V3_BAR = _V3BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _v3_bar_stub(*, long=False, pending=False, signal={"entry": False, "stop": 0.0}, avg_px_open=100.0,
                 open_positions=None):
    calls = []
    positions = [_V3NS(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _V3NS(
        id="S-1", instrument=object(), signal_bar_type=_V3_BAR,
        config=_V3NS(instrument_id=_V3_INSTRUMENT, bar_type=_V3_BAR, stop_loss_pct=10.0),
        portfolio=_V3NS(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=_V3NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _advance=lambda *args, **kwargs: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda *args: calls.append(("enter",) + args),
        _stop_price=0.0,
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, _V3MethodType(getattr(_V3_CLASS, name), stub))
    return stub, calls, state


def _v3_market_bar(high, low, close):
    return _V3NS(bar_type=_V3_BAR, high=_V3NS(as_double=lambda: high),
                 low=_V3NS(as_double=lambda: low), close=_V3NS(as_double=lambda: close),
                 open=_V3NS(as_double=lambda: close))


def test_v3_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _v3_bar_stub(long=True, signal={"entry": True, "stop": 0.0})
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 90.0, 91.0))
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_stop_boundary_not_hit_just_above_level():
    stub, calls, _ = _v3_bar_stub(long=True)
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 90.01, 95.0))
    assert calls == [] and stub._exit_pending is False


def test_v3_restart_rebuilds_stop_from_average_entry():
    # Fresh instance state (no remembered entry) with a live position after restart.
    stub, calls, _ = _v3_bar_stub(long=True, avg_px_open=200.0)
    _V3_CLASS.on_bar(stub, _v3_market_bar(205.0, 181.0, 190.0))
    assert calls == []
    _V3_CLASS.on_bar(stub, _v3_market_bar(205.0, 180.0, 190.0))
    assert ("close", _V3_INSTRUMENT, True) in calls


def test_v3_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _v3_bar_stub(long=True, open_positions=[])
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert ("close", _V3_INSTRUMENT, True) in calls


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _v3_bar_stub(pending=True, signal={"entry": True, "stop": 0.0})
    stub._exit_pending = True
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1][0] == "enter"


def test_v3_flat_buy_signal_enters_through_managed_entry():
    stub, calls, _ = _v3_bar_stub(signal={"entry": True, "stop": 0.0})
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert [c[0] for c in calls] == ["enter"]


def test_v3_signal_exit_closes_reduce_only_without_entry():
    stub, calls, _ = _v3_bar_stub(long=True, signal={"entry": False, "stop": 99.5})
    _V3_CLASS.on_bar(stub, _v3_market_bar(101.0, 99.0, 100.0))
    assert ("close", _V3_INSTRUMENT, True) in calls
    assert not [c for c in calls if c[0] == "enter"]


if __name__ == "__main__":
    unittest.main()
