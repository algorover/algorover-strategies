import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_pivot_trail_bracket_flip import (
    EmaPivotTrailBracketFlip,
    EmaPivotTrailBracketFlipConfig,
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
        self.config = EmaPivotTrailBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_length=5,
            pivot_bars=2,
        )
        self.strategy = EmaPivotTrailBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.stop_loss_pct, 1.5)

    def test_advance_numeric_path(self) -> None:
        close = 70000.0
        for index in range(25):
            close += 300.0 if index % 2 else -150.0
            bar = _bar(self.bar_type, close + 1000.0, close - 1000.0, close, index)
            self.strategy._advance(bar, trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema_pivot_trail_bracket_flip import strategy as strategy_module
from strategies.ema_pivot_trail_bracket_flip import EmaPivotTrailBracketFlip as _Strategy, EmaPivotTrailBracketFlipConfig as _Config

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "ema-pivot-trail-bracket-flip"
V3_INSTRUMENT = "V3TEST-PERP.BINANCE"
V3_BAR = _BarType.from_str("V3TEST-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _Strategy(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= {
        c["kind"] for c in manifest["risk_controls"]}
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0


def _market_bar(high, low, close):
    return _NS(bar_type=V3_BAR, high=_NS(as_double=lambda: high),
               low=_NS(as_double=lambda: low), close=_NS(as_double=lambda: close), ts_event=0)


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None, vol_stop=0.0, take_profit=0.0):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = _NS(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=_NS(instrument_id=V3_INSTRUMENT, stop_loss_pct=1.5, take_profit_pct=3.0,
                   trail_trigger_pct=0.15, trail_offset_pct=0.1),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _entry_price=100.0 if vol_stop else 0.0, _vol_stop=vol_stop, _take_profit=take_profit,
        _trail_active=False, _apex_high=100.0, _apex_low=100.0,
        _armed_long_stop=None, _armed_short_stop=None,
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade=True: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_latch_exit", "_is_flat", "_rebuild_bracket", "_manage_exit", "_average_entry",
                 "_clear_bracket", "_open_long", "_open_short"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_stop_hit_cancels_closes_reduce_only_and_latches_without_reentry():
    stub, calls, _ = _bar_stub(long=True, vol_stop=98.5, take_profit=103.0)
    _Strategy.on_bar(stub, _market_bar(100.1, 98.51, 99.0))
    assert calls == []
    stub._advance = lambda bar, trade=True: (False, True)
    _Strategy.on_bar(stub, _market_bar(100.1, 98.5, 99.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_take_profit_latches():
    stub, calls, _ = _bar_stub(short=True, vol_stop=101.5, take_profit=97.0)
    _Strategy.on_bar(stub, _market_bar(100.0, 97.0, 98.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_rebuilds_bracket_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    _Strategy.on_bar(stub, _market_bar(200.2, 197.01, 199.0))
    assert calls == []
    assert stub._vol_stop == pytest.approx(197.0) and stub._take_profit == pytest.approx(206.0)
    _Strategy.on_bar(stub, _market_bar(200.2, 197.0, 199.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    short, short_calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    _Strategy.on_bar(short, _market_bar(100.1, 99.9, 100.0))
    assert short._vol_stop == pytest.approx(101.5) and short_calls == []


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)
    assert stub._vol_stop == pytest.approx(98.5)


def test_no_entry_while_in_position_or_pending_and_short_entry_when_flat():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), vol_stop=90.0, take_profit=120.0)
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    stub2, calls2, _ = _bar_stub(signals=(True, False), pending=True)
    _Strategy.on_bar(stub2, _market_bar(100.1, 99.9, 100.0))
    assert calls == [] and calls2 == []
    stub3, calls3, _ = _bar_stub(signals=(False, True))
    _Strategy.on_bar(stub3, _market_bar(100.1, 99.9, 100.0))
    assert calls3 == [("enter", _Side.SELL, 100.0)] and stub3._vol_stop == pytest.approx(101.5)


def test_rejected_sizing_leaves_no_bracket_state():
    stub, calls, _ = _bar_stub(signals=(True, False))
    stub._enter = lambda side, price: False
    _Strategy.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert stub._vol_stop == 0.0 and stub._take_profit == 0.0


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.005},
    {"stop_loss_pct": 100.0},
    {"take_profit_pct": 100.0},
    {"trail_offset_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
