import math
import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.elliott_close_streak_bar_stop_flip import (
    ElliottCloseStreakBarStopFlip,
    ElliottCloseStreakBarStopFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    spread = close * 0.01
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = ElliottCloseStreakBarStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = ElliottCloseStreakBarStopFlip(config)
        self.assertEqual(strategy.config.days_ago, 9)

    def test_advance_warmup_path(self) -> None:
        config = ElliottCloseStreakBarStopFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            consecutive_closes=3,
            days_ago=5,
        )
        strategy = ElliottCloseStreakBarStopFlip(config)
        price = 90000.0
        for index in range(12):
            long_sig, short_sig = strategy._advance(_make_bar(price, index=index), allow_orders=False)
            self.assertFalse(long_sig)
            self.assertFalse(short_sig)
            price += 1000.0
        long_sig, short_sig = strategy._advance(_make_bar(price, index=12), allow_orders=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)



# --- Strategy Refactor V3 contract -------------------------------------------------

import json
from pathlib import Path
import ast as _ast
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.elliott_close_streak_bar_stop_flip import strategy as _module
from strategies.elliott_close_streak_bar_stop_flip.strategy import ElliottCloseStreakBarStopFlip as _Strategy
from strategies.elliott_close_streak_bar_stop_flip.strategy import ElliottCloseStreakBarStopFlipConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "elliott-close-streak-bar-stop-flip"


def _v3_preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    capital = cfg["initial_capital"] * 1000.0
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}])
def test_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    assert profile["shorting_supported"] is True and profile["shorting_required"] is True
    assert manifest["taxonomy"]["directionality"] == "long_short"


_BAR = _BarType.from_str(_v3_preset()["strategy"]["bar_type"])
_INSTRUMENT = _v3_preset()["strategy"]["instrument_id"]


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close))


def _stub(*, long=False, short=False, pending=False, **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_BAR,
        config=_NS(instrument_id=_INSTRUMENT, bar_type=_BAR, **_CFG_EXTRA),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: [object()] if (state["long"] or state["short"]) else []),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        _enter=lambda *args: calls.append(("enter",) + args),
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    for name in ("_latch_exit", "_is_flat"):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def test_exit_latch_closes_reduce_only_until_flat_without_pending():
    stub, calls, state = _stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    state["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


_CFG_EXTRA = {}


def _flip_stub(signal=(False, False), stop_price=0.0, **kwargs):
    stub, calls, state = _stub(**kwargs)
    stub._advance = lambda bar, allow_orders: signal
    stub._stop_price = stop_price
    return stub, calls, state


def test_flat_entry_sets_signal_bar_stop():
    stub, calls, _ = _flip_stub((True, False))
    _Strategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("enter", _OrderSide.BUY, 101.0, 98.0)]


def test_signal_bar_stop_latches_reduce_only_without_reentry():
    stub, calls, _ = _flip_stub((False, True), stop_price=95.0, long=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 94.0, 95.5))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_bar_high():
    stub, calls, _ = _flip_stub((False, False), stop_price=105.0, short=True)
    _Strategy.on_bar(stub, _market_bar(105.0, 99.0, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _flip_stub((True, False), stop_price=150.0, short=True)
    _Strategy.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 101.0, 98.0)
    state["short"] = False
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _OrderSide.BUY, 101.0, 98.0)
    assert stub._deferred_entry is None


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _flip_stub((False, True), stop_price=50.0, long=True)
    _Strategy.on_bar(stub, _market_bar(102.0, 98.0, 99.0))
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _flip_stub((False, True), stop_price=50.0, long=True)
    _Strategy.on_bar(stub2, _market_bar(102.0, 98.0, 99.0))
    state2["long"] = False
    state2["pending"] = True
    _Strategy.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_latched_exit_blocks_entries_until_flat_without_pending():
    stub, calls, state = _flip_stub((True, False), pending=True)
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.BUY, 100.0, 99.0)


def test_restart_without_stop_or_record_latches_reduce_only_close():
    stub, calls, state = _flip_stub((True, False), stop_price=0.0, long=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))  # still long: keep closing
    assert calls[-1] == ("close", _INSTRUMENT, True)
    state["long"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    orphan, orphan_calls, _ = _flip_stub((False, True), stop_price=95.0, short=True)
    orphan.cache = _NS(positions_open=lambda **kw: [])
    _Strategy.on_bar(orphan, _market_bar(101.0, 99.0, 100.0))
    assert orphan_calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert not [c for c in calls[:4] + orphan_calls if c[0] == "enter"]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _flip_stub((True, False), stop_price=50.0, long=True)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
