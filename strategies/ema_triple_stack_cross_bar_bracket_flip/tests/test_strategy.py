import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_triple_stack_cross_bar_bracket_flip import (
    EmaTripleStackCrossBarBracketFlip,
    EmaTripleStackCrossBarBracketFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaTripleStackCrossBarBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaTripleStackCrossBarBracketFlip(config)
        self.assertEqual(strategy.config.slow_ema_length, 200)

    def test_advance_synthetic_bars(self):
        config = EmaTripleStackCrossBarBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaTripleStackCrossBarBracketFlip(config)
        for i in range(220):
            strategy._advance(_bar(100.0 + i * 0.5, i * 1_000_000_000), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_triple_stack_cross_bar_bracket_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaTripleStackCrossBarBracketFlip
V3_CONFIG = strategy_module.EmaTripleStackCrossBarBracketFlipConfig
SIZING = V3_CLASS._qty
SLUG = "ema-triple-stack-cross-bar-bracket-flip"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"long_stop_low_mult": 1.0}, {"short_stop_low_mult": 1.01}, {"long_take_high_mult": 1.0}, {"fast_ema_length": 60}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              stop=0.0, take=0.0):
    calls = []
    state = {"long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, long_stop_low_mult=0.97,
                               long_take_high_mult=1.12, short_stop_low_mult=0.97,
                               short_take_high_mult=1.5),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [object()]
                              if state["long"] or state["short"] else []),
        _exit_pending=False, _deferred_entry=None, _stop_price=stop, _take_profit_price=take,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_bracket_hit", "_latch_exit", "_is_flat", "_open", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    def px(v):
        return SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=px(high), low=px(low), close=px(close))


def test_v3_entry_sets_fixed_brackets_from_signal_bar():
    stub, calls, _ = _bar_stub(signals=(True, False))
    V3_CLASS.on_bar(stub, _market_bar(110.0, 100.0, 105.0))
    assert calls == [("enter", OrderSide.BUY, 105.0)]
    assert stub._stop_price == pytest.approx(97.0)
    assert stub._take_profit_price == pytest.approx(123.2)


def test_v3_long_stop_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(long=True, stop=97.0, take=123.2)
    V3_CLASS.on_bar(stub, _market_bar(104.0, 97.01, 100.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _market_bar(104.0, 97.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["long"] = False
    state["pending"] = True
    stub._advance = lambda bar, trade: (True, False)
    V3_CLASS.on_bar(stub, _market_bar(104.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    V3_CLASS.on_bar(stub, _market_bar(104.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_v3_short_exits_on_first_completed_bar():
    stub, calls, _ = _bar_stub(short=True, stop=97.0, take=165.0)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_restart_without_bracket_state_closes_through_latch():
    stub, calls, _ = _bar_stub(long=True, stop=0.0, take=0.0)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(long=True, signals=(False, True), stop=90.0, take=130.0)
    V3_CLASS.on_bar(stub, _market_bar(110.0, 100.0, 105.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    state["long"] = False
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 105.0)
    assert stub._stop_price == pytest.approx(97.0)
    assert stub._take_profit_price == pytest.approx(165.0)


def test_v3_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), stop=90.0, take=130.0)
    V3_CLASS.on_bar(stub, _market_bar(110.0, 100.0, 105.0))
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    stub2, calls2, state2 = _bar_stub(long=True, signals=(False, True), stop=90.0, take=130.0)
    V3_CLASS.on_bar(stub2, _market_bar(110.0, 100.0, 105.0))
    state2["long"] = False
    state2["pending"] = True
    V3_CLASS.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls + calls2 if c[0] == "enter"]


def test_v3_unfilled_flip_close_is_latched_on_next_bar():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True), stop=90.0, take=130.0)
    V3_CLASS.on_bar(stub, _market_bar(110.0, 100.0, 105.0))
    V3_CLASS.on_bar(stub, _market_bar(110.0, 100.0, 105.0))
    assert calls[1:] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_v3_no_entry_while_same_side_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False), stop=90.0, take=130.0)
    V3_CLASS.on_bar(stub, _market_bar(110.0, 100.0, 105.0))
    stub2, calls2, _ = _bar_stub(pending=True, signals=(True, False))
    V3_CLASS.on_bar(stub2, _market_bar(110.0, 100.0, 105.0))
    assert calls == [] and calls2 == []


if __name__ == "__main__":
    unittest.main()
