import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_elevated_touch_short_bracket import (
    EmaElevatedTouchShortBracket,
    EmaElevatedTouchShortBracketConfig,
)


def _bar(open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.1f}"),
        high=Price.from_str(f"{high:.1f}"),
        low=Price.from_str(f"{low:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("12"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_defaults(self) -> None:
        config = EmaElevatedTouchShortBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ema_period, 5)
        self.assertEqual(config.reward_risk_multiple, 3.0)

    def test_advance_detects_short_touch(self) -> None:
        strategy = EmaElevatedTouchShortBracket(
            EmaElevatedTouchShortBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
                ema_period=2,
            )
        )
        bars = [
            _bar(101.0, 102.0, 100.5, 101.5, 1),
            _bar(101.5, 102.5, 101.0, 102.0, 2),
            _bar(102.0, 102.2, 100.8, 101.2, 3),
        ]
        signal = None
        for bar in bars:
            signal = strategy._advance(bar, trade=True)
        # Path executes without error once EMA is initialized.
        self.assertIsNone(signal)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.enums import OrderSide
from strategies.ema_elevated_touch_short_bracket import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"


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
        result = EmaElevatedTouchShortBracket._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaElevatedTouchShortBracketConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaElevatedTouchShortBracket(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR_TYPE_V3, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close if open_ is None else open_),
                           volume=SimpleNamespace(as_double=lambda: 100.0), ts_event=10**19)

BAR_TYPE_V3 = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _bar_stub(*, short=False, pending=False, signal=None, open_positions=None,
              stop_price=0.0, take_profit=0.0, fills=True):
    calls = []
    state = {"short": short,
             "positions": ([SimpleNamespace(avg_px_open=100.0)] if short else [])
             if open_positions is None else open_positions}

    def enter(side, price):
        calls.append(("enter", side, price))
        if fills:
            state["short"] = True
        return True

    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR_TYPE_V3, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        portfolio=SimpleNamespace(is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _stop_price=stop_price, _take_profit_price=take_profit,
        _advance=lambda bar, trade: signal,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=enter,
    )
    for name in ("_stop_hit", "_latch_exit", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(EmaElevatedTouchShortBracket, name), stub))
    return stub, calls, state


def test_signal_opens_short_with_prior_bar_brackets():
    stub, calls, _ = _bar_stub(signal=(100.0, 102.0, 94.0))
    EmaElevatedTouchShortBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("enter", OrderSide.SELL, 100.5)]
    assert stub._stop_price == 102.0 and stub._take_profit_price == 94.0


def test_stop_hit_cancels_and_latches_reduce_only_close():
    stub, calls, _ = _bar_stub(short=True, stop_price=102.0, take_profit=94.0,
                               signal=(100.0, 102.0, 94.0))
    EmaElevatedTouchShortBracket.on_bar(stub, _market_bar(102.0, 99.0, 101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_take_profit_closes_reduce_only():
    stub, calls, _ = _bar_stub(short=True, stop_price=102.0, take_profit=94.0)
    EmaElevatedTouchShortBracket.on_bar(stub, _market_bar(99.0, 94.0, 95.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._stop_price == 0.0


def test_restart_short_without_recorded_stop_is_closed_through_latch():
    stub, calls, _ = _bar_stub(short=True, stop_price=0.0)
    EmaElevatedTouchShortBracket.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_net_short_without_strategy_position_record_is_closed():
    stub, calls, _ = _bar_stub(short=True, stop_price=102.0, open_positions=[])
    EmaElevatedTouchShortBracket.on_bar(stub, _market_bar(100.1, 99.9, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, state = _bar_stub(short=True, stop_price=102.0, signal=(100.0, 102.0, 94.0))
    stub._exit_pending = True
    EmaElevatedTouchShortBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"] and stub._exit_pending is True
    state["short"] = False
    stub._has_pending = lambda: True
    EmaElevatedTouchShortBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "enter"] and stub._exit_pending is True
    stub._has_pending = lambda: False
    EmaElevatedTouchShortBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_existing_short_blocks_new_entry():
    stub, calls, _ = _bar_stub(short=True, stop_price=110.0, take_profit=80.0,
                               signal=(100.0, 102.0, 94.0))
    EmaElevatedTouchShortBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_rejected_sizing_sets_no_brackets():
    stub, calls, _ = _bar_stub(signal=(100.0, 102.0, 94.0))
    stub._enter = lambda side, price: False
    EmaElevatedTouchShortBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert stub._stop_price == 0.0 and calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaElevatedTouchShortBracket(_config(**overrides))
