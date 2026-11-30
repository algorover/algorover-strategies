import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ha_smoothed_ema_three_bar_long import HaSmoothedEmaThreeBarLong
from strategies.ha_smoothed_ema_three_bar_long import HaSmoothedEmaThreeBarLongConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = index * 60_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HaSmoothedEmaThreeBarLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HaSmoothedEmaThreeBarLong(config)
        self.assertEqual(strategy.config.order_fraction, 0.3)

    def test_advance_synthetic_bars(self):
        config = HaSmoothedEmaThreeBarLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HaSmoothedEmaThreeBarLong(config)
        price = 50000.0
        for i in range(160):
            price += 80.0 if i % 4 == 0 else -40.0
            strategy._advance(_bar(price, i + 1), trade=False)
        result = strategy._advance(_bar(price, 161), trade=True)
        self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "INSTR-PERP.BINANCE"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(bar_type=BAR, high=_price(high), low=_price(low), close=_price(close),
                           open=_price(close if open_ is None else open_))


def _orders(calls):
    return [c for c in calls if c[0] not in ("advance",)]


def _preset_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_preset_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from strategies.ha_smoothed_ema_three_bar_long import strategy as strategy_module

STRATEGY_CLS = HaSmoothedEmaThreeBarLong
CONFIG_CLS = HaSmoothedEmaThreeBarLongConfig
SIZING = "_qty"
BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
LEGACY_NOTIONAL = 0.3
STOP_PARAMS = ("stop_loss_pct",)
NONE_HOOKS = {"_advance": lambda bar, trade: (False, False)}
ENTRY_HOOKS = {"_advance": lambda bar, trade: (True, False)}
ENTRY_BAR = _market_bar(101.0, 99.0, 100.0)


BIND = ("_stop_hit", "_latch_exit", "_is_flat")


def _bar_stub(*, long=False, pending=False, hooks=None, avg_px_open=100.0, open_positions=None,
              short=False, stop_pct=10.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT,
                                  "stop_loss_pct": stop_pct}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda *args: calls.append(("enter",) + args),
    )
    for key, value in {**NONE_HOOKS, **(hooks or {})}.items():
        setattr(stub, key, value)
    for name in BIND:
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_entry_signal_enters():
    stub, calls, _ = _bar_stub(hooks=ENTRY_HOOKS)
    STRATEGY_CLS.on_bar(stub, ENTRY_BAR)
    assert len(_entries(calls)) == 1 and not [c for c in calls if c[0] == "close"]


def test_entry_signal_does_not_add_while_long_or_pending():
    stub, calls, _ = _bar_stub(long=True, hooks=ENTRY_HOOKS, avg_px_open=ENTRY_BAR.close.as_double())
    STRATEGY_CLS.on_bar(stub, ENTRY_BAR)
    assert not _entries(calls)
    stub, calls, _ = _bar_stub(pending=True, hooks=ENTRY_HOOKS)
    STRATEGY_CLS.on_bar(stub, ENTRY_BAR)
    assert not _entries(calls)


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, hooks=ENTRY_HOOKS, avg_px_open=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 90.0, 90.5))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert [c for c in calls if c[0] in ("cancel", "close")] == [
        ("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert [c for c in calls if c[0] in ("cancel", "close")] == [
        ("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_uses_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(201.0, 180.01, 190.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    STRATEGY_CLS.on_bar(stub, _market_bar(201.0, 180.0, 190.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, hooks=ENTRY_HOOKS)
    stub._exit_pending = True
    STRATEGY_CLS.on_bar(stub, ENTRY_BAR)
    assert stub._exit_pending is True and not _entries(calls)
    assert ("cancel", INSTRUMENT) in calls
    state["pending"] = False
    STRATEGY_CLS.on_bar(stub, ENTRY_BAR)
    assert stub._exit_pending is False


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_preset_config(**overrides))


def test_sell_pattern_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, hooks={"_advance": lambda bar, trade: (False, True)})
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]


def test_entry_uses_signal_close():
    stub, calls, _ = _bar_stub(hooks=ENTRY_HOOKS)
    STRATEGY_CLS.on_bar(stub, ENTRY_BAR)
    assert _entries(calls) == [("enter", OrderSide.BUY, 100.0)]
