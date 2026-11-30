import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.gchannel_ema_sma_vol_bracket import (
    GchannelEmaSmaVolBracket,
    GchannelEmaSmaVolBracketConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = GchannelEmaSmaVolBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        GchannelEmaSmaVolBracket(config)

    def test_advance_path(self):
        strategy = GchannelEmaSmaVolBracket(
            GchannelEmaSmaVolBracketConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                ema_fast=3,
                ema_slow=5,
                sma_fast=3,
                sma_mid=5,
                sma_short=3,
                sma_long=5,
                sma_trend=5,
                atr_length=3,
                adx_ema_period=3,
                adx_sma_period=3,
                volume_sma_period=3,
                rsi_period=3,
                warmup_days=30,
            )
        )
        bar_type = strategy.config.bar_type
        for i in range(40):
            close = 100.0 + i * 0.5
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 1.0:.2f}"),
                low=Price.from_str(f"{close - 1.0:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1000"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            result = strategy._advance(bar, trade=False)
            if result is not None:
                self.assertEqual(len(result), 6)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.gchannel_ema_sma_vol_bracket import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.GchannelEmaSmaVolBracket
V3_CONFIG = strategy_module.GchannelEmaSmaVolBracketConfig
SIZING = V3_CLASS._qty
SLUG = "gchannel-ema-sma-vol-bracket"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3}, {"atr_stop_mult": 0.05}])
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
from nautilus_trader.model.enums import OrderSide

V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
# long_sig, short_sig, rsi_exit_long, rsi_exit_short, vol_exit, atr
V3_NONE = (False, False, False, False, False, 5.0)
V3_LONG = (True, False, False, False, False, 5.0)


def _v3_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _v3_stub(*, long=False, short=False, pending=False, signals=V3_NONE, avg_px_open=100.0,
             atr_ready=True, record=True):
    calls = []
    live = {"long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, atr_stop_mult=2.0, atr_tp_mult=4.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: live["long"],
                                  is_net_short=lambda i: live["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(avg_px_open=avg_px_open)]
                              if (live["long"] or live["short"]) and record else []),
        _atr=SimpleNamespace(initialized=atr_ready, value=5.0),
        _stop_price=0.0, _take_profit_price=0.0,
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_ensure_brackets", "_bracket_hit", "_set_brackets", "_clear_brackets",
                 "_latch_exit", "_is_flat", "_open"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, live


def test_v3_restart_rebuilds_atr_brackets_from_average_fill():
    stub, calls, _ = _v3_stub(long=True, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _v3_bar(119.0, 90.01, 95.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(90.0) and stub._take_profit_price == pytest.approx(120.0)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_restart_without_atr_or_record_closes_position():
    for kwargs in ({"atr_ready": False}, {"record": False}):
        stub, calls, _ = _v3_stub(long=True, **kwargs)
        V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
        assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_short_stop_stays_live_when_target_is_not_positive():
    stub, calls, _ = _v3_stub(short=True, avg_px_open=10.0)
    stub._atr.value = 3.0  # target 10 - 12 <= 0, stop 16
    V3_CLASS.on_bar(stub, _v3_bar(15.99, 9.0, 10.0))
    assert calls == [] and stub._take_profit_price <= 0.0
    V3_CLASS.on_bar(stub, _v3_bar(16.0, 9.0, 10.0))
    assert ("close", V3_INSTRUMENT, True) in calls


def test_v3_reversal_closes_first_and_opens_with_brackets_after_flat():
    stub, calls, live = _v3_stub(short=True, signals=V3_LONG)
    stub._stop_price, stub._take_profit_price = 150.0, 50.0
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub, calls, live = _v3_stub(short=True, signals=V3_LONG)
    stub._stop_price, stub._take_profit_price = 150.0, 50.0
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    live["short"] = False
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._stop_price == pytest.approx(91.0) and stub._take_profit_price == pytest.approx(121.0)


def test_v3_entry_with_same_side_exit_signal_is_not_opened():
    stub, calls, _ = _v3_stub(signals=(True, False, True, False, False, 5.0))
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert calls == []
    stub, calls, _ = _v3_stub(signals=V3_LONG)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]


def test_v3_bracket_exit_latches_until_flat_without_pending():
    stub, calls, live = _v3_stub(long=True, signals=V3_LONG)
    stub._stop_price, stub._take_profit_price = 90.0, 120.0
    V3_CLASS.on_bar(stub, _v3_bar(121.0, 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    live["long"] = False
    live["pending"] = True
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
