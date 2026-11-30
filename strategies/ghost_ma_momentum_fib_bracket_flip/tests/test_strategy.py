import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ghost_ma_momentum_fib_bracket_flip import (
    GhostMaMomentumFibBracketFlip,
    GhostMaMomentumFibBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = GhostMaMomentumFibBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-DAY-LAST-EXTERNAL"),
        )
        strategy = GhostMaMomentumFibBracketFlip(config)
        self.assertEqual(strategy.config.gma_length, 20)

    def test_advance_synthetic_bars(self) -> None:
        config = GhostMaMomentumFibBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-DAY-LAST-EXTERNAL"),
            gma_length=10,
            momentum_length=10,
            momentum_smoothing=5,
            swing_lookback=20,
        )
        strategy = GhostMaMomentumFibBracketFlip(config)
        bar_type = config.bar_type
        for i in range(80):
            px = 50000.0 + (i % 9) * 200.0 - (i % 5) * 100.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{px - 50:.2f}"),
                high=Price.from_str(f"{px + 100:.2f}"),
                low=Price.from_str(f"{px - 100:.2f}"),
                close=Price.from_str(f"{px:.2f}"),
                volume=Quantity.from_str("1.000"),
                ts_event=i,
                ts_init=i,
            )
            strategy._advance(bar, trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ghost_ma_momentum_fib_bracket_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.GhostMaMomentumFibBracketFlip
V3_CONFIG = strategy_module.GhostMaMomentumFibBracketFlipConfig
SIZING = V3_CLASS._qty
SLUG = "ghost-ma-momentum-fib-bracket-flip"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3}, {"fib_sl_ratio": 0.005}])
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

V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-3-DAY-LAST-EXTERNAL")
V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"


def _v3_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _v3_stub(*, long=False, short=False, pending=False, entry=(False, False), close=100.0,
             avg_px_open=100.0, record=True, swing=(120.0, 70.0)):
    calls = []
    live = {"long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, fib_tp_ratio=0.618, fib_sl_ratio=0.382),
        portfolio=SimpleNamespace(is_net_long=lambda i: live["long"],
                                  is_net_short=lambda i: live["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(avg_px_open=avg_px_open)]
                              if (live["long"] or live["short"]) and record else []),
        _highs=[swing[0]], _lows=[swing[1]],
        _stop_price=0.0, _take_profit_price=0.0,
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: (entry[0], entry[1], close, bar.high.as_double(),
                                     bar.low.as_double()),
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    stub._qty = lambda price: calls.append(("qty", price))
    stub.submit_order = lambda order: None
    for name in ("_ensure_brackets", "_bracket_hit", "_set_brackets", "_clear_brackets",
                 "_latch_exit", "_is_flat", "_fib_range"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    stub._enter = lambda side, price: (calls.append(("enter", side, price)),
                                       V3_CLASS._set_brackets(stub, price, long=side == OrderSide.BUY))
    return stub, calls, live


def test_v3_restart_rebuilds_fib_brackets_from_average_fill():
    stub, calls, _ = _v3_stub(long=True, avg_px_open=100.0)
    V3_CLASS.on_bar(stub, _v3_bar(130.0, 81.0, 95.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(80.9) and stub._take_profit_price == pytest.approx(130.9)
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 80.9, 95.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_restart_without_record_or_range_closes_position():
    for kwargs in ({"record": False}, {"swing": (100.0, 100.0)}):
        stub, calls, _ = _v3_stub(long=True, **kwargs)
        V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
        assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_v3_short_stop_stays_live_when_target_is_not_positive():
    stub, calls, _ = _v3_stub(short=True, avg_px_open=20.0, swing=(60.0, 10.0))
    V3_CLASS.on_bar(stub, _v3_bar(39.09, 15.0, 20.0))  # stop 39.1, target 20 - 30.9 < 0
    assert calls == [] and stub._take_profit_price <= 0.0
    V3_CLASS.on_bar(stub, _v3_bar(39.1, 15.0, 20.0))
    assert ("close", V3_INSTRUMENT, True) in calls


def test_v3_reversal_closes_first_and_opens_only_after_flat():
    stub, calls, live = _v3_stub(short=True, entry=(True, False), close=101.0)
    stub._stop_price, stub._take_profit_price = 150.0, 50.0
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub, calls, live = _v3_stub(short=True, entry=(True, False), close=101.0)
    stub._stop_price, stub._take_profit_price = 150.0, 50.0
    V3_CLASS.on_bar(stub, _v3_bar(102.0, 98.0, 101.0))
    live["short"] = False
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)
    assert stub._stop_price == pytest.approx(101.0 - 50.0 * 0.382)


def test_v3_bracket_exit_latches_until_flat_without_pending():
    stub, calls, live = _v3_stub(long=True, entry=(False, True))
    stub._stop_price, stub._take_profit_price = 90.0, 120.0
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 89.0, 95.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    live["long"] = False
    live["pending"] = True
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    V3_CLASS.on_bar(stub, _v3_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)


if __name__ == "__main__":
    unittest.main()
