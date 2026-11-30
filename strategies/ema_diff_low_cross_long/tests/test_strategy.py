import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_diff_low_cross_long import EmaDiffLowCrossLong, EmaDiffLowCrossLongConfig


def _bar(close: float, ts: int, spread: float = 500.0) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaDiffLowCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaDiffLowCrossLong(config)
        self.assertEqual(strategy.config.ema_period, 8)

    def test_advance_synthetic_bars(self) -> None:
        config = EmaDiffLowCrossLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaDiffLowCrossLong(config)
        price = 40000.0
        for i in range(20):
            price += 800.0 if i % 4 == 0 else -1200.0
            result = strategy._advance(_bar(price, (i + 1) * 86_400_000_000_000), trade=False)
        self.assertIsNone(result)


# ============================================================ V3 managed runtime

import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_diff_low_cross_long import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-diff-low-cross-long"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config(**overrides):
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return EmaDiffLowCrossLongConfig(**values)


def _sizing_stub(**overrides):
    cfg = dict(_preset()["strategy"])
    cfg.update(overrides)
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(current_equity=equity or stub.config.initial_capital,
                               current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = EmaDiffLowCrossLong._qty(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0, 3.0])
def test_v3_sizing_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    stub = _sizing_stub(leverage=leverage, max_equivalent_leverage=leverage)
    quantity = _size(stub)
    cfg = stub.config
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved" and event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        result = _size(stub, gross=cap)
    elif kind == "reservation":
        result = _size(stub, reserved=cap)
    assert result is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_snapshot_and_no_balance_reads():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _bar_ns(*, low=99.0, high=101.0, close=100.0):
    return SimpleNamespace(bar_type="signal", low=SimpleNamespace(as_double=lambda: low),
                           high=SimpleNamespace(as_double=lambda: high),
                           close=SimpleNamespace(as_double=lambda: close))


def _harness(*, long=False, avg=100.0, pending=False, state=None, positions=None):
    calls = []
    world = SimpleNamespace(
        long=long, pending=pending,
        positions=positions if positions is not None else (
            [SimpleNamespace(is_long=True, is_short=False, avg_px_open=avg)] if long else []),
    )
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="signal", instrument=object(),
        config=SimpleNamespace(instrument_id="TEST", stop_loss_pct=15.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: world.long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: list(world.positions),
                              orders_open=lambda **kw: [object()] if world.pending else [],
                              orders_inflight=lambda **kw: []),
        _exit_pending=False,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(**kw)),
    )
    for name, value in vars(EmaDiffLowCrossLong).items():
        if isinstance(value, FunctionType) and name != "__init__":
            setattr(stub, name, MethodType(value, stub))
    stub._advance = lambda bar, trade: state
    stub._qty = Mock(return_value=3.0)
    return stub, calls, world


BUY = {"buy": True, "sell": False}
SELL = {"buy": False, "sell": True}


def test_v3_entry_sized_once_and_submitted_long():
    stub, calls, _ = _harness(state=BUY)
    stub.on_bar(_bar_ns(close=100.0))
    stub._qty.assert_called_once_with(100.0)
    assert calls[0][0] == "submit" and calls[0][1].order_side == OrderSide.BUY


def test_v3_no_second_entry_while_long_or_pending():
    stub, calls, _ = _harness(long=True, state=BUY)
    stub.on_bar(_bar_ns())
    stub2, calls2, _ = _harness(pending=True, state=BUY)
    stub2.on_bar(_bar_ns())
    stub._qty.assert_not_called()
    stub2._qty.assert_not_called()
    assert calls == [] and calls2 == []


def test_v3_stop_from_average_fill_closes_reduce_only_and_latches():
    stub, calls, world = _harness(long=True, avg=100.0, state=BUY)
    stub.on_bar(_bar_ns(low=85.01))
    assert calls == []
    stub.on_bar(_bar_ns(low=85.0))
    assert calls == [("cancel", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True
    stub._qty.assert_not_called()
    calls.clear()
    world.long, world.positions, world.pending = False, [], True
    stub.on_bar(_bar_ns())  # flat but an order is still pending: keep latched, no entry
    assert calls == [("cancel", "TEST")] and stub._exit_pending is True
    world.pending = False
    stub.on_position_closed(object())
    assert stub._exit_pending is False
    stub._qty.assert_not_called()


def test_v3_restart_position_without_recorded_state_is_protected_from_average_fill():
    # A restarted strategy has no stored stop state; the stop is rebuilt from avg_px_open.
    stub, calls, _ = _harness(long=True, avg=200.0, state=None)
    stub.on_bar(_bar_ns(low=170.0, high=205.0, close=180.0))
    assert calls == [("cancel", "TEST"), ("close", "TEST", True)]
    stub._qty.assert_not_called()


def test_v3_net_long_without_strategy_position_record_is_closed():
    stub, calls, _ = _harness(long=True, positions=[])
    stub.on_bar(_bar_ns())
    assert ("close", "TEST", True) in calls


def test_v3_signal_exit_is_reduce_only():
    stub, calls, _ = _harness(long=True, avg=100.0, state=SELL)
    stub.on_bar(_bar_ns())
    assert calls == [("close", "TEST", True)]


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _harness(long=True)
    stub.unsubscribe_bars = lambda bar_type: calls.append(("unsubscribe", bar_type))
    stub.on_stop()
    assert calls[:2] == [("cancel", "TEST"), ("close", "TEST", True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaDiffLowCrossLong(_config(**overrides))


def test_v3_preset_loads_and_matches_manifest():
    preset, manifest = _preset(), _manifest()
    EmaDiffLowCrossLong(_config())
    strategy = preset["strategy"]
    assert manifest["slug"] == SLUG == strategy_module.STRATEGY_SLUG
    assert "notional_fraction" not in strategy
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == strategy["leverage"]
    assert profile["maximum_supported_leverage"] >= strategy["leverage"]
    assert profile["benchmark_directionality"] == "long_only"
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == strategy["leverage"]
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"]["venue_variants"].values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == strategy["leverage"]
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
