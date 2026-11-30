import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.kama_adaptive_filter_long import strategy as strategy_module
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.kama_adaptive_filter_long import (
    KamaAdaptiveFilterLong,
    KamaAdaptiveFilterLongConfig,
)


def _bar(bar_type: BarType, close: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=px,
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = KamaAdaptiveFilterLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = KamaAdaptiveFilterLong(config)
        self.assertEqual(strategy.config.kama_length, 14)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = KamaAdaptiveFilterLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            kama_length=5,
            warmup_days=30,
        )
        strategy = KamaAdaptiveFilterLong(config)
        price = 50000.0
        for index in range(40):
            price += 120.0 if index % 4 == 0 else -30.0
            strategy._advance(_bar(bar_type, price, index), trade=False)

PACKAGE = Path(__file__).resolve().parents[1]
CLASS = KamaAdaptiveFilterLong
CONFIG = KamaAdaptiveFilterLongConfig
SIZER_NAME = "_qty"
SLUG = "kama-adaptive-filter-long"
OLD_FRACTION = 0.3
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = "HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"


def _prime(stub, signals) -> None:
    stub._advance = lambda bar, trade: signals


def test_signal_exit_closes_reduce_only_and_flat_entry_uses_sizing_path():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", True)]
    stub2, calls2, _ = _bar_stub(signals=(True, False))
    CLASS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == [("enter",)]


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = getattr(CLASS, SIZER_NAME)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue", "notional_fraction"}


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    config = CONFIG.parse(json.dumps(preset["strategy"]))
    strategy = CLASS(config)
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["required_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(OLD_FRACTION)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _bar_stub(*, long=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long}
    cfg = {**_preset()["strategy"], "stop_loss_pct": 10.0}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: False,
                                  is_flat=lambda i: not state["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *args: calls.append(("enter",)),
    )
    stub.config.instrument_id = INSTRUMENT
    stub.config.bar_type = BAR
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLASS, name), stub))
    _prime(stub, signals)
    return stub, calls, state


def _px(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=_px(high), low=_px(low), close=_px(close),
                           open=_px(close), volume=_px(1000.0), ts_event=0, ts_init=0)


def test_stop_uses_actual_average_fill_with_scaled_comparison():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    CLASS.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == [] and not stub._exit_pending
    CLASS.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    stub, calls, state = _bar_stub(long=True, signals=(True, False))
    CLASS.on_bar(stub, _market_bar(101.0, 89.0, 95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state["positions"] = [SimpleNamespace(avg_px_open=100.0)]  # still long, price recovered
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 99.0))
    assert calls[-2:] == [("cancel",), ("close", True)] and stub._exit_pending
    state["long"] = False
    state["positions"] = []
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 99.0))
    assert not stub._exit_pending


def test_stop_latch_waits_for_pending_orders_when_flat():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 99.0))
    assert calls == [("cancel",)] and stub._exit_pending


def test_restart_long_without_position_record_is_closed_through_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_existing_long_is_not_added_to():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False))
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def _config(**overrides):
    return CONFIG.parse(json.dumps({**_preset()["strategy"], **overrides}))


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLASS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
