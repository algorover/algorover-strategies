import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_cross_dca_dual_trail_long import (
    EmaCrossDcaDualTrailLong,
    EmaCrossDcaDualTrailLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaCrossDcaDualTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaCrossDcaDualTrailLong(config)
        self.assertEqual(strategy.config.fast_ema_length, 9)

    def test_advance_synthetic_bars(self):
        config = EmaCrossDcaDualTrailLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            fast_ema_length=3,
            slow_ema_length=5,
            atr_length=3,
            warmup_days=10,
        )
        strategy = EmaCrossDcaDualTrailLong(config)
        bar_type = config.bar_type
        for i in range(20):
            price = 100.0 + i * 0.3
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 0.5:.2f}"),
                low=Price.from_str(f"{price - 0.5:.2f}"),
                close=Price.from_str(f"{price + 0.1:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import FunctionType as _FunctionType
from types import MethodType, SimpleNamespace
from unittest.mock import Mock as _Mock
from unittest.mock import patch

import pytest

from strategies.ema_cross_dca_dual_trail_long import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaCrossDcaDualTrailLong
V3_CONFIG = strategy_module.EmaCrossDcaDualTrailLongConfig
SIZING = V3_CLASS._qty
SLUG = "ema-cross-dca-dual-trail-long"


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


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = SIZING(stub, 100.0, *args)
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


def test_v3_last_safety_leg_fits_and_one_more_unit_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    budget = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    earlier = budget * (1.0 + cfg.so1_size_multiplier)  # base + SO1 still open at entry value
    last = _size(stub, cfg.so2_size_multiplier, gross=earlier)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert float(last) == pytest.approx(budget * cfg.so2_size_multiplier / 200.0, abs=0.01)
    assert _size(stub, cfg.so2_size_multiplier, gross=earlier + 1.0) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    # The last leg counts a reserved (unfilled) earlier leg exactly like a filled one.
    assert _size(stub, cfg.so2_size_multiplier, gross=budget, reserved=earlier - budget + 1.0) is None
    _event(capsys)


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


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"order_fraction": 0.3},
    {"so2_size_multiplier": 2.0},
    {"trail_stop_pct": 0.05},
    {"lock_in_trail_pct": 100.0},
    {"fast_ema_length": 21},
])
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
    cfg = strategy.config
    legs = cfg.order_fraction * (1 + cfg.so1_size_multiplier + cfg.so2_size_multiplier)
    assert cfg.order_fraction <= legs <= cfg.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["trail_stop_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- order-path harness ------------------------------------------------------------


def _v3_bar(*, low=100.0, high=110.0, close=105.0):
    return SimpleNamespace(
        bar_type="signal",
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _harness(*, long=False, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    state = SimpleNamespace(long=long, positions=[], orders=list(open_orders))
    if long:
        state.positions.append(SimpleNamespace(quantity=1.0, is_long=True, avg_px_open=avg))
    cfg = {**_preset()["strategy"], "use_atr_spacing": False, **config,
           "instrument_id": "TEST", "bar_type": "signal"}
    stub = SimpleNamespace(
        config=SimpleNamespace(**cfg),
        id="S-1",
        signal_bar_type="signal",
        instrument=SimpleNamespace(multiplier=1.0),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: False,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
        _bar_count=10, _last_base_bar=-10_000, _base_entry_price=0.0, _open_legs=0,
        _highest=0.0, _lock_in_active=False, _lock_in_peak=0.0, _exit_pending=False,
    )
    for name, value in vars(V3_CLASS).items():
        if isinstance(value, _FunctionType):
            setattr(stub, name, MethodType(value, stub))
    for name, value in {"_advance": lambda bar, trade: (False, False), **(attrs or {})}.items():
        setattr(stub, name, value)
    setattr(stub, SIZING.__name__, _Mock(return_value=3.0))
    return stub, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def test_v3_base_entry_sizes_one_leg_and_pending_blocks():
    stub, calls, _ = _harness(attrs={"_advance": lambda bar, trade: (True, False)})
    stub.on_bar(_v3_bar(close=100.0))
    getattr(stub, SIZING.__name__).assert_called_once_with(100.0, 1.0)
    assert len(_submitted(calls)) == 1 and stub._open_legs == 1
    stub2, calls2, _ = _harness(open_orders=[object()],
                                attrs={"_advance": lambda bar, trade: (True, False)})
    stub2.on_bar(_v3_bar())
    getattr(stub2, SIZING.__name__).assert_not_called()
    assert calls2 == []


def test_v3_safety_legs_use_multipliers_and_stop_after_third_leg():
    stub, calls, _ = _harness(long=True, avg=100.0, attrs={
        "_base_entry_price": 100.0, "_open_legs": 1, "_highest": 100.0})
    stub.on_bar(_v3_bar(close=95.9))  # 4% fallback spacing: SO1 at 96
    getattr(stub, SIZING.__name__).assert_called_once_with(95.9, stub.config.so1_size_multiplier)
    assert stub._open_legs == 2
    stub.on_bar(_v3_bar(close=92.1))  # SO2 at 92, trail at 92
    stub.on_bar(_v3_bar(close=92.0))
    assert getattr(stub, SIZING.__name__).call_args.args == (92.0, stub.config.so2_size_multiplier)
    assert stub._open_legs == 3
    getattr(stub, SIZING.__name__).reset_mock()
    stub.on_bar(_v3_bar(close=92.0))
    getattr(stub, SIZING.__name__).assert_not_called()


def test_v3_rejected_leg_does_not_advance_leg_count():
    stub, calls, _ = _harness(long=True, avg=100.0, attrs={
        "_base_entry_price": 100.0, "_open_legs": 1, "_highest": 100.0})
    getattr(stub, SIZING.__name__).return_value = None
    stub.on_bar(_v3_bar(close=95.0))
    assert stub._open_legs == 1 and _submitted(calls) == []


def test_v3_trail_breach_latches_reduce_only_close_until_flat():
    stub, calls, state = _harness(long=True, avg=100.0, attrs={
        "_base_entry_price": 100.0, "_open_legs": 3, "_highest": 100.0,
        "_advance": lambda bar, trade: (True, False)})
    stub.on_bar(_v3_bar(close=91.9))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True and stub._open_legs == 0
    calls.clear()
    stub.on_bar(_v3_bar(close=91.9))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long = False
    state.positions = []
    state.orders = [object()]
    calls.clear()
    stub.on_bar(_v3_bar())
    assert calls == [("cancel_all", "TEST")] and stub._exit_pending is True
    getattr(stub, SIZING.__name__).assert_not_called()
    state.orders = []
    stub.on_bar(_v3_bar(close=100.0))
    assert stub._exit_pending is False


def test_v3_restart_position_without_state_rebuilds_trail_from_average_fill():
    stub, calls, _ = _harness(long=True, avg=200.0)
    stub.on_bar(_v3_bar(close=190.0))  # above 200 x 0.92
    assert calls == [] and stub._highest == 200.0 and stub._open_legs == 3
    getattr(stub, SIZING.__name__).assert_not_called()
    stub.on_bar(_v3_bar(close=183.9))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _harness(long=True)
    stub.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


if __name__ == "__main__":
    unittest.main()
