import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_fan_leg_long import EmaFanLegLong, EmaFanLegLongConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaFanLegLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaFanLegLong(config)
        self.assertEqual(len(strategy._emas), 8)

    def test_advance_synthetic_bars(self):
        config = EmaFanLegLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = EmaFanLegLong(config)
        bar_type = config.bar_type
        for i in range(260):
            price = 100.0 + i * 0.05
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 1:.2f}"),
                low=Price.from_str(f"{price - 1:.2f}"),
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
from nautilus_trader.model.enums import OrderSide

from strategies.ema_fan_leg_long import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaFanLegLong
V3_CONFIG = strategy_module.EmaFanLegLongConfig
SIZING = V3_CLASS._qty
SLUG = "ema-fan-leg-long"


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


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0, excluded=None):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = SIZING(stub, 100.0, *args)
    extra = {"exclude_order_ids": excluded} if excluded else {}
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0, **extra)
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


def test_v3_seventh_leg_fits_and_one_more_unit_is_rejected(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction / 7
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    last = _size(stub, 1 / 7, gross=6 * leg)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert float(last) == pytest.approx(leg / 200.0, abs=0.01)
    assert _size(stub, 1 / 7, gross=cap - leg + 1.0) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_same_bar_leg_counts_earlier_leg_exactly_once(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction / 7
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    prior = (("O-1", leg),)
    # The earlier leg is excluded from the snapshot and added back once.
    assert _size(stub, 1 / 7, prior, gross=cap - 2 * leg, excluded=("O-1",)) is not None
    event = _event(capsys)
    assert event["context"]["reserved_open_order_exposure"] == pytest.approx(leg)
    assert _size(stub, 1 / 7, prior, gross=cap - 2 * leg + 1.0, excluded=("O-1",)) is None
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
    {"stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.0005},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_flattened_list_parameters_keep_source_values():
    strategy = V3_CLASS(_v3_config())
    assert strategy._periods == (8, 13, 21, 34, 55, 89, 144, 233)
    assert strategy._enabled == (True,) * 8
    assert strategy._enabled_pairs == 7
    partial = V3_CLASS(_v3_config(enable_ema_3=False))
    assert partial._enabled_pairs == 5
    assert partial._leg_multiplier() == pytest.approx(1 / 5)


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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- order-path harness ------------------------------------------------------------


def _v3_bar(*, low=100.0, close=100.0):
    return SimpleNamespace(
        bar_type="signal",
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _harness(*, long=False, avg=100.0, qty=10.0, open_orders=(), events=(), active=(), leg_qty=None):
    calls = []
    state = SimpleNamespace(long=long, positions=[], orders=list(open_orders))
    if long:
        state.positions.append(SimpleNamespace(quantity=qty, is_long=True, avg_px_open=avg))
    cfg = {**_preset()["strategy"], "instrument_id": "TEST", "bar_type": "signal"}
    counter = iter(range(1, 100))
    stub = SimpleNamespace(
        config=SimpleNamespace(**cfg),
        id="S-1",
        signal_bar_type="signal",
        instrument=SimpleNamespace(multiplier=1.0,
                                   make_qty=lambda raw, round_down=False: SimpleNamespace(
                                       as_double=lambda: raw, value=raw)),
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
            market=lambda **kw: SimpleNamespace(kind="market", client_order_id=f"O-{next(counter)}", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
        _enabled=(True,) * 8, _enabled_pairs=7, _exit_pending=False,
    )
    for name, value in vars(V3_CLASS).items():
        if isinstance(value, _FunctionType):
            setattr(stub, name, MethodType(value, stub))
    stub._leg_active = [i in active for i in range(7)]
    stub._leg_qty = list(leg_qty) if leg_qty else [2.0 if i in active else 0.0 for i in range(7)]
    stub._advance = lambda bar, trade: list(events)
    setattr(stub, SIZING.__name__, _Mock(return_value=3.0))
    return stub, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def test_v3_same_bar_entries_pass_earlier_legs_to_sizing():
    stub, calls, _ = _harness(events=[(0, "enter"), (3, "enter")])
    stub.on_bar(_v3_bar(close=100.0))
    sizing = getattr(stub, SIZING.__name__)
    assert [c.args for c in sizing.call_args_list] == [
        (100.0, pytest.approx(1 / 7), ()),
        (100.0, pytest.approx(1 / 7), (("O-1", 300.0),)),
    ]
    assert len(_submitted(calls)) == 2
    assert stub._leg_active[0] and stub._leg_active[3]
    assert stub._leg_qty[0] == stub._leg_qty[3] == 3.0


def test_v3_all_seven_legs_active_blocks_further_entries_and_pending_blocks():
    stub, calls, _ = _harness(long=True, events=[(i, "enter") for i in range(7)], active=range(7))
    stub.on_bar(_v3_bar())
    getattr(stub, SIZING.__name__).assert_not_called()
    assert calls == []
    stub2, calls2, _ = _harness(open_orders=[object()], events=[(0, "enter")])
    stub2.on_bar(_v3_bar())
    getattr(stub2, SIZING.__name__).assert_not_called()
    assert calls2 == []


def test_v3_rejected_leg_stays_inactive():
    stub, calls, _ = _harness(events=[(2, "enter")])
    getattr(stub, SIZING.__name__).return_value = None
    stub.on_bar(_v3_bar())
    assert _submitted(calls) == [] and not stub._leg_active[2]


def test_v3_leg_exit_sells_leg_quantity_reduce_only_and_last_leg_closes_all():
    stub, calls, state = _harness(long=True, qty=4.0, events=[(1, "exit")], active=(1, 4))
    stub.on_bar(_v3_bar())
    (order,) = _submitted(calls)
    assert order.order_side == OrderSide.SELL and order.reduce_only is True
    assert order.quantity.as_double() == 2.0
    getattr(stub, SIZING.__name__).assert_not_called()
    calls.clear()
    stub._advance = lambda bar, trade: [(4, "exit")]
    stub.on_bar(_v3_bar())
    assert calls == [("close", "TEST", True)]
    assert not any(stub._leg_active)


def test_v3_long_stop_at_boundary_latches_until_flat():
    stub, calls, state = _harness(long=True, avg=100.0, active=(1,))
    pct = stub.config.stop_loss_pct
    stub.on_bar(_v3_bar(low=100.0 - pct + 0.01))
    assert calls == []
    stub._advance = lambda bar, trade: [(0, "enter")]
    stub.on_bar(_v3_bar(low=100.0 - pct))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True and not any(stub._leg_active)
    calls.clear()
    stub.on_bar(_v3_bar())
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.long = False
    state.positions = []
    state.orders = [object()]
    calls.clear()
    stub.on_bar(_v3_bar())
    assert calls == [("cancel_all", "TEST")] and stub._exit_pending is True
    getattr(stub, SIZING.__name__).assert_not_called()
    state.orders = []
    stub.on_bar(_v3_bar())
    assert stub._exit_pending is False
    getattr(stub, SIZING.__name__).assert_called_once()


def test_v3_restart_position_without_leg_state_is_closed_by_latch():
    stub, calls, _ = _harness(long=True, avg=200.0, events=[(0, "enter")])
    stub.on_bar(_v3_bar(low=199.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True
    getattr(stub, SIZING.__name__).assert_not_called()


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _harness(long=True, active=(0,))
    stub.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


if __name__ == "__main__":
    unittest.main()
