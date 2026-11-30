import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.grid_strategy_with_moving_average_lines import (
    GridStrategyWithMovingAverageLines,
    GridStrategyWithMovingAverageLinesConfig,
)
from strategies.grid_strategy_with_moving_average_lines.strategy import GridSignalEngine


class GridStrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = GridStrategyWithMovingAverageLinesConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            ma_length=100,
            ma_type="SMA",
            grid_logic="ATR",
            band_multiplier=2.5,
            atr_length=100,
            order_fraction=0.1,
            max_open_legs=10,
        )
        strategy = GridStrategyWithMovingAverageLines(config)
        self.assertEqual(strategy.config.ma_length, 100)
        self.assertEqual(strategy.config.atr_length, 100)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = GridStrategyWithMovingAverageLinesConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.ma_length)

    def test_signal_engine_enters_on_crossunder_and_exits_on_crossover(self):
        engine = GridSignalEngine(1, "SMA", "Percent", 1.0)
        for _ in range(5):
            engine.update(high=100.0, low=100.0, close=100.0, open_price=100.0)
        entered = engine.update(high=100.0, low=98.5, close=99.0, open_price=100.0)
        self.assertIn(7, entered.entries)
        exited = engine.update(high=101.0, low=99.0, close=100.5, open_price=99.0)
        self.assertIn(7, exited.exits)

    def test_atr_length_input_does_not_change_source_signal_engine(self):
        first = GridStrategyWithMovingAverageLinesConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"
            ),
            atr_length=7,
        )
        second = GridStrategyWithMovingAverageLinesConfig(
            instrument_id=first.instrument_id,
            bar_type=first.bar_type,
            atr_length=200,
        )
        first_strategy = GridStrategyWithMovingAverageLines(first)
        second_strategy = GridStrategyWithMovingAverageLines(second)
        self.assertEqual(first_strategy._signals.ma_length, second_strategy._signals.ma_length)

    def test_historical_updates_do_not_create_open_leg_state(self):
        engine = GridSignalEngine(1, "SMA", "Percent", 1.0)
        for _ in range(5):
            engine.update(
                high=100.0,
                low=100.0,
                close=100.0,
                open_price=100.0,
                evaluate=False,
            )
        signals = engine.update(
            high=100.0,
            low=98.5,
            close=99.0,
            open_price=100.0,
            evaluate=False,
        )
        self.assertEqual(signals.entries, ())
        self.assertFalse(any(engine.active))



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import FunctionType as _FunctionType
from types import MethodType, SimpleNamespace
from unittest.mock import Mock as _Mock
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.grid_strategy_with_moving_average_lines import strategy as strategy_module
from strategies.grid_strategy_with_moving_average_lines.strategy import GridSignals

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.GridStrategyWithMovingAverageLines
V3_CONFIG = strategy_module.GridStrategyWithMovingAverageLinesConfig
SIZING = V3_CLASS._qty
SLUG = "grid-strategy-with-moving-average-lines"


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


def test_v3_last_allowed_leg_fits_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    legs = cfg.max_open_legs
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    last = _size(stub, gross=(legs - 1) * leg)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert float(last) == pytest.approx(leg / 200.0, abs=0.01)
    assert _size(stub, gross=legs * leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(stub, gross=(legs - 1) * leg + 1.0) is None
    _event(capsys)


def test_v3_same_bar_leg_counts_earlier_leg_exactly_once(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    prior = (("O-1", leg),)
    assert _size(stub, prior, gross=cap - 2 * leg, excluded=("O-1",)) is not None
    event = _event(capsys)
    assert event["context"]["reserved_open_order_exposure"] == pytest.approx(leg)
    assert _size(stub, prior, gross=cap - 2 * leg + 1.0, excluded=("O-1",)) is None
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
    {"order_fraction": 0.11},
    {"max_open_legs": 11},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.0005},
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
    assert cfg.order_fraction * cfg.max_open_legs <= cfg.max_total_exposure_fraction <= 1
    # Source cash_per_order 10000 on the 100000 starting balance.
    assert cfg.initial_capital * cfg.leverage * cfg.order_fraction == pytest.approx(10000.0)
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
        high=SimpleNamespace(as_double=lambda: max(close, low)),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
        open=SimpleNamespace(as_double=lambda: close),
    )


class _FakeEngine:
    def __init__(self, entries=(), exits=(), active=()):
        self.active = [i in active for i in range(15)]
        self.set(entries, exits)

    def set(self, entries=(), exits=()):
        self.entries, self.exits = tuple(entries), tuple(exits)

    def update(self, high, low, close, open_price, evaluate=True):
        for index in self.entries:
            self.active[index] = True
        for index in self.exits:
            self.active[index] = False
        return GridSignals(entries=self.entries, exits=self.exits)


def _harness(*, long=False, avg=100.0, qty=10.0, open_orders=(), entries=(), exits=(), active=(),
             leg_qty=2.0):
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
        _exit_pending=False,
        _leg_orders={},
    )
    for name, value in vars(V3_CLASS).items():
        if isinstance(value, _FunctionType):
            setattr(stub, name, MethodType(value, stub))
    stub._signals = _FakeEngine(entries, exits, active)
    stub._leg_quantities = [leg_qty if i in active else None for i in range(15)]
    setattr(stub, SIZING.__name__, _Mock(return_value=3.0))
    return stub, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def test_v3_same_bar_entries_pass_earlier_legs_to_sizing():
    stub, calls, _ = _harness(entries=(2, 5))
    stub.on_bar(_v3_bar(close=100.0))
    sizing = getattr(stub, SIZING.__name__)
    assert [c.args for c in sizing.call_args_list] == [
        (100.0, ()),
        (100.0, (("O-1", 300.0),)),
    ]
    orders = _submitted(calls)
    assert len(orders) == 2 and all(o.order_side == OrderSide.BUY for o in orders)
    assert stub._leg_quantities[2] == stub._leg_quantities[5] == 3.0
    assert stub._leg_orders == {"O-1": 2, "O-2": 5}


def test_v3_leg_count_bound_blocks_entry_beyond_max_open_legs():
    legs = _preset()["strategy"]["max_open_legs"]
    stub, calls, _ = _harness(long=True, active=range(legs - 1), entries=(legs - 1, legs))
    stub.on_bar(_v3_bar())
    assert getattr(stub, SIZING.__name__).call_count == 1
    assert len(_submitted(calls)) == 1
    assert stub._leg_quantities[legs - 1] == 3.0
    assert stub._leg_quantities[legs] is None and stub._signals.active[legs] is False


def test_v3_rejected_sizing_releases_grid_flag():
    stub, calls, _ = _harness(entries=(4,))
    getattr(stub, SIZING.__name__).return_value = None
    stub.on_bar(_v3_bar())
    assert _submitted(calls) == []
    assert stub._leg_quantities[4] is None and stub._signals.active[4] is False


def test_v3_denied_or_rejected_entry_releases_leg():
    stub, calls, _ = _harness(entries=(3,))
    stub.on_bar(_v3_bar())
    stub.on_order_rejected(SimpleNamespace(client_order_id="O-1"))
    assert stub._leg_quantities[3] is None and stub._signals.active[3] is False
    stub2, _, _ = _harness(entries=(6,))
    stub2.on_bar(_v3_bar())
    stub2.on_order_filled(SimpleNamespace(client_order_id="O-1"))
    stub2.on_order_denied(SimpleNamespace(client_order_id="O-1"))
    assert stub2._leg_quantities[6] == 3.0


def test_v3_leg_exit_sells_leg_quantity_reduce_only_and_last_leg_closes_all():
    stub, calls, state = _harness(long=True, qty=4.0, exits=(1,), active=(1, 4))
    stub.on_bar(_v3_bar())
    (order,) = _submitted(calls)
    assert order.order_side == OrderSide.SELL and order.reduce_only is True
    assert order.quantity.as_double() == 2.0
    getattr(stub, SIZING.__name__).assert_not_called()
    calls.clear()
    stub._signals.set(exits=(4,))
    stub.on_bar(_v3_bar())
    assert calls == [("close", "TEST", True)]
    assert all(q is None for q in stub._leg_quantities)


def test_v3_same_bar_entry_and_exit_sells_unfilled_leg_reduce_only():
    stub, calls, _ = _harness(entries=(2,), exits=(2,))
    stub.on_bar(_v3_bar())
    buy, sell = _submitted(calls)
    assert buy.order_side == OrderSide.BUY and buy.quantity == 3.0
    assert sell.order_side == OrderSide.SELL and sell.reduce_only is True
    assert sell.quantity.as_double() == 3.0
    assert stub._leg_quantities[2] is None and stub._leg_orders == {}


def test_v3_leg_exit_is_capped_by_actual_position():
    stub, calls, _ = _harness(long=True, qty=1.5, exits=(1,), active=(1, 4))
    stub.on_bar(_v3_bar())
    (order,) = _submitted(calls)
    assert order.reduce_only is True and order.quantity.as_double() == 1.5


def test_v3_long_stop_at_boundary_latches_until_flat():
    stub, calls, state = _harness(long=True, avg=100.0, active=(1,))
    pct = stub.config.stop_loss_pct
    stub.on_bar(_v3_bar(low=100.0 - pct + 0.01))
    assert calls == []
    stub._signals.set(entries=(0,))
    stub.on_bar(_v3_bar(low=100.0 - pct))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True
    assert all(q is None for q in stub._leg_quantities) and not any(stub._signals.active)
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


def test_v3_restart_position_without_leg_state_keeps_stop_from_average_fill():
    # No leg state after a restart: the stop is rebuilt from avg_px_open every bar.
    stub, calls, _ = _harness(long=True, avg=200.0)
    pct = stub.config.stop_loss_pct
    stub.on_bar(_v3_bar(low=200.0 * (100.0 - pct) / 100.0 + 0.01))
    assert calls == []
    stub.on_bar(_v3_bar(low=200.0 * (100.0 - pct) / 100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True
    getattr(stub, SIZING.__name__).assert_not_called()


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _harness(long=True, active=(0,))
    stub.on_stop()
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


if __name__ == "__main__":
    unittest.main()
