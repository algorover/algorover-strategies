"""Strategy Refactor V3 contract tests: managed sizing, exposure gate and risk exits."""

import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.engulfing_breakout_confirmation import strategy as module
from strategies.engulfing_breakout_confirmation.strategy import EngulfingBreakoutConfirmation, EngulfingBreakoutConfirmationConfig


PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "engulfing-breakout-confirmation"
CLS = EngulfingBreakoutConfirmation
SIZING = "_position_quantity"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> EngulfingBreakoutConfirmationConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return EngulfingBreakoutConfirmationConfig(**values)


def test_recommended_preset_is_loadable_and_consistent():
    preset = _preset()
    config = _config_from_preset()
    CLS(config)
    market = preset["backtest"]["markets"][0]
    venue = preset["backtest"]["venues"][market["venue"]]
    assert str(config.instrument_id) == market["instrument_id"]
    assert str(config.bar_type) == market["bar_type"]
    for legacy in ("notional_fraction", "quantity", "trade_size", "order_quantity", "entry_quantity"):
        assert legacy not in preset["strategy"]
    assert config.initial_capital == venue["starting_balance"]
    assert config.leverage == venue["default_leverage"]
    # Old default: notional_fraction 0.1 x balance at 1x venue leverage.
    assert config.leverage * config.order_fraction == pytest.approx(0.1, rel=1e-3)
    assert config.order_fraction <= config.max_total_exposure_fraction <= 1.0
    assert config.max_equivalent_leverage >= config.leverage


def test_manifest_declarations_match_preset():
    manifest = _manifest()
    preset = _preset()
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert list(definitions) == list(preset["strategy"])
    for item in definitions.values():
        assert set(item) <= {"name", "path", "role", "value_source", "editable", "value_type",
                              "unit", "constraints", "description"}
        assert item["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private"
    assert envelope["editable"] is False
    for name in ():
        assert definitions[name]["constraints"]["minimum"] > 0
    profile = manifest["execution_profile"]
    leverage = preset["strategy"]["leverage"]
    assert profile["default_leverage"] == leverage
    assert profile["required_leverage"] == leverage
    assert profile["maximum_supported_leverage"] >= leverage
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert profile["benchmark_directionality"] == "long_short"
    assert profile["shorting_supported"] is True
    for variant in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == leverage
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert any(control.get("loss_exit") for control in manifest["risk_controls"])
    for text in manifest["limitations"] + manifest["capabilities"]:
        assert len(text) <= 256


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.2, "max_total_exposure_fraction": 0.15}, {"leverage": 0.5}, {"max_total_exposure_fraction": 1.5}, {"confirmation_count": 11}])
def test_invalid_managed_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config_from_preset(**overrides))


# ------------------------------------------------------------------ sizing


def _sizing_strategy(**config):
    values = dict(_preset()["strategy"])
    values.update(config)
    return SimpleNamespace(
        config=SimpleNamespace(**values),
        portfolio=object(),
        cache=object(),
        instrument=SimpleNamespace(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(CLS, SIZING)(strategy, price)
    reader.assert_called_once_with(
        strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=price,
    )
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0, 4.0])
def test_sizing_is_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage, max_equivalent_leverage=leverage)
    cfg = strategy.config
    quantity = _size(strategy)
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]
    assert event["context"]["target_notional"] == pytest.approx(
        cfg.initial_capital * leverage * cfg.order_fraction
    )


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    cfg = strategy.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        result = _size(strategy, gross=cap)
    elif kind == "reservation":
        result = _size(strategy, reserved=cap)
    assert result is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["strategy_slug"] == SLUG
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "capital_fraction_decision"
    ]
    assert calls
    for call in calls:
        assert {
            "current_equity",
            "current_gross_exposure",
            "reserved_open_order_exposure",
            "max_equivalent_leverage",
        } <= {keyword.arg for keyword in call.keywords}
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not attributes & {"balance_total", "balance_free", "account_for_venue"}


# --------------------------------------------------------- order-path harness


def _num(value):
    return SimpleNamespace(as_double=lambda: value)


class _Px(float):
    def as_double(self):
        return float(self)


def _sbar(low=100.0, high=110.0, close=105.0, open_=104.0, bar_type="signal", ts=0, volume=1.0):
    return SimpleNamespace(
        bar_type=bar_type, low=_num(low), high=_num(high), close=_num(close), open=_num(open_),
        volume=_num(volume), ts_event=ts,
    )


def _harness(*, long=False, short=False, avg=100.0, open_orders=(), close_fills=False, **config):
    calls = []
    state = SimpleNamespace(long=long, short=short, avg=avg, orders=list(open_orders))

    def close_all(ident, reduce_only=False):
        calls.append(("close", ident, reduce_only))
        if close_fills:
            state.long = state.short = False
            strategy.on_position_closed(object())

    values = dict(_preset()["strategy"])
    values.update(instrument_id="TEST", bar_type="signal")
    values.update(config)
    real = CLS(_config_from_preset())
    strategy = SimpleNamespace(**vars(real))
    vars(strategy).update(
        config=SimpleNamespace(**values),
        id="strategy",
        instrument=SimpleNamespace(
            price_increment=_Px(0.01),
            multiplier=1.0,
            make_qty=lambda raw, round_down=True: raw,
            make_price=lambda value: value,
        ),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
            is_flat=lambda ident: not (state.long or state.short),
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: (
                [SimpleNamespace(avg_px_open=state.avg, quantity=3.0)]
                if (state.long or state.short) else []
            ),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", **kw),
            bracket=lambda **kw: SimpleNamespace(kind="bracket", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        submit_order_list=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=close_all,
        log=SimpleNamespace(warning=lambda *a, **k: None, error=lambda *a, **k: None,
                            info=lambda *a, **k: None),
    )
    for attr in ("signal_bar_type", "base_bar_type"):
        if attr in vars(strategy):
            setattr(strategy, attr, "signal")
    for klass in reversed(CLS.__mro__):
        if klass.__module__ != module.__name__:
            continue
        for name, value in vars(klass).items():
            if isinstance(value, FunctionType) and name not in ("__init__",):
                setattr(strategy, name, MethodType(value, strategy))
    setattr(strategy, SIZING, Mock(return_value=3.0))
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _sized(strategy):
    return getattr(strategy, SIZING)


def test_shutdown_cancels_and_closes_reduce_only():
    strategy, calls, _ = _harness(long=True)
    strategy.unsubscribe_bars = lambda bar_type: calls.append(("unsubscribe", bar_type))
    strategy.on_stop()
    assert ("cancel_all", "TEST") in calls
    assert ("close", "TEST", True) in calls
    assert not _submitted(calls)


# ---------------------------------------------------------------- behaviour
from nautilus_trader.model.enums import OrderType

from strategies.engulfing_breakout_confirmation.strategy import TradeSetup


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.engulfing_breakout_confirmation.strategy as strategy_module

    class Recorder:
        def __init__(self, strategy):
            self.strategy = strategy

        def submit_bracket(self, **kwargs):
            order_list = self.strategy.order_factory.bracket(**kwargs)
            self.strategy.submit_order_list(order_list)
            return order_list

        def submit_oco(self, order_list):
            self.strategy.submit_order_list(order_list)

    monkeypatch.setattr(strategy_module, "contingent_orders", Recorder)


def _stop_order():
    return SimpleNamespace(is_reduce_only=True, order_type=OrderType.STOP_MARKET)


def _setup(strategy, setup):
    strategy.signal_state = SimpleNamespace(evaluate=lambda *a, **k: setup)
    strategy.previous = module.Candle(100.0, 101.0, 99.0, 100.0)


def test_flat_setup_sizes_one_bracket_entry():
    strategy, calls, _ = _harness()
    _setup(strategy, TradeSetup(direction="LONG", stop_price=95.0, target_price=110.0))
    strategy._process_bar(_sbar(close=100.0), allow_orders=True)
    _sized(strategy).assert_called_once_with(100.0)
    order = _submitted(calls)[0]
    assert order.kind == "bracket"
    assert order.order_side == OrderSide.BUY
    assert order.sl_trigger_price == 95.0 and order.tp_price == 110.0


def test_warmup_never_orders():
    strategy, calls, _ = _harness()
    _setup(strategy, TradeSetup(direction="SHORT", stop_price=105.0, target_price=90.0))
    strategy._process_bar(_sbar(close=100.0), allow_orders=False)
    _sized(strategy).assert_not_called()
    assert calls == []


def test_protected_position_holds_and_blocks_new_openings():
    strategy, calls, _ = _harness(long=True, open_orders=[_stop_order()])
    _setup(strategy, TradeSetup(direction="SHORT", stop_price=105.0, target_price=90.0))
    strategy._process_bar(_sbar(), allow_orders=True)
    assert calls == [] and strategy._exit_pending is False
    _sized(strategy).assert_not_called()


def test_restart_unprotected_position_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(short=True)
    _setup(strategy, TradeSetup(direction="LONG", stop_price=95.0, target_price=110.0))
    strategy._process_bar(_sbar(), allow_orders=True)
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    _sized(strategy).assert_not_called()
    calls.clear()
    strategy._process_bar(_sbar(), allow_orders=True)
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.short = False
    state.orders = [object()]
    calls.clear()
    strategy._process_bar(_sbar(), allow_orders=True)
    assert calls == [("cancel_all", "TEST")] and strategy._exit_pending is True
    state.orders = []
    strategy._process_bar(_sbar(), allow_orders=True)
    assert strategy._exit_pending is False
    _sized(strategy).assert_not_called()


def test_take_profit_limit_alone_is_not_protection():
    limit = SimpleNamespace(is_reduce_only=True, order_type=OrderType.LIMIT)
    strategy, calls, _ = _harness(long=True, open_orders=[limit])
    _setup(strategy, None)
    strategy._process_bar(_sbar(), allow_orders=True)
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_pending_opening_blocks_new_entry():
    strategy, calls, _ = _harness(open_orders=[object()])
    _setup(strategy, TradeSetup(direction="LONG", stop_price=95.0, target_price=110.0))
    strategy._process_bar(_sbar(), allow_orders=True)
    _sized(strategy).assert_not_called()
