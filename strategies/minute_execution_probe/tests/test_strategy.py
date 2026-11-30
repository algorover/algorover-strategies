from strategies.minute_execution_probe import MinuteExecutionProbe, MinuteExecutionProbeConfig


def test_package_exports():
    assert MinuteExecutionProbe.__name__ == "MinuteExecutionProbe"
    assert MinuteExecutionProbeConfig.__name__ == "MinuteExecutionProbeConfig"


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.minute_execution_probe import strategy as _module
from strategies.minute_execution_probe.strategy import MinuteExecutionProbe as _Strategy
from strategies.minute_execution_probe.strategy import MinuteExecutionProbeConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "minute-execution-probe"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.01)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- probe cycle, restart latch -----------------------------------------------------

from types import MethodType as _MethodType

_INSTRUMENT = "X.BINANCE"


def _probe_stub(*, own=False, pending=False, maker=None):
    calls = []
    state = {"own": own, "pending": pending, "inflight": False, "orders": []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT,
                 "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        cache=_NS(positions_open=lambda **kw: [1] if state["own"] else [],
                  orders_open=lambda **kw: state["orders"] or ([_NS(is_reduce_only=False, order_type=None)] if state["pending"] else []),
                  orders_inflight=lambda **kw: [1] if state["inflight"] else [],
                  instrument=lambda i: object()),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        cancel_order=lambda order: calls.append(("cancel_one",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        subscribe_bars=lambda bt: calls.append(("subscribe",)),
        log=_NS(error=lambda m: calls.append(("error",))), stop=lambda: calls.append(("stop",)),
        maker_exit_order_id=maker, close_after_cancel=False, _exit_pending=False,
    )
    stub._submit_market_entry = lambda price: calls.append(("enter",))
    for name in ("on_start", "on_bar", "_latch_exit", "_has_own_position"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _pbar():
    return _NS(bar_type="BT", close=_NS(as_double=lambda: 100.0))


def test_flat_bar_enters():
    stub, calls, _ = _probe_stub()
    stub.on_bar(_pbar())
    assert calls == [("enter",)]


def test_open_position_with_maker_exit_is_cancelled_then_closed():
    stub, calls, _ = _probe_stub(own=True, maker="O-1")
    stub.on_bar(_pbar())
    assert calls == [("cancel",)] and stub.close_after_cancel


def test_open_position_without_maker_exit_is_market_closed():
    stub, calls, _ = _probe_stub(own=True)
    stub.on_bar(_pbar())
    assert calls == [("close", True)]


def test_rejected_maker_exit_clears_stale_order_and_latches_close():
    stub, calls, state = _probe_stub(own=True, maker="O-1")
    event = _NS(client_order_id="O-1")
    stub.on_order_rejected = _MethodType(_Strategy.on_order_rejected, stub)

    stub.on_order_rejected(event)

    assert stub.maker_exit_order_id is None
    assert stub._exit_pending
    assert calls == [("close", True)]
    state["own"] = False
    stub.on_bar(_pbar())
    assert not stub._exit_pending


def test_restart_with_own_position_latches_reduce_only_close():
    stub, calls, state = _probe_stub(own=True)
    stub.on_start()
    assert stub._exit_pending and ("stop",) not in calls
    calls.clear()
    stub.on_bar(_pbar())
    assert calls == [("close", True)] and stub._exit_pending
    state.update(own=False, pending=True)
    stub.on_bar(_pbar())
    assert stub._exit_pending and ("enter",) not in calls
    state["pending"] = False
    stub.on_bar(_pbar())
    assert not stub._exit_pending and ("enter",) not in calls
    stub.on_bar(_pbar())
    assert calls[-1] == ("enter",)


@pytest.mark.parametrize("handler", ["on_order_denied", "on_order_rejected", "on_order_expired"])
def test_exit_failure_enters_compensation_and_ignores_duplicates(handler):
    # 只有当前退出单被拒才补偿；重复事件不会再提交平仓。
    stub, calls, state = _probe_stub(own=True, maker="exit-1")
    stub.on_order_rejected = _MethodType(_Strategy.on_order_rejected, stub)
    callback = _MethodType(getattr(_Strategy, handler), stub)
    callback(_NS(client_order_id="unrelated"))
    assert not calls and stub.maker_exit_order_id == "exit-1"
    callback(_NS(client_order_id="exit-1"))
    callback(_NS(client_order_id="exit-1"))
    assert calls == [("close", True)] and stub._exit_pending
    assert stub.maker_exit_order_id is None
    state["inflight"] = True
    stub.on_bar(_pbar())
    assert calls == [("close", True)]


def test_compensation_waits_for_cancel_and_preserves_working_close():
    stub, calls, state = _probe_stub(own=True, pending=True)
    stub._exit_pending = True
    stub.on_bar(_pbar())
    assert calls == [("cancel_one",)]
    state["pending"] = False
    calls.clear()
    state["orders"] = [_NS(is_reduce_only=True, order_type=_module.OrderType.MARKET)]
    stub.on_bar(_pbar())
    assert calls == [] and stub._exit_pending
    state["orders"] = []
    stub.on_bar(_pbar())
    assert calls == [("close", True)]
    state["own"] = False
    stub.on_bar(_pbar())
    assert not stub._exit_pending and ("enter",) not in calls


def test_late_partial_entry_and_exit_fills_do_not_recreate_maker_during_compensation():
    stub, calls, _ = _probe_stub(own=True)
    stub._exit_pending = True
    stub._submit_maker_exit = lambda *args: calls.append(("maker",))
    for side in (_module.OrderSide.BUY, _module.OrderSide.SELL):
        _Strategy.on_order_filled(stub, _NS(instrument_id=_INSTRUMENT, order_side=side))
    assert not calls and stub._exit_pending


def _split_fills(stub, side, fills, total):
    """Feed one order's fills; the cached order is closed only after the last one."""
    filled = 0.0
    for index, (quantity, price) in enumerate(fills):
        filled += quantity
        last = index == len(fills) - 1
        order = _NS(is_closed=last, filled_qty=total if last else filled, avg_px=100.25)
        stub.cache.order = lambda client_order_id, order=order: order
        _Strategy.on_order_filled(stub, _NS(instrument_id=_INSTRUMENT, order_side=side, client_order_id="O-1",
                                            last_qty=quantity, last_px=_NS(as_double=lambda price=price: price)))


def test_a_split_entry_gets_one_maker_exit_for_its_whole_fill():
    stub, calls, _ = _probe_stub(own=True)
    stub._submit_maker_exit = lambda price, quantity: calls.append(("maker", price, quantity))
    _split_fills(stub, _module.OrderSide.BUY, [(0.09, 100.0), (2.34, 100.2), (0.26, 100.4)], 2.69)
    assert calls == [("maker", 100.25, 2.69)]


def test_a_partly_filled_maker_exit_is_still_tracked():
    stub, calls, _ = _probe_stub(own=True, maker="O-1")
    stub.close_after_cancel = True
    stub.cache.order = lambda client_order_id: _NS(is_closed=False)
    _Strategy.on_order_filled(stub, _NS(instrument_id=_INSTRUMENT, order_side=_module.OrderSide.SELL,
                                        client_order_id="O-1"))
    assert stub.maker_exit_order_id == "O-1" and stub.close_after_cancel
    _split_fills(stub, _module.OrderSide.SELL, [(1.0, 100.0)], 1.0)
    assert stub.maker_exit_order_id is None and not stub.close_after_cancel


def test_native_order_expired_dispatch_clears_maker_exit_and_closes():
    # EP-634：真实派发 OrderExpired 后不再空撤单，进入只减仓退出补偿。
    from nautilus_trader.common.component import MessageBus, TestClock
    from nautilus_trader.core.uuid import UUID4
    from nautilus_trader.model.events import OrderExpired
    from nautilus_trader.model.identifiers import AccountId, ClientOrderId, TraderId, VenueOrderId
    from nautilus_trader.portfolio.portfolio import Portfolio
    from nautilus_trader.test_kit.stubs.component import TestComponentStubs

    class Probe(_Strategy):
        def on_start(self):
            pass

        def _has_own_position(self):
            return True

        def close_all_positions(self, instrument_id, **kwargs):
            self.closes.append(kwargs)

        def cancel_all_orders(self, instrument_id, *args, **kwargs):
            self.cancels.append(instrument_id)

    clock = TestClock()
    trader = TraderId("TEST-001")
    bus = MessageBus(trader_id=trader, clock=clock)
    cache = TestComponentStubs.cache()
    portfolio = Portfolio(msgbus=bus, cache=cache, clock=clock)
    strategy = Probe(_v3_config())
    strategy.closes, strategy.cancels = [], []
    strategy.register(trader_id=trader, portfolio=portfolio, msgbus=bus, cache=cache, clock=clock)
    strategy.start()
    try:
        strategy.instrument = object()
        strategy.maker_exit_order_id = "exit-1"
        event = OrderExpired(trader_id=trader, strategy_id=strategy.id,
                             instrument_id=strategy.config.instrument_id,
                             client_order_id=ClientOrderId("exit-1"), venue_order_id=VenueOrderId("V-1"),
                             account_id=AccountId("BINANCE-001"), event_id=UUID4(), ts_event=0, ts_init=0)
        strategy.handle_event(event)
        assert strategy.maker_exit_order_id is None and strategy._exit_pending
        assert strategy.closes == [{"reduce_only": True}]
        bar = _NS(bar_type=strategy.config.bar_type, close=_NS(as_double=lambda: 100.0))
        strategy.on_bar(bar)
        strategy.on_bar(bar)
        assert strategy.cancels == []
        assert strategy.closes == [{"reduce_only": True}] * 3
    finally:
        strategy.dispose()


def test_native_order_denied_dispatch_reaches_strategy_compensation():
    # 使用真实 Nautilus 事件派发，防止仅直接调用 Python 回调掩盖事件类型遗漏。
    from nautilus_trader.common.component import MessageBus, TestClock
    from nautilus_trader.core.uuid import UUID4
    from nautilus_trader.model.events import OrderDenied
    from nautilus_trader.model.identifiers import ClientOrderId, TraderId
    from nautilus_trader.portfolio.portfolio import Portfolio
    from nautilus_trader.test_kit.stubs.component import TestComponentStubs

    class Probe(_Strategy):
        def on_start(self):
            pass

        def _has_own_position(self):
            return True

        def close_all_positions(self, instrument_id, **kwargs):
            self.closes.append(kwargs)

    clock = TestClock()
    trader = TraderId("TEST-001")
    bus = MessageBus(trader_id=trader, clock=clock)
    cache = TestComponentStubs.cache()
    portfolio = Portfolio(msgbus=bus, cache=cache, clock=clock)
    strategy = Probe(_v3_config())
    strategy.closes = []
    strategy.register(trader_id=trader, portfolio=portfolio, msgbus=bus, cache=cache, clock=clock)
    strategy.start()
    try:
        strategy.maker_exit_order_id = "exit-1"
        event = OrderDenied(trader_id=trader, strategy_id=strategy.id,
                            instrument_id=strategy.config.instrument_id,
                            client_order_id=ClientOrderId("exit-1"), reason="unsupported order combination",
                            event_id=UUID4(), ts_init=0)
        strategy.handle_event(event)
        strategy.handle_event(event)
        assert strategy.maker_exit_order_id is None and strategy._exit_pending
        assert strategy.closes == [{"reduce_only": True}]
    finally:
        strategy.dispose()



def test_compensation_denial_waits_for_next_bar_without_recursive_resubmit():
    stub, calls, _ = _probe_stub(own=True, maker="exit-1")
    stub.on_order_rejected = _MethodType(_Strategy.on_order_rejected, stub)
    denied = _MethodType(_Strategy.on_order_denied, stub)
    denied(_NS(client_order_id="exit-1"))
    denied(_NS(client_order_id="market-close-1"))
    assert calls == [("close", True)] and stub._exit_pending
    stub.on_bar(_pbar())
    assert calls == [("close", True), ("close", True)]
