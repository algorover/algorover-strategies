import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_di_crossover_daily_trading_strategy import (
    DualDiCrossoverDailyTradingStrategy,
    DualDiCrossoverDailyTradingStrategyConfig,
)
from strategies.dual_di_crossover_daily_trading_strategy.strategy import (
    _DualDiSignal,
    _bracket_prices,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualDiCrossoverDailyTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            atr_multiplier=1.0,
            di_length=14,
            initial_capital=100000.0,
            order_fraction=0.1,
        )
        strategy = DualDiCrossoverDailyTradingStrategy(config)
        self.assertEqual(float(strategy.config.atr_multiplier), 1.0)
        self.assertEqual(int(strategy.config.di_length), 14)

    def test_signal_reports_both_cross_directions(self):
        signal = _DualDiSignal(di_length=1, atr_length=1)
        bars = [
            (10.0, 9.0, 9.5),
            (11.0, 9.5, 10.5),
            (10.5, 8.0, 8.5),
            (12.0, 9.0, 11.0),
        ]
        directions = [signal.update(*bar) for bar in bars]
        self.assertEqual(directions, [0, 0, -1, 1])

    def test_source_stop_and_take_profit_multiples(self):
        self.assertEqual(_bracket_prices(OrderSide.BUY, 100.0, 5.0, 1.0), (95.0, 110.0))
        self.assertEqual(_bracket_prices(OrderSide.SELL, 100.0, 5.0, 1.0), (105.0, 90.0))

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DualDiCrossoverDailyTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            atr_multiplier=strategy_data["atr_multiplier"],
            di_length=strategy_data["di_length"],
            warmup_days=strategy_data["warmup_days"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(int(config.warmup_days), int(config.di_length))

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dual_di_crossover_daily_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualDiCrossoverDailyTradingStrategy)
        self.assertIs(descriptor.config_cls, DualDiCrossoverDailyTradingStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.dual_di_crossover_daily_trading_strategy import strategy as strategy_module  # noqa: E402


@pytest.fixture(autouse=True)
def _contingent_orders_recorder(monkeypatch):
    """EP-299: the strategy submits brackets/OCO pairs through contingent_orders(self), which these stubs
    cannot host; record the order list it would build on the stub's submit_order_list instead."""
    import strategies.dual_di_crossover_daily_trading_strategy.strategy as strategy_module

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

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
CLS = DualDiCrossoverDailyTradingStrategy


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
        result = CLS._quantity(stub, 100.0)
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
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(cfg["initial_capital"] * 2.0 * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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


def _bar_stub(*, long=False, short=False, pending=False, direction=0, atr=5.0):
    calls = []
    state = {"positions": [object()] if (long or short) else [], "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _signal=SimpleNamespace(atr=atr), _deferred_entry=None, _exit_pending=False,
        _advance=lambda bar: direction,
        _restart_guard=lambda close: False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_bracket=lambda side, price, atr: calls.append(("enter", side, price, atr)),
    )
    stub._is_flat = MethodType(CLS._is_flat, stub)
    return stub, calls, state


def _market_bar(close):
    return SimpleNamespace(bar_type=BAR, close=SimpleNamespace(as_double=lambda: close))


def test_flat_cross_enters_bracket():
    stub, calls, _ = _bar_stub(direction=-1)
    CLS.on_bar(stub, _market_bar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("enter", OrderSide.SELL, 100.0, 5.0)]


def test_flat_cross_with_pending_order_does_not_enter():
    stub, calls, _ = _bar_stub(direction=1, pending=True)
    CLS.on_bar(stub, _market_bar(100.0))
    assert not [c for c in calls if c[0] == "enter"]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, direction=1)
    CLS.on_bar(stub, _market_bar(101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0, 5.0)
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (OrderSide.BUY, 101.0, 5.0)
    state["positions"] = []
    state["pending"] = True
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub._deferred_entry = (OrderSide.BUY, 101.0, 5.0)
    state["pending"] = False
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0, 5.0)


def test_same_side_cross_is_ignored():
    stub, calls, _ = _bar_stub(long=True, direction=1)
    CLS.on_bar(stub, _market_bar(100.0))
    assert calls == []


def test_bracket_loss_exit_is_reduce_only_stop_at_atr_distance():
    captured = {}
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, atr_multiplier=2.0),
        instrument=SimpleNamespace(make_price=lambda p: p),
        _quantity=lambda price: 1.5,
        order_factory=SimpleNamespace(bracket=lambda **kw: captured.update(kw) or "LIST"),
        submit_order_list=lambda orders: captured.update(submitted=orders),
    )
    CLS._enter_bracket(stub, OrderSide.BUY, 100.0, 5.0)
    assert captured["sl_trigger_price"] == 90.0 and captured["tp_price"] == 120.0
    assert captured["quantity"] == 1.5 and captured["submitted"] == "LIST"


def test_bracket_not_sized_when_stop_price_invalid():
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, atr_multiplier=2.0),
        _quantity=lambda price: pytest.fail("must not size"),
    )
    CLS._enter_bracket(stub, OrderSide.BUY, 10.0, 5.0)


def _restart_stub(*, long=True, orders=(), inflight=False, positions=None, atr=5.0):
    calls = []
    position = SimpleNamespace(avg_px_open=100.0, is_long=long, quantity=2.0)
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT, atr_multiplier=2.0),
        instrument=SimpleNamespace(make_price=lambda p: p),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: not long),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [object()] if inflight else [],
            orders_open=lambda **kw: list(orders),
            positions_open=lambda **kw: [position] if positions is None else positions,
        ),
        _signal=SimpleNamespace(atr=atr), _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: True,
        order_factory=SimpleNamespace(
            stop_market=lambda **kw: ("stop", kw), limit=lambda **kw: ("limit", kw),
        ),
        submit_order=lambda order: calls.append(order),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    stub._latch_exit = MethodType(CLS._latch_exit, stub)
    return stub, calls


def test_restart_missing_stop_is_resubmitted_reduce_only_from_avg_px_open():
    stub, calls = _restart_stub(long=True)
    assert CLS._restart_guard(stub, 99.0) is False
    (kind, stop), (_, target) = calls
    assert kind == "stop" and stop["trigger_price"] == 90.0 and stop["reduce_only"] is True
    assert stop["order_side"] == OrderSide.SELL and stop["quantity"] == 2.0
    assert target["price"] == 120.0 and target["reduce_only"] is True
    resting = SimpleNamespace(is_reduce_only=True, order_type=strategy_module.OrderType.STOP_MARKET)
    for present in (_restart_stub(orders=[resting]), _restart_stub(inflight=True)):
        assert CLS._restart_guard(present[0], 99.0) is False and present[1] == []


@pytest.mark.parametrize("kwargs, close", [
    ({"positions": []}, 99.0), ({"atr": None}, 99.0), ({}, 89.0),
])
def test_restart_without_record_atr_or_with_crossed_stop_latches_close(kwargs, close):
    stub, calls = _restart_stub(**kwargs)
    assert CLS._restart_guard(stub, close) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualDiCrossoverDailyTradingStrategyConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2, "max_total_exposure_fraction": 0.12},
    {"order_fraction": 0.1, "max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert profile["shorting_supported"] is True
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["atr_multiplier"]["constraints"]["exclusive_minimum"] == 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()
