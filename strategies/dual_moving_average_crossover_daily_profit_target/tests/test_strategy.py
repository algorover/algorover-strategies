import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import PositionSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_crossover_daily_profit_target import (
    DualMovingAverageCrossoverDailyProfitTarget,
    DualMovingAverageCrossoverDailyProfitTargetConfig,
)
from strategies.dual_moving_average_crossover_daily_profit_target.strategy import (
    combined_stop_price,
    crossover_signal,
)


class SourceBehaviorTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualMovingAverageCrossoverDailyProfitTargetConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            fast_length=9,
            slow_length=21,
            daily_target=200.0,
            stop_loss_amount=100.0,
            trail_offset=20.0,
            warmup_days=2,
            initial_capital=100000.0,
            order_fraction=0.00075065,
            max_total_exposure_fraction=0.00091,
        )
        DualMovingAverageCrossoverDailyProfitTarget(config)

    def test_crossover_direction_matches_pine(self):
        self.assertEqual(crossover_signal(99.0, 100.0, 101.0, 100.0), 1)
        self.assertEqual(crossover_signal(101.0, 100.0, 99.0, 100.0), -1)
        self.assertEqual(crossover_signal(99.0, 100.0, 99.5, 100.0), 0)

    def test_combined_stop_uses_tighter_level(self):
        self.assertEqual(combined_stop_price(PositionSide.LONG, 1000, 1040, 100, 20), 1020)
        self.assertEqual(combined_stop_price(PositionSide.SHORT, 1000, 960, 100, 20), 980)


class PackageContractTests(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = DualMovingAverageCrossoverDailyProfitTargetConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_length=strategy["fast_length"],
            slow_length=strategy["slow_length"],
            daily_target=strategy["daily_target"],
            stop_loss_amount=strategy["stop_loss_amount"],
            trail_offset=strategy["trail_offset"],
            warmup_days=strategy["warmup_days"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.fast_length, config.slow_length)
        self.assertGreaterEqual(config.warmup_days * 12, config.slow_length)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dual_moving_average_crossover_daily_profit_target",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMovingAverageCrossoverDailyProfitTarget)
        self.assertIs(descriptor.config_cls, DualMovingAverageCrossoverDailyProfitTargetConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.dual_moving_average_crossover_daily_profit_target import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.DualMovingAverageCrossoverDailyProfitTarget
V3_CONFIG = strategy_module.DualMovingAverageCrossoverDailyProfitTargetConfig
SIZING = V3_CLASS._quantity
SLUG = "dual-moving-average-crossover-daily-profit-target"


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.001}, {"max_total_exposure_fraction": 1.5}, {"fast_length": 30}])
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

_V3S = V3_CLASS
V3_INSTRUMENT = "SOLUSDT-PERP.BINANCE"


def _rev_stub(*, positions=True, open_orders=False, inflight=False):
    calls = []
    state = {"positions": positions, "open": open_orders, "inflight": inflight,
             "long": False, "short": True}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), _stopping=False, _target_reached=False,
        _pending_reversal=None, _realized_profit=0.0, _last_close=101.0,
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, daily_target=200.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(
            positions_open=lambda **kw: [1] if state["positions"] else [],
            orders_open=lambda **kw: [1] if state["open"] else [],
            orders_inflight=lambda **kw: [1] if state["inflight"] else [],
        ),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side: calls.append(("enter", side)),
        _clear_position_state=lambda: None,
    )
    for name in ("_reverse_or_enter", "_try_pending_reversal", "_is_flat",
                 "_has_open_or_inflight", "_has_pending", "_profit_target_reached"):
        setattr(stub, name, MethodType(getattr(_V3S, name), stub))
    return stub, calls, state


def _closed_event(pnl=-1.0):
    return SimpleNamespace(instrument_id=V3_INSTRUMENT,
                           realized_pnl=SimpleNamespace(as_double=lambda: pnl))


def test_v3_reversal_closes_first_and_opens_only_after_flat_without_pending():
    stub, calls, state = _rev_stub()
    _V3S._reverse_or_enter(stub, OrderSide.BUY)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    _V3S.on_position_closed(stub, _closed_event())
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    state["positions"] = False
    state["inflight"] = True
    _V3S.on_position_closed(stub, _closed_event())
    assert not [c for c in calls if c[0] == "enter"]  # stop cancel not yet acknowledged
    assert stub._pending_reversal == OrderSide.BUY
    state["inflight"] = False
    _V3S.on_order_canceled(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY) and stub._pending_reversal is None


def test_v3_profit_target_drops_queued_reversal():
    stub, calls, state = _rev_stub()
    _V3S._reverse_or_enter(stub, OrderSide.BUY)
    state["positions"] = False
    _V3S.on_position_closed(stub, _closed_event(pnl=250.0))
    assert not [c for c in calls if c[0] == "enter"] and stub._pending_reversal is None
    assert stub._target_reached is True


def test_v3_flat_entry_needs_last_close_and_uses_sizing():
    stub = SimpleNamespace(_last_close=None, _quantity=lambda price: 1 / 0)
    _V3S._enter(stub, OrderSide.BUY)  # no price yet: no sizing, no order
    submitted = []
    stub = SimpleNamespace(_last_close=75.0, _quantity=lambda price: None,
                           submit_order=submitted.append)
    _V3S._enter(stub, OrderSide.BUY)
    assert submitted == []  # sizing rejection submits nothing


def _restart_stub(*, long=True, stop_order=None, orders=(), inflight=False, positions=None):
    calls = []
    position = SimpleNamespace(avg_px_open=1000.0, is_long=long, quantity=2.0, id="P-1")
    stub = SimpleNamespace(
        id="S-1", _exit_pending=False, _pending_reversal=None, _stop_order=stop_order,
        _position_side=None, _entry_price=None, _favorable_price=None,
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_amount=100.0,
                               trail_offset=20.0),
        instrument=SimpleNamespace(make_price=lambda p: p,
                                   price_increment=SimpleNamespace(as_double=lambda: 1.0)),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: not long),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [object()] if inflight else [],
            orders_open=lambda **kw: list(orders),
            positions_open=lambda **kw: [position] if positions is None else positions,
        ),
        order_factory=SimpleNamespace(stop_market=lambda **kw: kw),
        submit_order=lambda order, position_id=None: calls.append(("submit", order, position_id)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_has_pending", "_has_open_or_inflight", "_latch_exit", "_current_stop_price",
                 "_submit_protective_stop", "_clear_position_state"):
        setattr(stub, name, MethodType(getattr(_V3S, name), stub))
    return stub, calls


def test_v3_restart_missing_stop_is_resubmitted_from_avg_px_open_and_trails():
    stub, calls = _restart_stub(long=False)
    assert _V3S._restart_guard(stub, 1001.0) is False
    [(_, order, position_id)] = calls
    assert order["trigger_price"] == 1020.0 and order["reduce_only"] is True
    assert order["order_side"] == OrderSide.BUY and position_id == "P-1"
    assert stub._stop_order is order and stub._entry_price == 1000.0
    resting = SimpleNamespace(is_reduce_only=True, order_type=strategy_module.OrderType.STOP_MARKET)
    tracked = SimpleNamespace(is_open=True)
    for present in (_restart_stub(orders=[resting]), _restart_stub(inflight=True),
                    _restart_stub(stop_order=tracked)):
        assert _V3S._restart_guard(present[0], 999.0) is False and present[1] == []


@pytest.mark.parametrize("kwargs, close", [({"positions": []}, 999.0), ({}, 980.0)])
def test_v3_restart_without_record_or_crossed_stop_latches_close(kwargs, close):
    stub, calls = _restart_stub(**kwargs)
    assert _V3S._restart_guard(stub, close) is True
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_order is None


if __name__ == "__main__":
    unittest.main()
