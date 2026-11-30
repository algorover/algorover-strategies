import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.fixed_fraction_trading_strategy import (
    FixedFractionTradingStrategy,
    FixedFractionTradingStrategyConfig,
)
from strategies.fixed_fraction_trading_strategy import strategy as strategy_module
from strategies.fixed_fraction_trading_strategy.strategy import _rebalance_delta

PACKAGE = Path(__file__).resolve().parents[1]
CLS = FixedFractionTradingStrategy
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return FixedFractionTradingStrategyConfig(**cfg)


class StrategyTests(unittest.TestCase):
    def test_flat_position_targets_fixed_notional(self):
        self.assertEqual(
            _rebalance_delta(position=0.0, close=100.0, target_notional=25000.0), 250.0,
        )

    def test_underweight_position_buys_toward_fixed_target(self):
        self.assertEqual(
            _rebalance_delta(position=200.0, close=100.0, target_notional=25000.0), 50.0,
        )

    def test_overweight_position_sells_without_reversing_direction(self):
        self.assertEqual(
            _rebalance_delta(position=300.0, close=100.0, target_notional=25000.0), -50.0,
        )

    def test_source_strict_minimum_adjustment_is_preserved(self):
        self.assertIsNone(_rebalance_delta(position=249.0, close=100.0, target_notional=25000.0))

    def test_contract_multiplier_scales_target(self):
        self.assertEqual(
            _rebalance_delta(position=0.0, close=100.0, target_notional=25000.0,
                             contract_multiplier=2.0), 125.0,
        )

    def test_local_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "fixed_fraction_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, FixedFractionTradingStrategy)
        self.assertIs(descriptor.config_cls, FixedFractionTradingStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._qty(stub, 100.0, **kwargs)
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
    assert float(one) == pytest.approx(50000.0 * 0.5 / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "fixed-fraction-trading-strategy"


def test_top_up_multiplier_scales_target_and_counts_existing_position(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    # 20000 of 25000 already held: a 0.2 top-up restores the target inside the envelope.
    assert float(_size(stub, gross=20000.0, strategy_size_multiplier=0.2)) == pytest.approx(
        25.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    # The same top-up is rejected when the existing position already fills the envelope.
    assert _size(stub, gross=29500.0, strategy_size_multiplier=0.2) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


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
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _market_bar(low, close):
    return SimpleNamespace(bar_type=BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, net=0.0, avg_px_open=100.0, record=True, pending=False, qty=10.0):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, is_long=net > 0)]
                 if net and record else [])
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR,
        instrument=SimpleNamespace(multiplier=1.0,
                                   make_qty=lambda raw, round_down: float(int(raw))),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0,
                               initial_capital=50000.0, leverage=1.0, order_fraction=0.5),
        portfolio=SimpleNamespace(is_net_long=lambda i: net > 0, is_net_short=lambda i: net < 0,
                                  net_position=lambda i: net),
        cache=SimpleNamespace(positions_open=lambda **kw: positions),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        _exit_pending=False,
        _has_pending_order=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        sized=[],
    )
    stub._qty = lambda price, strategy_size_multiplier=1.0: (
        stub.sized.append(strategy_size_multiplier) or qty)
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls


def test_flat_account_opens_full_target_through_sizing():
    stub, calls = _bar_stub(qty=250.0)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub.sized == [pytest.approx(1.0)]
    assert calls[-1][1]["order_side"] == OrderSide.BUY and calls[-1][1]["quantity"] == 250.0


def test_underweight_top_up_is_sized_with_partial_multiplier():
    stub, calls = _bar_stub(net=200.0, avg_px_open=105.0, qty=50.0)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub.sized == [pytest.approx(0.2)]
    assert calls[-1][1]["order_side"] == OrderSide.BUY


def test_overweight_sell_is_reduce_only_actual_excess_without_sizing():
    stub, calls = _bar_stub(net=300.0, avg_px_open=90.0)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub.sized == []
    order = calls[-1][1]
    assert order["order_side"] == OrderSide.SELL and order["reduce_only"] is True
    assert order["quantity"] == 50.0


def test_stop_loss_from_average_fill_closes_and_latches():
    stub, calls = _bar_stub(net=250.0, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(90.01, 91.0))
    assert ("close", INSTRUMENT, True) not in calls
    stub2, calls2 = _bar_stub(net=250.0, avg_px_open=100.0)
    CLS.on_bar(stub2, _market_bar(90.0, 91.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub2._exit_pending is True and stub2.sized == []


def test_restart_with_open_position_rebuilds_stop_from_average_fill():
    stub, calls = _bar_stub(net=100.0, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(179.9, 185.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls = _bar_stub(net=100.0, record=False)
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub.sized == []


def test_exit_latch_holds_until_flat_then_resumes_on_later_bar():
    stub, calls = _bar_stub(pending=True, qty=250.0)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is True and stub.sized == []
    stub._has_pending_order = lambda: False
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is False and stub.sized == []
    CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub.sized == [pytest.approx(1.0)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.7},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    venue = preset["backtest"]["venues"]["BINANCE"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.5)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
