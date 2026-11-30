from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import InstrumentId

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.five_ema_instant_divergence_breakout as package
from strategies.five_ema_instant_divergence_breakout.strategy import FiveEmaInstantDivergenceBreakout
from strategies.five_ema_instant_divergence_breakout.strategy import FiveEmaInstantDivergenceBreakoutConfig
from strategies.five_ema_instant_divergence_breakout.strategy import SignalDirection
from strategies.five_ema_instant_divergence_breakout.strategy import bracket_prices
from strategies.five_ema_instant_divergence_breakout.strategy import divergence_direction
from strategies.five_ema_instant_divergence_breakout import strategy as strategy_module


class FiveEmaInstantDivergenceBreakoutTest(unittest.TestCase):
    def test_divergence_direction_preserves_source_inequalities(self) -> None:
        self.assertIs(divergence_direction(99.0, 95.0, 100.0), SignalDirection.LONG)
        self.assertIs(divergence_direction(105.0, 101.0, 100.0), SignalDirection.SHORT)
        self.assertIsNone(divergence_direction(101.0, 99.0, 100.0))
        self.assertIsNone(divergence_direction(100.0, 95.0, 100.0))
        self.assertIsNone(divergence_direction(105.0, 100.0, 100.0))

    def test_long_prices_preserve_source_stop_and_target(self) -> None:
        self.assertEqual(
            bracket_prices(SignalDirection.LONG, 100.0, 96.0, 3.0),
            (96.0, 112.0),
        )

    def test_short_prices_preserve_source_stop_and_target(self) -> None:
        self.assertEqual(
            bracket_prices(SignalDirection.SHORT, 104.0, 100.0, 3.0),
            (104.0, 88.0),
        )

    def test_invalid_bar_range_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "high must be above"):
            bracket_prices(SignalDirection.LONG, 100.0, 100.0, 3.0)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for name in package.__all__
            if isinstance((value := getattr(package, name)), type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(concrete_configs, [FiveEmaInstantDivergenceBreakoutConfig])
        self.assertEqual(concrete_strategies, [FiveEmaInstantDivergenceBreakout])

    def test_default_config_and_marketplace_preserve_contract(self) -> None:
        root = Path(__file__).parent
        default = json.loads((root / "configs" / "default.json").read_text())
        marketplace = json.loads((root / "marketplace.json").read_text())
        self.assertEqual(default["strategy"]["ema_period"], 5)
        self.assertEqual(default["strategy"]["target_multiplier"], 4)
        self.assertEqual(default["strategy"]["warmup_days"], 14)
        self.assertEqual(
            default["strategy"]["bar_type"],
            "ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )
        self.assertEqual(marketplace["slug"], "five-ema-instant-divergence-breakout")


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parent
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
CLS = FiveEmaInstantDivergenceBreakout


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
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=5.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=20.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert float(one) == pytest.approx(cfg["initial_capital"] * 5.0 * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "five-ema-instant-divergence-breakout"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    else:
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


class _Ema:
    initialized = True
    value = 100.0

    def update_raw(self, value):
        pass


def _bar_stub(*, long=False, short=False, stop_open=True, inflight=False, open_orders=None):
    calls = []
    state = {
        "positions": [SimpleNamespace(quantity=3)] if (long or short) else [],
        "orders": open_orders if open_orders is not None else (
            [SimpleNamespace(order_type=OrderType.STOP_MARKET)] if stop_open and (long or short) else []),
        "inflight": [object()] if inflight else [],
    }
    stub = SimpleNamespace(
        id="S-1", instrument=object(), ema=_Ema(), protective_orders=[],
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, target_multiplier=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"],
                              orders_open=lambda **kw: state["orders"],
                              orders_inflight=lambda **kw: state["inflight"]),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_bracket=lambda d, h, l, c: calls.append(("bracket", d, h, l, c)),
        _replace_protective_orders=lambda d, h, l: calls.append(("replace", d, h, l)),
    )
    for name in ("_unprotected", "_latch_exit", "_is_flat", "_has_pending_orders"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_long_signal_submits_sized_bracket():
    stub, calls, _ = _bar_stub()
    CLS.on_bar(stub, _market_bar(99.0, 95.0, 97.0))
    assert calls == [("bracket", SignalDirection.LONG, 99.0, 95.0, 97.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True)
    CLS.on_bar(stub, _market_bar(99.0, 95.0, 97.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (SignalDirection.LONG, 99.0, 95.0, 97.0)
    state["positions"], state["orders"] = [], []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("bracket", SignalDirection.LONG, 99.0, 95.0, 97.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True)
    CLS.on_bar(stub, _market_bar(99.0, 95.0, 97.0))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "bracket"]
    stub2, calls2, state2 = _bar_stub(short=True)
    CLS.on_bar(stub2, _market_bar(99.0, 95.0, 97.0))
    state2["positions"], state2["orders"] = [], [object()]
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "bracket"]


def test_same_direction_signal_replaces_exits_without_adding():
    stub, calls, _ = _bar_stub(long=True)
    CLS.on_bar(stub, _market_bar(99.0, 95.0, 97.0))
    assert calls == [("replace", SignalDirection.LONG, 99.0, 95.0)]


def test_restart_position_without_stop_is_closed_through_latch():
    stub, calls, state = _bar_stub(long=True, stop_open=False)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    # Latch persists: a later entry signal does not open while still closing.
    CLS.on_bar(stub, _market_bar(99.0, 95.0, 97.0))
    assert not [c for c in calls if c[0] == "bracket"]
    state["positions"] = []
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: False, is_net_short=lambda i: False)
    CLS.on_bar(stub, _market_bar(99.0, 95.0, 97.0))
    assert stub._exit_pending is False
    assert calls[-1] == ("bracket", SignalDirection.LONG, 99.0, 95.0, 97.0)


def test_inflight_protective_orders_are_not_treated_as_unprotected():
    stub, calls, _ = _bar_stub(long=True, stop_open=False, inflight=True)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_protective_replacement_uses_actual_position_quantity():
    created = []
    factory = SimpleNamespace(
        stop_market=lambda **kw: created.append(("stop", kw)) or SimpleNamespace(**kw),
        limit=lambda **kw: created.append(("limit", kw)) or SimpleNamespace(**kw),
        create_list=lambda orders: orders,
    )
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT, target_multiplier=3.0),
        instrument=SimpleNamespace(make_price=lambda p: p), order_factory=factory,
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(quantity=7)]),
        cancel_all_orders=lambda i: None, submit_order_list=lambda orders: None,
    )
    stub._open_position = MethodType(CLS._open_position, stub)
    CLS._replace_protective_orders(stub, SignalDirection.LONG, 99.0, 95.0)
    assert [kw["quantity"] for _, kw in created] == [7, 7]
    assert all(kw["reduce_only"] for kind, kw in created)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return FiveEmaInstantDivergenceBreakoutConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.01},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.00186},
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
    # Legacy fixed 1 ETH at the 2026-05-31..2026-08-29 median close (1860.175 USDT).
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(1860.175, rel=0.01)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
