from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_pyramiding_strategy.strategy import DynamicPyramidingConfig
from strategies.dynamic_pyramiding_strategy.strategy import DynamicPyramidingStrategy
from strategies.dynamic_pyramiding_strategy.strategy import decide_pyramiding_action


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
SOURCE_DEFAULTS = {
    "price_deviation_pct": 2.0,
    "take_profit_pct": 1.5,
    "base_order_quote": 100000.0,
    "safety_order_quote": 200.0,
    "safety_order_volume_scale": 2.0,
    "safety_order_step_scale": 1.0,
    "max_safety_orders": 10,
}


def action_for(**overrides):
    """Return an action using source defaults plus focused state overrides."""
    values = {
        "close": 100.0,
        "position_quantity": 1.0,
        "position_average_price": 100.0,
        "initial_order_price": 100.0,
        "current_safety_order": 1,
        **SOURCE_DEFAULTS,
        **overrides,
    }
    return decide_pyramiding_action(**values)


class DynamicPyramidingTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        signal_defaults = {
            key: value
            for key, value in SOURCE_DEFAULTS.items()
            if key not in {"base_order_quote", "safety_order_quote"}
        }
        config = DynamicPyramidingConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            **signal_defaults,
        )
        strategy = DynamicPyramidingStrategy(config)

        self.assertEqual(strategy.signal_bar_type, BAR_TYPE)
        self.assertEqual(config.price_deviation_pct, 2.0)
        self.assertEqual(config.take_profit_pct, 1.5)
        # Source 100000 base and 200 safety quote amounts on a 1000000 balance.
        self.assertEqual(config.order_fraction, 0.1)
        self.assertEqual(config.safety_order_fraction, 0.0002)
        self.assertEqual(config.safety_order_volume_scale, 2.0)
        self.assertEqual(config.safety_order_step_scale, 1.0)
        self.assertEqual(config.max_safety_orders, 10)

    def test_flat_position_opens_with_base_quote_amount(self) -> None:
        action = action_for(position_quantity=0.0)

        self.assertIsNotNone(action)
        assert action is not None
        self.assertEqual(action.kind, "open")
        self.assertEqual(action.quote_amount, 100000.0)

    def test_safety_order_uses_strict_step_threshold(self) -> None:
        self.assertIsNone(action_for(close=98.0))
        action = action_for(close=97.99)

        self.assertIsNotNone(action)
        assert action is not None
        self.assertEqual(action.kind, "safety")
        self.assertEqual(action.quote_amount, 400.0)

    def test_later_safety_threshold_scales_by_order_index(self) -> None:
        self.assertIsNone(action_for(close=96.0, current_safety_order=2))
        action = action_for(close=95.99, current_safety_order=2)

        self.assertIsNotNone(action)
        assert action is not None
        self.assertEqual(action.kind, "safety")

    def test_maximum_safety_order_count_is_inclusive(self) -> None:
        self.assertIsNotNone(
            action_for(close=79.0, current_safety_order=10),
        )
        self.assertIsNone(
            action_for(close=70.0, current_safety_order=11),
        )

    def test_take_profit_uses_position_average_price(self) -> None:
        self.assertIsNone(action_for(close=101.49, initial_order_price=90.0))
        action = action_for(close=101.5, initial_order_price=90.0)

        self.assertIsNotNone(action)
        assert action is not None
        self.assertEqual(action.kind, "close")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DynamicPyramidingConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )

        self.assertGreater(config.order_fraction, 0.0)
        self.assertGreater(config.safety_order_fraction, 0.0)
        self.assertGreater(config.max_safety_orders, 0)
        self.assertEqual(
            str(config.bar_type),
            f"{config.instrument_id}-{config.signal_bar_spec}",
        )

    def test_local_discovery_resolves_strategy(self) -> None:
        self.assertIsNotNone(
            resolve_strategy(
                "dynamic_pyramiding_strategy",
                strategies_root=Path(__file__).resolve().parents[2],
            ),
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_pyramiding_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
HYPE = "HYPEUSDT-PERP.BINANCE"
HYPE_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
Strategy = DynamicPyramidingStrategy


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, multiplier=None):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        if multiplier is None:
            result = Strategy._quantity(stub, 100.0)
        else:
            result = Strategy._quantity(stub, 100.0, size_multiplier=multiplier)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(max_equivalent_leverage=5.0)
    one = _size(stub)
    event = _event(capsys)
    stub.config.leverage = 3.0
    three = _size(stub)
    _event(capsys)
    assert one == pytest.approx(1000000.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert three == pytest.approx(3 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-pyramiding-strategy"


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


def test_last_allowed_safety_leg_succeeds_and_next_leg_is_rejected(capsys):
    # Envelope exactly at the static invariant: base + 10 safety legs fit, one more does not.
    stub = _sizing_stub(max_total_exposure_fraction=0.1 + 10 * 0.0004 + 1e-9)
    # Use an explicit leverage cap for this ladder-boundary scenario.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    base = 1000000.0 * 0.1
    safety = 1000000.0 * 0.0004
    multiplier = 0.0002 * 2.0 / 0.1
    assert _size(stub, gross=base + 9 * safety, multiplier=multiplier) == pytest.approx(
        safety / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=base + 10 * safety, multiplier=multiplier) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    # The signal rule also stops at max_safety_orders.
    assert action_for(close=70.0, current_safety_order=11) is None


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
    return SimpleNamespace(bar_type=HYPE_BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, pending=False, avg_px_open=100.0, quantity=10.0, record=True,
              initial_price=100.0, safety_index=1):
    calls = []
    position = SimpleNamespace(is_long=True, avg_px_open=avg_px_open,
                               quantity=SimpleNamespace(as_double=lambda: quantity))
    state = {"positions": [position] if (long and record) else [], "pending": pending}
    cfg = SimpleNamespace(**{**_preset()["strategy"], "instrument_id": HYPE})
    stub = SimpleNamespace(
        id="S-1", instrument=SimpleNamespace(multiplier=1.0), signal_bar_type=HYPE_BAR,
        config=cfg, _initial_order_price=initial_price, _current_safety_order=safety_index,
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _quantity=lambda price, size_multiplier=1.0: calls.append(
            ("size", price, round(size_multiplier, 6))) or 1.0,
        submit_order=lambda order: calls.append(("submit", order.side)),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(side=kw["order_side"])),
    )
    for name in ("_stop_hit", "_latch_exit", "_open_long_position", "_budget_notional"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flat_opens_base_leg_and_safety_uses_bounded_multiplier():
    stub, calls, _ = _bar_stub()
    Strategy.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("size", 100.0, 1.0), ("submit", OrderSide.BUY)]
    stub2, calls2, _ = _bar_stub(long=True, avg_px_open=100.0, initial_price=100.0)
    Strategy.on_bar(stub2, _market_bar(98.0, 98.4))
    assert calls2 == [("size", 98.4, 0.004), ("submit", OrderSide.BUY)]
    assert stub2._current_safety_order == 2


def test_pending_order_blocks_new_legs():
    stub, calls, _ = _bar_stub(pending=True)
    Strategy.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == []


def test_stop_loss_closes_reduce_only_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, initial_price=200.0, safety_index=20)
    Strategy.on_bar(stub, _market_bar(80.01, 81.0))
    assert calls == []
    Strategy.on_bar(stub, _market_bar(80.0, 81.0))
    assert calls == [("cancel", HYPE), ("close", HYPE, True)]
    assert stub._exit_pending is True


def test_net_long_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, record=False)
    Strategy.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", HYPE), ("close", HYPE, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "submit"]
    state["pending"] = False
    Strategy.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("submit", OrderSide.BUY)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicPyramidingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.13},
    {"max_safety_orders": 100},
    {"safety_order_fraction": 0.06},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    assert strategy_module.static_leg_exposure(cfg) == pytest.approx(0.104)
    assert strategy_module.static_leg_exposure(cfg) <= cfg.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
