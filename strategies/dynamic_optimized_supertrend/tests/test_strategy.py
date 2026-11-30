import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_optimized_supertrend import DynamicOptimizedSupertrend
from strategies.dynamic_optimized_supertrend import DynamicOptimizedSupertrendConfig
from strategies.dynamic_optimized_supertrend.strategy import direction_flip_signal
from strategies.dynamic_optimized_supertrend.strategy import dynamic_exit_prices
from strategies.dynamic_optimized_supertrend.strategy import next_supertrend_state


class DynamicOptimizedSupertrendTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicOptimizedSupertrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            atr_period=14,
            factor=3.0,
            stop_loss_multiplier=1.0,
            take_profit_multiplier=2.0,
            order_fraction=0.15,
            warmup_days=3,
        )
        strategy = DynamicOptimizedSupertrend(config)
        self.assertEqual(strategy.config.atr_period, 14)
        self.assertEqual(strategy.config.factor, 3.0)
        self.assertEqual(strategy.config.order_fraction, 0.15)

    def test_direction_flips_preserve_pine_entry_sides(self):
        self.assertEqual(direction_flip_signal(1, -1), OrderSide.BUY)
        self.assertEqual(direction_flip_signal(-1, 1), OrderSide.SELL)
        self.assertIsNone(direction_flip_signal(1, 1))

    def test_supertrend_band_break_changes_to_pine_uptrend(self):
        direction, lower, upper, supertrend = next_supertrend_state(
            previous_close=100.0,
            close=106.0,
            raw_lower=95.0,
            raw_upper=108.0,
            previous_lower=94.0,
            previous_upper=105.0,
            previous_supertrend=105.0,
        )
        self.assertEqual(direction, -1)
        self.assertEqual(lower, 95.0)
        self.assertEqual(upper, 105.0)
        self.assertEqual(supertrend, 95.0)

    def test_dynamic_exit_prices_follow_current_close(self):
        self.assertEqual(
            dynamic_exit_prices(
                close=100.0,
                atr=4.0,
                side=OrderSide.BUY,
                stop_loss_multiplier=1.0,
                take_profit_multiplier=2.0,
            ),
            (96.0, 108.0),
        )
        self.assertEqual(
            dynamic_exit_prices(
                close=100.0,
                atr=4.0,
                side=OrderSide.SELL,
                stop_loss_multiplier=1.0,
                take_profit_multiplier=2.0,
            ),
            (104.0, 92.0),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DynamicOptimizedSupertrendConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            atr_period=strategy_values["atr_period"],
            factor=strategy_values["factor"],
            stop_loss_multiplier=strategy_values["stop_loss_multiplier"],
            take_profit_multiplier=strategy_values["take_profit_multiplier"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertGreater(config.atr_period, 0)
        self.assertGreater(config.warmup_days * 24, config.atr_period)
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertEqual(preset["backtest"]["markets"][0]["instrument_id"], str(config.instrument_id))
        self.assertEqual(preset["backtest"]["markets"][0]["bar_type"], str(config.bar_type))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402

from strategies.dynamic_optimized_supertrend import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = DynamicOptimizedSupertrend
CONFIG_CLS = DynamicOptimizedSupertrendConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-optimized-supertrend"
LEGACY_NOTIONAL = 0.15
STOP_PARAM = "stop_loss_pct"
INVALID = [
    {"order_fraction": 0.3},
    {"order_fraction": 0.5, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


SIGNAL_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _hour_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=value(high), low=value(low), close=value(close))


def _bar_stub(*, long=False, short=False, pending=False, flip=None, avg_px_open=100.0,
              open_positions=None, exit_levels=(0.0, 0.0)):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    direction = {"value": 1}

    def update(bar):
        calls.append(("update",))
        if flip is None:
            return 1 if direction["value"] > 0 else -1
        previous, direction["value"] = flip
        return previous

    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(), _exit_pending=False,
        _deferred_entry=None, _stop_price=exit_levels[0], _limit_price=exit_levels[1],
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0,
                               stop_loss_multiplier=1.0, take_profit_multiplier=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _supertrend=SimpleNamespace(update=update, atr_value=2.0, direction=1),
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_reverse_or_enter", "_exit_hit",
                 "_clear_exit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state, direction


def _orders(calls):
    return [c for c in calls if c[0] != "update"]


def _run(stub, direction, bar):
    # Mirror PineSupertrend: expose the new direction after update().
    original = stub._supertrend.update

    def update(b):
        result = original(b)
        stub._supertrend.direction = direction["value"]
        return result

    stub._supertrend.update = update
    Strategy.on_bar(stub, bar)
    stub._supertrend.update = original


def test_flat_flip_enters_through_sizing_path():
    stub, calls, _, direction = _bar_stub(flip=(1, -1))
    _run(stub, direction, _hour_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("enter", OrderSide.BUY, 100.0)]


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state, direction = _bar_stub(short=True, flip=(1, -1))
    _run(stub, direction, _hour_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["positions"] = []
    state["pending"] = True
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    state["pending"] = False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_source_exit_then_flip_defers_entry_while_closing():
    stub, calls, state, direction = _bar_stub(long=True, flip=(-1, 1), exit_levels=(99.5, 200.0))
    _run(stub, direction, _hour_bar(101.0, 99.0, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)


def test_long_stop_boundary_uses_actual_average_entry():
    stub, calls, _, direction = _bar_stub(long=True, avg_px_open=100.0)
    _run(stub, direction, _hour_bar(101.0, 95.01, 96.0))
    assert _orders(calls) == []
    _run(stub, direction, _hour_bar(101.0, 95.0, 96.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_boundary_suppresses_reversal():
    stub, calls, _, direction = _bar_stub(short=True, avg_px_open=100.0)
    _run(stub, direction, _hour_bar(104.99, 99.0, 104.0))
    assert _orders(calls) == []
    stub2, calls2, _, direction2 = _bar_stub(short=True, avg_px_open=100.0, flip=(1, -1))
    _run(stub2, direction2, _hour_bar(105.0, 99.0, 104.0))
    assert _orders(calls2) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub2._deferred_entry is None


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _, direction = _bar_stub(long=True, open_positions=[])
    _run(stub, direction, _hour_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state, direction = _bar_stub(pending=True, flip=(1, -1))
    stub._exit_pending = True
    _run(stub, direction, _hour_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, direction, _hour_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_same_side_flip_does_not_add():
    stub, calls, _, direction = _bar_stub(long=True, flip=(1, -1))
    _run(stub, direction, _hour_bar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] in {"enter", "close"}]


def test_discovery_resolves_package():
    descriptor = resolve_strategy(
        "dynamic_optimized_supertrend", strategies_root=Path(__file__).resolve().parents[2],
    )
    assert descriptor.strategy_cls is DynamicOptimizedSupertrend


if __name__ == "__main__":
    unittest.main()
