from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_crossover_dynamic_tp_sl.strategy import crossover_direction
from strategies.ema_crossover_dynamic_tp_sl.strategy import EmaCrossoverDynamicTpSl
from strategies.ema_crossover_dynamic_tp_sl.strategy import EmaCrossoverDynamicTpSlConfig
from strategies.ema_crossover_dynamic_tp_sl.strategy import protective_prices


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def make_config(**overrides) -> EmaCrossoverDynamicTpSlConfig:
    """Build a strategy configuration with source-compatible defaults."""
    values = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    values.update(overrides)
    return EmaCrossoverDynamicTpSlConfig(**values)


class EmaCrossoverDynamicTpSlTests(unittest.TestCase):
    def test_crossover_direction_preserves_both_signal_directions(self) -> None:
        self.assertEqual(
            crossover_direction(
                previous_fast=99.0,
                previous_slow=100.0,
                current_fast=101.0,
                current_slow=100.0,
            ),
            OrderSide.BUY,
        )
        self.assertEqual(
            crossover_direction(
                previous_fast=101.0,
                previous_slow=100.0,
                current_fast=99.0,
                current_slow=100.0,
            ),
            OrderSide.SELL,
        )

    def test_equal_previous_values_can_start_a_crossover(self) -> None:
        self.assertEqual(
            crossover_direction(
                previous_fast=100.0,
                previous_slow=100.0,
                current_fast=100.1,
                current_slow=100.0,
            ),
            OrderSide.BUY,
        )

    def test_non_crossing_ema_values_have_no_signal(self) -> None:
        self.assertIsNone(
            crossover_direction(
                previous_fast=101.0,
                previous_slow=100.0,
                current_fast=102.0,
                current_slow=100.0,
            ),
        )

    def test_protective_prices_match_long_and_short_source_formulas(self) -> None:
        self.assertEqual(
            protective_prices(
                entry_price=100.0,
                entry_side=OrderSide.BUY,
                target_pips=30.0,
                stop_loss_pips=10.0,
                pip_value=0.1,
            ),
            (103.0, 99.0),
        )
        self.assertEqual(
            protective_prices(
                entry_price=100.0,
                entry_side=OrderSide.SELL,
                target_pips=30.0,
                stop_loss_pips=10.0,
                pip_value=0.1,
            ),
            (97.0, 101.0),
        )

    def test_defaults_and_warmup_match_source_contract(self) -> None:
        config = make_config()
        strategy = EmaCrossoverDynamicTpSl(config)
        self.assertEqual(config.fast_ema_period, 10)
        self.assertEqual(config.slow_ema_period, 26)
        self.assertEqual(config.target_pips, 30.0)
        self.assertEqual(config.stop_loss_pips, 10.0)
        self.assertEqual(config.pip_tick_multiplier, 10.0)
        self.assertEqual(config.warmup_days, 26)
        self.assertEqual(strategy.fast_ema.period, 10)
        self.assertEqual(strategy.slow_ema.period, 26)

    def test_invalid_periods_ratios_and_warmup_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            EmaCrossoverDynamicTpSl(make_config(fast_ema_period=26))
        with self.assertRaisesRegex(ValueError, "warmup_days"):
            EmaCrossoverDynamicTpSl(make_config(warmup_days=25))

    def test_default_preset_and_marketplace_canonical_result(self) -> None:
        package = Path(__file__).resolve().parents[1]
        preset = json.loads((package / "configs" / "default.json").read_text(encoding="utf-8"))
        marketplace = json.loads((package / "marketplace.json").read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertTrue(strategy["bar_type"].endswith("-1-DAY-LAST-EXTERNAL"))
        self.assertTrue(marketplace["version"])
        self.assertEqual(
            set(marketplace["backtest"]),
            {"start", "end", "return_pct", "max_drawdown_pct", "sharpe"},
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_crossover_dynamic_tp_sl import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaCrossoverDynamicTpSl
V3_CONFIG = strategy_module.EmaCrossoverDynamicTpSlConfig
INSTRUMENT = "INSTR-PERP.BINANCE"
SLUG = "ema-crossover-dynamic-tp-sl"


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
        result = V3_CLASS._qty(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _order_factory(log):
    counter = {"n": 0}

    def make(kind):
        def build(**kw):
            counter["n"] += 1
            order = SimpleNamespace(client_order_id=f"O-{counter['n']}", kind=kind, **kw)
            log.append(("build", kind, kw))
            return order
        return build

    return SimpleNamespace(limit=make("limit"), stop_market=make("stop"), market=make("market"))


def _protect_stub(*, long=True, avg_px_open=100.0, quantity=3.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open, quantity=quantity)]
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1",
        instrument=SimpleNamespace(price_increment=SimpleNamespace(as_double=lambda: 0.01),
                                   make_price=lambda p: round(p, 2)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, target_pips=40.0, stop_loss_pips=10.0,
                               pip_tick_multiplier=10.0),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        order_factory=_order_factory(calls),
        _exit_orders={}, _stop_order_id=None, _trade_active=False, _exit_pending=False,
        _has_pending=lambda: False,
        submit_order=lambda order: calls.append(("submit", order.kind, order)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_rebuild_protection", "_submit_protective_orders", "_position_quantity",
                 "_latch_exit"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def test_protection_is_reduce_only_and_sized_from_actual_position():
    stub, calls, _ = _protect_stub(quantity=3.0)
    V3_CLASS._submit_protective_orders(stub, 75.0, OrderSide.BUY)
    built = [c for c in calls if c[0] == "build"]
    assert {b[1] for b in built} == {"limit", "stop"}
    for _, kind, kw in built:
        assert kw["reduce_only"] is True and kw["quantity"] == 3.0
        assert kw["order_side"] == OrderSide.SELL
    stop_kw = next(kw for _, kind, kw in built if kind == "stop")
    assert stop_kw["trigger_price"] == pytest.approx(74.0)
    assert stub._stop_order_id in stub._exit_orders


def test_restart_rebuilds_protection_from_average_entry():
    stub, calls, _ = _protect_stub(long=False, avg_px_open=80.0, quantity=2.0)
    V3_CLASS._rebuild_protection(stub, is_long=False)
    assert calls[0] == ("cancel", INSTRUMENT)
    built = {kind: kw for tag, kind, kw in [c for c in calls if c[0] == "build"]}
    assert built["stop"]["trigger_price"] == pytest.approx(81.0)
    assert built["limit"]["price"] == pytest.approx(76.0)
    assert built["stop"]["order_side"] == OrderSide.BUY and built["stop"]["quantity"] == 2.0


def test_unrecorded_net_position_is_closed_through_latch():
    stub, calls, _ = _protect_stub(open_positions=[])
    V3_CLASS._rebuild_protection(stub, is_long=True)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def _bar_stub(*, long=False, pending=False, stop_recorded=False, entry_pending=False):
    calls = []
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type="BAR"),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        fast_ema=SimpleNamespace(initialized=True, value=2.0),
        slow_ema=SimpleNamespace(initialized=True, value=1.0),
        _update_indicators=lambda bar: None,
        _exit_pending=False, _trade_active=False,
        _entry_order_id="E-1" if entry_pending else None,
        _stop_order_id="SL-1" if stop_recorded else None,
        _exit_orders={"SL-1": object()} if stop_recorded else {},
        _has_pending=lambda: pending,
        _rebuild_protection=lambda is_long: calls.append(("rebuild", is_long)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    stub._latch_exit = MethodType(V3_CLASS._latch_exit, stub)
    return stub, calls


def _bar():
    return SimpleNamespace(bar_type="BAR", close=SimpleNamespace(as_double=lambda: 75.0))


def test_open_position_without_recorded_stop_triggers_rebuild_and_no_entry():
    stub, calls = _bar_stub(long=True)
    with patch.object(strategy_module, "crossover_direction", return_value=OrderSide.BUY):
        V3_CLASS.on_bar(stub, _bar())
    assert calls == [("rebuild", True)]
    stub2, calls2 = _bar_stub(long=True, stop_recorded=True)
    with patch.object(strategy_module, "crossover_direction", return_value=OrderSide.SELL):
        V3_CLASS.on_bar(stub2, _bar())
    assert calls2 == []


def test_entry_only_when_flat_without_pending_orders():
    stub, calls = _bar_stub(pending=True)
    with patch.object(strategy_module, "crossover_direction", return_value=OrderSide.BUY):
        V3_CLASS.on_bar(stub, _bar())
    assert calls == []
    stub2, calls2 = _bar_stub()
    with patch.object(strategy_module, "crossover_direction", return_value=OrderSide.BUY):
        V3_CLASS.on_bar(stub2, _bar())
    assert calls2 == [("enter", OrderSide.BUY, 75.0)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3},
    {"stop_loss_pips": 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
