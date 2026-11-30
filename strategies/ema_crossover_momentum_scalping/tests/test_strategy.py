import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_crossover_momentum_scalping import EmaCrossoverMomentumScalping
from strategies.ema_crossover_momentum_scalping import EmaCrossoverMomentumScalpingConfig
from strategies.ema_crossover_momentum_scalping.strategy import _EmaCross
from strategies.ema_crossover_momentum_scalping.strategy import _protection_prices


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_and_daily_bar_are_preserved(self):
        config = EmaCrossoverMomentumScalpingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaCrossoverMomentumScalping(config)

        self.assertEqual(strategy.config.length_fast, 9)
        self.assertEqual(strategy.config.length_slow, 21)
        self.assertEqual(strategy.config.stop_loss_pct, 0.7)
        self.assertEqual(strategy.config.take_profit_pct, 0.5)
        self.assertAlmostEqual(strategy.config.order_fraction, 0.639393)
        self.assertEqual(strategy.signal_bar_type.spec.step, 1)

    def test_cross_preserves_both_signal_directions(self):
        cross = _EmaCross()

        self.assertEqual(cross.update(9.0, 10.0), (False, False))
        self.assertEqual(cross.update(11.0, 10.0), (True, False))
        self.assertEqual(cross.update(10.0, 10.0), (False, False))
        self.assertEqual(cross.update(9.0, 10.0), (False, True))

    def test_equal_previous_values_can_start_a_cross(self):
        cross = _EmaCross()

        self.assertEqual(cross.update(10.0, 10.0), (False, False))
        self.assertEqual(cross.update(10.1, 10.0), (True, False))

    def test_long_protection_uses_fill_price_percentages(self):
        stop_price, take_profit_price = _protection_prices(100.0, True, 0.7, 0.5)

        self.assertAlmostEqual(stop_price, 99.3)
        self.assertAlmostEqual(take_profit_price, 100.5)

    def test_short_protection_reverses_price_offsets(self):
        stop_price, take_profit_price = _protection_prices(100.0, False, 0.7, 0.5)

        self.assertAlmostEqual(stop_price, 100.7)
        self.assertAlmostEqual(take_profit_price, 99.5)

    def test_package_exports_exactly_config_and_strategy(self):
        import strategies.ema_crossover_momentum_scalping as package

        self.assertEqual(
            package.__all__,
            ["EmaCrossoverMomentumScalping", "EmaCrossoverMomentumScalpingConfig"],
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_crossover_momentum_scalping import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaCrossoverMomentumScalping
V3_CONFIG = strategy_module.EmaCrossoverMomentumScalpingConfig
INSTRUMENT = "INSTR-PERP.BINANCE"
SLUG = "ema-crossover-momentum-scalping"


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


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, quantity=3.0,
          open_positions=None, protected=False, cross=(False, False)):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open, quantity=quantity)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BAR",
        instrument=SimpleNamespace(make_price=lambda p: round(p, 2)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=0.7, take_profit_pct=0.5),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        fast_ema=SimpleNamespace(initialized=True), slow_ema=SimpleNamespace(initialized=True),
        order_factory=_order_factory(calls),
        _update=lambda bar: cross,
        _entry_order_id=None, _entry_is_long=False, _exit_pending=False, _deferred_entry=None,
        _exit_order_ids={"SL"} if protected else set(), _stop_order_id="SL" if protected else None,
        _has_pending=lambda: pending,
        submit_order=lambda order: calls.append(("submit", order.kind)),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda go_long, price: calls.append(("enter", go_long, price)),
    )
    for name in ("_rebuild_protection", "_submit_protection", "_position", "_latch_exit",
                 "_is_flat"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _bar(close=100.0):
    return SimpleNamespace(bar_type="BAR", close=SimpleNamespace(as_double=lambda: close))


def test_reversal_closes_actual_position_first_then_opens_when_flat():
    stub, calls, state = _stub(short=True, protected=True, cross=(True, False))
    V3_CLASS.on_bar(stub, _bar(101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (True, 101.0)
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (True, 101.0)
    state["positions"] = []
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", True, 101.0)


def test_deferred_reversal_not_opened_with_pending_orders():
    stub, calls, state = _stub(short=True, protected=True, cross=(True, False))
    V3_CLASS.on_bar(stub, _bar(101.0))
    state["positions"] = []
    stub._has_pending = lambda: True
    V3_CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_protection_is_reduce_only_and_sized_from_actual_position():
    stub, calls, _ = _stub(long=True, quantity=2.5)
    V3_CLASS._submit_protection(stub, 100.0, True)
    built = {kind: kw for tag, kind, kw in [c for c in calls if c[0] == "build"]}
    assert built["stop"]["reduce_only"] is True and built["limit"]["reduce_only"] is True
    assert built["stop"]["quantity"] == 2.5 and built["limit"]["quantity"] == 2.5
    assert built["stop"]["trigger_price"] == pytest.approx(99.3)
    assert built["limit"]["price"] == pytest.approx(100.5)


def test_restart_position_without_recorded_stop_rebuilds_from_average_entry():
    stub, calls, _ = _stub(short=True, avg_px_open=200.0, quantity=1.5)
    V3_CLASS.on_bar(stub, _bar(199.0))
    assert calls[0] == ("cancel", INSTRUMENT)
    built = {kind: kw for tag, kind, kw in [c for c in calls if c[0] == "build"]}
    assert built["stop"]["trigger_price"] == pytest.approx(201.4)
    assert built["stop"]["order_side"] == OrderSide.BUY and built["stop"]["quantity"] == 1.5
    assert stub._stop_order_id in stub._exit_order_ids
    stub2, calls2, _ = _stub(long=True, protected=True)
    V3_CLASS.on_bar(stub2, _bar())
    assert calls2 == []


def test_net_position_without_strategy_record_is_closed_through_latch():
    stub, calls, _ = _stub(long=True, open_positions=[])
    V3_CLASS.on_bar(stub, _bar())
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_blocks_entries_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True, cross=(True, False))
    stub._exit_pending = True
    V3_CLASS.on_bar(stub, _bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    V3_CLASS.on_bar(stub, _bar())
    assert stub._exit_pending is False and calls[-1] == ("enter", True, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3},
    {"stop_loss_pct": 0.05},
    {"take_profit_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_config(**overrides))


if __name__ == "__main__":
    unittest.main()
