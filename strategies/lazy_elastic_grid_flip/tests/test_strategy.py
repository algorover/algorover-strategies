import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.lazy_elastic_grid_flip import LazyElasticGridFlip, LazyElasticGridFlipConfig


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = LazyElasticGridFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.grid_count, 6)
        self.assertEqual(config.max_pyramid_legs, 4)
        self.assertEqual(config.elasticity_mintick_mult, 50.0)

    def test_pyramid_leg_counters(self) -> None:
        strategy = LazyElasticGridFlip(
            LazyElasticGridFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                max_pyramid_legs=4,
            )
        )
        self.assertEqual(strategy._long_legs, 0)
        self.assertEqual(strategy._short_legs, 0)
        strategy._long_legs = 4
        self.assertEqual(strategy.config.max_pyramid_legs, 4)

    def test_grid_engine_numeric_path(self) -> None:
        strategy = LazyElasticGridFlip(
            LazyElasticGridFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                smooth_length=3,
                cooldown=0,
            )
        )
        price = 50000.0
        for index in range(20):
            buy, sell, gi = strategy._engine.update(
                open_=price,
                high=price + 200,
                low=price - 200,
                close=price + (index % 3 - 1) * 50,
            )
            self.assertIsInstance(buy, bool)
            self.assertIsInstance(sell, bool)
            self.assertGreaterEqual(gi, 0.0)
            price += 10.0


class GridCountBoundTests(unittest.TestCase):
    def _make(self, **kw):
        return LazyElasticGridFlip(
            LazyElasticGridFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                **kw,
            )
        )

    def test_out_of_capacity_grid_count_rejected(self) -> None:
        for n in (10, 11, 12):
            with self.assertRaises(ValueError):
                self._make(grid_count=n)

    def test_supported_grid_count_warms_up(self) -> None:
        for n in (1, 6, 8, 9):
            strategy = self._make(grid_count=n, smooth_length=7)
            price = 50000.0
            for index in range(30):
                strategy._engine.update(
                    open_=price, high=price + 200, low=price - 200,
                    close=price + (index % 3 - 1) * 50,
                )
                price += 10.0


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.lazy_elastic_grid_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.LazyElasticGridFlip
CONFIG_CLS = strategy_module.LazyElasticGridFlipConfig
SIZE_METHOD = "_qty"
SLUG = "lazy-elastic-grid-flip"
LEGACY_NOTIONAL = 0.166667
INVALID = [{"order_fraction": 0.25}, {"max_pyramid_legs": 5}, {"stop_loss_pct": 0.05},
           {"stop_loss_pct": 100.0}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5},
           {"grid_count": 10}, {"grid_count": 11}, {"grid_count": 12}]
STOP_PARAMS = ["stop_loss_pct"]


# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.166667)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds








# --- Grid legs / loss-exit behaviour (stubbed engine) --------------------------------
def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    legs = cfg.max_pyramid_legs
    assert _size(stub, gross=leg * (legs - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * (legs - 1) * 0.5, reserved=leg * (legs - 1) * 0.5) is not None
    _event(capsys)
    assert _size(stub, gross=leg * legs) is None
    event = _event(capsys)
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"


INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = ["_apply_grid_orders", "_nominal_leg_qty", "_is_effectively_flat", "_net_qty", "_submit",
         "_reduce", "_latch_exit", "_stop_hit"]


def _gbar(high, low, close):
    return SimpleNamespace(bar_type=BAR, open=SimpleNamespace(as_double=lambda: close),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _gstub(*, net=0.0, pending=False, avg_px_open=100.0, record=True, signals=(False, False)):
    calls = []
    state = {"net": net, "pending": pending}

    def positions_open(**kw):
        if state["net"] == 0.0:
            return []
        if "strategy_id" in kw and not record:
            return []
        return [SimpleNamespace(quantity=abs(state["net"]), is_long=state["net"] > 0,
                                avg_px_open=avg_px_open)]

    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, config=SimpleNamespace(**cfg),
        instrument=SimpleNamespace(multiplier=1.0, make_qty=lambda raw, round_down: int(raw * 1000) / 1000),
        cache=SimpleNamespace(positions_open=positions_open),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(
            ("reduce" if order.get("reduce_only") else "open", order["order_side"], float(order["quantity"]))),
        _qty=lambda price: 10.0,
        _engine=SimpleNamespace(update=lambda **kw: (*signals, 0.0)),
        _long_legs=0, _short_legs=0, _exit_pending=False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flat_buy_opens_one_leg_and_counts_it():
    stub, calls, _ = _gstub(signals=(True, False))
    Strategy.on_bar(stub, _gbar(101.0, 99.0, 100.0))
    assert calls == [("open", OrderSide.BUY, 10.0)] and stub._long_legs == 1


def test_leg_counter_bounds_adds_at_max_pyramid_legs():
    stub, calls, _ = _gstub(net=40.0, signals=(True, False))
    stub._long_legs = stub.config.max_pyramid_legs - 1
    Strategy.on_bar(stub, _gbar(101.0, 99.0, 100.0))
    assert calls == [("open", OrderSide.BUY, 10.0)]
    assert stub._long_legs == stub.config.max_pyramid_legs
    Strategy.on_bar(stub, _gbar(101.0, 99.0, 100.0))
    assert len(calls) == 1


def test_sizing_rejection_does_not_count_a_leg():
    stub, calls, _ = _gstub(signals=(True, False))
    stub._qty = lambda price: None
    Strategy.on_bar(stub, _gbar(101.0, 99.0, 100.0))
    assert calls == [] and stub._long_legs == 0


def test_orphan_position_after_restart_gets_no_adds():
    stub, calls, _ = _gstub(net=30.0, signals=(True, False))
    Strategy.on_bar(stub, _gbar(101.0, 99.0, 100.0))
    assert calls == []


def test_sell_reduces_reduce_only_capped_at_actual_position():
    leg = 100000.0 * 0.166667 / 100.0
    stub, calls, _ = _gstub(net=50.0, signals=(False, True))
    stub._long_legs = 1
    Strategy.on_bar(stub, _gbar(101.0, 99.0, 100.0))
    assert calls == [("reduce", OrderSide.SELL, 50.0)] and leg > 50.0
    assert stub._long_legs == 0
    stub, calls, _ = _gstub(net=-400.0, signals=(True, False))
    stub._short_legs = 3
    Strategy.on_bar(stub, _gbar(101.0, 99.0, 100.0))
    assert calls == [("reduce", OrderSide.BUY, pytest.approx(leg, abs=0.001))]
    assert not [c for c in calls if c[0] == "open"]


def test_stop_uses_actual_average_entry_and_latches_without_entry():
    stub, calls, state = _gstub(net=50.0, avg_px_open=100.0, signals=(True, False))
    stub._long_legs = 2
    Strategy.on_bar(stub, _gbar(101.0, 90.01, 95.0))
    assert not [c for c in calls if c[0] in ("cancel", "close")]
    calls.clear()
    Strategy.on_bar(stub, _gbar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._long_legs == 0
    stub, calls, _ = _gstub(net=-50.0, avg_px_open=100.0)
    Strategy.on_bar(stub, _gbar(110.0, 99.0, 105.0))
    assert ("close", INSTRUMENT, True) in calls


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _gstub(net=50.0, record=False)
    Strategy.on_bar(stub, _gbar(101.0, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_holds_until_flat_with_nothing_pending():
    stub, calls, state = _gstub(pending=True, signals=(True, False))
    stub._exit_pending = True
    Strategy.on_bar(stub, _gbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "open"]
    state["pending"] = False
    Strategy.on_bar(stub, _gbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert [c for c in calls if c[0] == "open"] == [("open", OrderSide.BUY, 10.0)]


if __name__ == "__main__":
    unittest.main()
