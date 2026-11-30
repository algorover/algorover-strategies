import importlib
import json
import math
import unittest
from pathlib import Path

from nautilus_trader.model.enums import OrderSide

from strategies.self_adaptive_quant_grid.strategy import (
    AdaptiveGridState,
    SelfAdaptiveQuantGridConfig,
    build_grid,
    calculate_bounds,
)


PACKAGE_DIR = Path(__file__).parents[1]


class SignalTests(unittest.TestCase):
    def test_high_low_bounds_match_source_formula(self) -> None:
        lower, upper = calculate_bounds([100.0, 120.0, 90.0], "high_low", 3, 0.10)
        self.assertAlmostEqual(lower, 81.0)
        self.assertAlmostEqual(upper, 132.0)

    def test_average_bounds_match_source_formula(self) -> None:
        lower, upper = calculate_bounds([90.0, 100.0, 110.0], "average", 3, 0.10)
        self.assertAlmostEqual(lower, 90.0)
        self.assertAlmostEqual(upper, 110.0)

    def test_manual_grid_opens_and_closes_the_same_slot(self) -> None:
        state = AdaptiveGridState(
            auto_bounds=False,
            bound_source="high_low",
            bound_lookback=250,
            bound_deviation=0.10,
            upper_bound=100.0,
            lower_bound=80.0,
            grid_quantity=3,
            allocation_capital=50000.0,
        )
        self.assertEqual(build_grid(80.0, 100.0, 3), [80.0, 90.0, 100.0])

        entries = state.process_close(85.0)
        self.assertEqual([(item.side, item.slot) for item in entries], [(OrderSide.BUY, 1)])
        self.assertTrue(math.isclose(entries[0].quantity, 25000.0 / 85.0))

        exits = state.process_close(101.0)
        self.assertEqual([(item.side, item.slot) for item in exits], [(OrderSide.SELL, 1)])
        self.assertEqual(exits[0].quantity, entries[0].quantity)

    def test_auto_grid_refreshes_after_using_prior_lines(self) -> None:
        state = AdaptiveGridState(
            auto_bounds=True,
            bound_source="high_low",
            bound_lookback=2,
            bound_deviation=0.0,
            upper_bound=1.0,
            lower_bound=1.0,
            grid_quantity=3,
            allocation_capital=300.0,
            closes=[100.0, 120.0],
        )
        self.assertEqual(state.grid_lines, [100.0, 110.0, 120.0])
        actions = state.process_close(105.0)
        self.assertEqual([(item.side, item.slot) for item in actions], [(OrderSide.BUY, 1)])
        self.assertEqual(state.grid_lines, [105.0, 112.5, 120.0])


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = SelfAdaptiveQuantGridConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            auto_bounds=True,
            bound_source="high_low",
            bound_lookback=250,
            bound_deviation=0.10,
            upper_bound=0.285,
            lower_bound=0.225,
            grid_quantity=8,
            warmup_days=11,
        )
        self.assertTrue(config.auto_bounds)
        self.assertEqual(config.bound_source, "high_low")
        self.assertEqual(config.bound_lookback, 250)
        self.assertEqual(config.bound_deviation, 0.10)
        self.assertEqual(config.upper_bound, 0.285)
        self.assertEqual(config.lower_bound, 0.225)
        self.assertEqual(config.grid_quantity, 8)
        self.assertEqual(config.order_fraction, 0.142857)
        self.assertEqual(config.warmup_days, 11)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        document = json.loads((PACKAGE_DIR / "configs/default.json").read_text())
        values = document["strategy"]
        config = SelfAdaptiveQuantGridConfig(**values)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(market["bar_type"].startswith(f"{market['instrument_id']}-"))
        required_days = math.ceil(int(config.bound_lookback) / 24)
        self.assertGreaterEqual(int(config.warmup_days), required_days)

    def test_marketplace_version_is_semantic(self) -> None:
        manifest = json.loads((PACKAGE_DIR / "marketplace.json").read_text())
        self.assertEqual(len(manifest["version"].split(".")), 3)

    def test_package_exports_only_strategy_pair(self) -> None:
        package = importlib.import_module("strategies.self_adaptive_quant_grid")
        self.assertEqual(
            package.__all__,
            ["SelfAdaptiveQuantGridConfig", "SelfAdaptiveQuantGrid"],
        )



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from decimal import Decimal  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.self_adaptive_quant_grid import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.SelfAdaptiveQuantGrid
CfgCls = strategy_module.SelfAdaptiveQuantGridConfig


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(initial_capital=10000.0, leverage=1.0, max_equivalent_leverage=4.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=10000.0, leverage=2.0, max_equivalent_leverage=4.0))
    _event(capsys)
    expected = 10000.0 * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2.0 * expected, abs=0.01)
    assert float(two) > float(one)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "self-adaptive-quant-grid"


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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.15},
    {"grid_quantity": 9},
    {"grid_quantity": 2},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_slots_map_source_allocation_and_fit_envelope():
    cfg = _preset()["strategy"]
    slots = cfg["grid_quantity"] - 1
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(50000.0 / 7, rel=1e-5)
    assert cfg["order_fraction"] * slots <= cfg["max_total_exposure_fraction"] <= 1.0


def test_last_allowed_slot_succeeds_and_next_slot_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    slots = cfg.grid_quantity - 1
    assert _size(stub, gross=leg * (slots - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * slots) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_same_bar_slots_count_earlier_slots_as_reserved(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    slots = cfg.grid_quantity - 1
    snapshot = SimpleNamespace(current_equity=cfg.initial_capital,
                               current_gross_exposure=leg * (slots - 2), reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        assert Cls._qty(stub, 100.0, leg) is not None
        assert _event(capsys)["context"]["reserved_open_order_exposure"] == pytest.approx(leg)
        assert Cls._qty(stub, 100.0, 2 * leg) is None
        assert _event(capsys)["event"] == "order_sizing.rejected"
    assert "exclude_order_ids" not in reader.call_args.kwargs


def _grid_stub(sizes=(1.0, 1.0, 1.0)):
    """Strategy stub on a manual 80..100 grid of five lines: a close at 82 opens slots 1-3."""
    grid = strategy_module.AdaptiveGridState(
        auto_bounds=False, bound_source="high_low", bound_lookback=10, bound_deviation=0.1,
        upper_bound=100.0, lower_bound=80.0, grid_quantity=5, allocation_capital=1000.0,
    )
    sizes, orders = list(sizes), []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type="B"), _grid=grid, _slot_orders={},
        _exit_pending=False, sized=[], orders=orders, logs=[], cached={},
        instrument=SimpleNamespace(multiplier=2.0, make_qty=lambda raw, round_down: raw),
        portfolio=SimpleNamespace(is_net_long=lambda i: False, net_position=lambda i: 0.0),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(client_order_id=f"O-{len(orders) + 1}", **kw)),
        submit_order=orders.append, _has_pending=lambda: False,
        _sell_slot=lambda *a: pytest.fail("no slot is held"),
    )
    stub.cache = SimpleNamespace(order=lambda client_order_id: stub.cached.get(str(client_order_id)))
    stub.log = SimpleNamespace(warning=stub.logs.append)
    stub._qty = lambda price, notional: (stub.sized.append(notional), sizes.pop(0))[1]
    for name in ("_buy_slots", "_net_long", "_release_slots", "on_order_filled", "on_order_denied",
                 "on_order_rejected", "on_order_canceled", "on_order_expired"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub


def _bar(close):
    return SimpleNamespace(bar_type="B", close=SimpleNamespace(as_double=lambda: close))


def test_same_bar_buys_go_out_as_one_order_of_the_summed_quantity():
    stub = _grid_stub(sizes=(0.1, 0.2, 0.4))
    Cls.on_bar(stub, _bar(82.0))
    [order] = stub.orders
    assert order.order_side == OrderSide.BUY and order.quantity == Decimal("0.7")
    assert stub.sized == pytest.approx([0.0, 0.1 * 82.0 * 2.0, 0.3 * 82.0 * 2.0])
    assert stub._grid.slot_quantities == [0.0, 0.1, 0.2, 0.4, 0.0]
    assert stub._slot_orders == {"O-1": ((1, 0.1), (2, 0.2), (3, 0.4))}


def test_bar_that_sells_and_buys_submits_the_buy_first():
    stub = _grid_stub(sizes=(0.5,))
    stub._grid.set_slot(1, 1.0)
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: True, net_position=lambda i: 1.0)
    stub._stop_required = lambda bar: False
    stub._sell_slot = lambda quantity, remaining: (stub.orders.append(("SELL", quantity, remaining)), quantity)[1]
    Cls.on_bar(stub, _bar(92.0))
    buy, sell = stub.orders
    assert buy.order_side == OrderSide.BUY and buy.quantity == Decimal("0.5")
    assert sell == ("SELL", 1.0, 1.0)
    assert stub._grid.slot_quantities == [0.0, 0.0, 0.0, 0.5, 0.0]


def test_single_slot_bar_submits_that_slot_alone():
    stub = _grid_stub(sizes=(0.5,))
    Cls.on_bar(stub, _bar(92.0))
    [order] = stub.orders
    assert order.quantity == Decimal("0.5")
    assert stub._grid.slot_quantities == [0.0, 0.0, 0.0, 0.5, 0.0]


def test_slot_rejected_by_sizing_stays_unfilled_and_out_of_the_order():
    stub = _grid_stub(sizes=(0.1, None, 0.4))
    Cls.on_bar(stub, _bar(82.0))
    [order] = stub.orders
    assert order.quantity == Decimal("0.5")
    assert stub._grid.slot_quantities == [0.0, 0.1, 0.0, 0.4, 0.0]
    assert stub._slot_orders == {"O-1": ((1, 0.1), (3, 0.4))}


def test_no_order_when_sizing_rejects_every_slot():
    stub = _grid_stub(sizes=(None, None, None))
    Cls.on_bar(stub, _bar(82.0))
    assert stub.orders == [] and stub._slot_orders == {}
    assert stub._grid.slot_quantities == [0.0] * 5


def test_denial_during_submit_releases_the_slots_and_the_next_bar_buys_again():
    stub = _grid_stub(sizes=(0.1, 0.2, 0.4, 0.1, 0.2, 0.4))

    def deny(order):
        stub.orders.append(order)
        stub.on_order_denied(SimpleNamespace(client_order_id=order.client_order_id))

    stub.submit_order = deny
    Cls.on_bar(stub, _bar(82.0))
    assert stub._grid.slot_quantities == [0.0] * 5 and stub._slot_orders == {}
    assert "O-1 denied" in stub.logs[0]
    stub.submit_order = stub.orders.append
    Cls.on_bar(stub, _bar(82.0))
    assert [order.quantity for order in stub.orders] == [Decimal("0.7"), Decimal("0.7")]
    assert stub._grid.slot_quantities == [0.0, 0.1, 0.2, 0.4, 0.0]


@pytest.mark.parametrize("handler", ["on_order_denied", "on_order_rejected",
                                     "on_order_canceled", "on_order_expired"])
def test_unfilled_closed_buy_releases_every_slot(handler):
    stub = _grid_stub()
    Cls.on_bar(stub, _bar(82.0))
    stub.cached["O-1"] = SimpleNamespace(filled_qty=Decimal("0"), is_closed=True)
    getattr(stub, handler)(SimpleNamespace(client_order_id="O-1"))
    assert stub._grid.slot_quantities == [0.0] * 5 and stub._slot_orders == {}


def test_partially_filled_cancel_keeps_the_filled_share():
    stub = _grid_stub(sizes=(1.0, 1.0, 2.0))
    Cls.on_bar(stub, _bar(82.0))
    stub.cached["O-1"] = SimpleNamespace(filled_qty=Decimal("2"), is_closed=True)
    stub.on_order_canceled(SimpleNamespace(client_order_id="O-1"))
    assert stub._grid.slot_quantities == [0.0, 0.5, 0.5, 1.0, 0.0]
    assert "kept 50%" in stub.logs[0]


def test_fill_stops_tracking_once_the_order_closes():
    stub = _grid_stub()
    Cls.on_bar(stub, _bar(82.0))
    stub.cached["O-1"] = SimpleNamespace(filled_qty=Decimal("1"), is_closed=False)
    stub.on_order_filled(SimpleNamespace(client_order_id="O-1"))
    assert "O-1" in stub._slot_orders
    stub.cached["O-1"] = SimpleNamespace(filled_qty=Decimal("3"), is_closed=True)
    stub.on_order_filled(SimpleNamespace(client_order_id="O-1"))
    stub.on_order_canceled(SimpleNamespace(client_order_id="O-1"))
    assert stub._slot_orders == {} and stub.logs == []
    assert stub._grid.slot_quantities == [0.0, 1.0, 1.0, 1.0, 0.0]


def test_release_keeps_slots_changed_since_submission():
    stub = _grid_stub()
    Cls.on_bar(stub, _bar(82.0))
    stub._grid.set_slot(1, 0.0)
    stub._grid.set_slot(2, 5.0)
    stub.on_order_rejected(SimpleNamespace(client_order_id="O-1"))
    assert stub._grid.slot_quantities == [0.0, 0.0, 5.0, 0.0, 0.0]


def _hl_bar(low):
    return SimpleNamespace(low=SimpleNamespace(as_double=lambda: low))


def test_stop_from_average_entry_and_restart_without_average():
    for positions, low, hit in (([SimpleNamespace(avg_px_open=100.0)], 80.0, True),
                                ([SimpleNamespace(avg_px_open=100.0)], 80.01, False),
                                ([], 99.0, True)):
        stub = SimpleNamespace(id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=20.0),
                               cache=SimpleNamespace(positions_open=lambda **kw: positions))
        assert Cls._stop_required(stub, _hl_bar(low)) is hit


def test_stop_latch_closes_reduce_only_and_holds_until_flat():
    calls = []
    st = {"pending": False}
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT), _exit_pending=False,
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    assert Cls._latch_exit(stub, True) is True
    assert calls == [("cancel",), ("close", True)]
    st["pending"] = True
    assert Cls._latch_exit(stub, False) is True and stub._exit_pending
    st["pending"] = False
    assert Cls._latch_exit(stub, False) is False and not stub._exit_pending


def test_latched_bar_clears_slots_and_submits_no_orders():
    grid = strategy_module.AdaptiveGridState(
        auto_bounds=False, bound_source="high_low", bound_lookback=10, bound_deviation=0.1,
        upper_bound=100.0, lower_bound=80.0, grid_quantity=3, allocation_capital=1000.0,
    )
    grid.set_slot(0, 5.0)
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type="B"), instrument=object(), _grid=grid,
        _exit_pending=True, portfolio=SimpleNamespace(is_net_long=lambda i: True),
        _stop_required=lambda bar: False, _latch_exit=lambda in_position: True,
        _buy_slots=lambda *a: pytest.fail("entry on the latched path"),
        _sell_slot=lambda *a: pytest.fail("slot sell on the latched path"),
    )
    Cls.on_bar(stub, SimpleNamespace(bar_type="B", close=SimpleNamespace(as_double=lambda: 85.0)))
    assert grid.slot_quantities == [0.0, 0.0, 0.0]


def test_slot_sell_is_reduce_only_and_capped_by_position():
    orders = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw)),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=orders.append,
    )
    assert Cls._sell_slot(stub, 5.0, 3.0) == 3.0
    assert orders[0]["reduce_only"] is True and orders[0]["order_side"] == OrderSide.SELL
    assert Cls._sell_slot(stub, 5.0, 0.0) == 0.0
