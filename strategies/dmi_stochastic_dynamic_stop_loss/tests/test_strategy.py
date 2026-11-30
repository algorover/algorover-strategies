import ast
import json
import unittest
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dmi_stochastic_dynamic_stop_loss import (
    DmiStochasticDynamicStopLoss,
    DmiStochasticDynamicStopLossConfig,
)
from strategies.dmi_stochastic_dynamic_stop_loss import strategy as module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dmi-stochastic-dynamic-stop-loss"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> DmiStochasticDynamicStopLossConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return DmiStochasticDynamicStopLossConfig(**values)


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DmiStochasticDynamicStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.dmi_length, 14)
        self.assertEqual(config.adx_threshold, 25.0)
        self.assertEqual(config.stochastic_k_length, 14)
        self.assertEqual(config.stochastic_d_length, 3)
        self.assertEqual(config.leverage, 1.0)
        self.assertEqual(config.order_fraction, 0.3)

    def test_source_signal_direction_and_strict_thresholds(self) -> None:
        signal = DmiStochasticDynamicStopLoss._signals
        self.assertEqual(signal(30.0, 10.0, 26.0, 19.0, 25.0), (True, False))
        self.assertEqual(signal(10.0, 30.0, 26.0, 81.0, 25.0), (False, True))
        self.assertEqual(signal(30.0, 10.0, 25.0, 19.0, 25.0), (False, False))
        self.assertEqual(signal(30.0, 10.0, 26.0, 20.0, 25.0), (False, False))

    def test_global_close_extrema_do_not_reset_during_updates(self) -> None:
        config = DmiStochasticDynamicStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            dmi_length=2,
            stochastic_k_length=2,
        )
        strategy = DmiStochasticDynamicStopLoss(config)
        for close in (100.0, 90.0, 110.0, 105.0, 108.0):
            strategy._advance_values(high=close + 2.0, low=close - 2.0, close=close)
        self.assertEqual(strategy._lowest_close, 90.0)
        self.assertEqual(strategy._highest_close, 110.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset = _preset()
        config = _config_from_preset()
        DmiStochasticDynamicStopLoss(config)
        market = preset["backtest"]["markets"][0]
        venue = preset["backtest"]["venues"][market["venue"]]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertNotIn("notional_fraction", preset["strategy"])
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertEqual(config.leverage, venue["default_leverage"])
        # Old default: notional_fraction 0.30 x balance at 1x venue leverage.
        self.assertAlmostEqual(config.leverage * config.order_fraction, 0.3)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertGreaterEqual(
            config.max_equivalent_leverage, config.leverage * config.order_fraction,
        )

    def test_manifest_declarations_match_preset(self) -> None:
        manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
        preset = _preset()
        definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
        self.assertEqual(definitions.keys(), preset["strategy"].keys())
        for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
            self.assertEqual(definitions[name]["role"], "public_runtime")
            self.assertIs(definitions[name]["editable"], True)
        envelope = definitions["max_total_exposure_fraction"]
        self.assertEqual(envelope["role"], "strategy_private")
        self.assertIs(envelope["editable"], False)
        profile = manifest["execution_profile"]
        leverage = preset["strategy"]["leverage"]
        self.assertEqual(profile["default_leverage"], leverage)
        self.assertEqual(profile["required_leverage"], leverage)
        self.assertGreaterEqual(profile["maximum_supported_leverage"], leverage)
        for venue in preset["backtest"]["venues"].values():
            self.assertEqual(venue["default_leverage"], leverage)
        for variant in preset["backtest"]["venue_variants"].values():
            for venue in variant["venues"].values():
                self.assertEqual(venue["default_leverage"], leverage)
        # The source opens shorts, so the declaration must allow shorting.
        self.assertIs(profile["shorting_supported"], True)
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")
        kinds = {control["kind"] for control in manifest["risk_controls"]}
        self.assertTrue({"position_control", "risk_exit", "exception_protection"} <= kinds)


# ---------------------------------------------------------------- invalid config


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"leverage": 0.5},
        {"order_fraction": 0.3, "max_total_exposure_fraction": 1.5},
    ],
)
def test_invalid_managed_config_rejected(overrides):
    with pytest.raises(ValueError):
        DmiStochasticDynamicStopLoss(_config_from_preset(**overrides))


# ------------------------------------------------------------------ sizing


def _sizing_strategy(**config):
    values = dict(
        instrument_id="ETHUSDT-PERP.BINANCE",
        initial_capital=100000.0,
        leverage=1.0,
        order_fraction=0.3,
        max_equivalent_leverage=5.0,
        max_total_exposure_fraction=0.4,
    )
    values.update(config)
    return SimpleNamespace(
        config=SimpleNamespace(**values),
        portfolio=object(),
        cache=object(),
        instrument=SimpleNamespace(
            multiplier=2.0,
            min_quantity=0.01,
            min_notional=1.0,
            make_qty=lambda raw, round_down: int(raw * 100) / 100,
        ),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross,
        reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DmiStochasticDynamicStopLoss._quantity(strategy, price)
    reader.assert_called_once_with(
        strategy.portfolio, strategy.cache, [strategy.config.instrument_id], fallback_price=price,
    )
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0, 4.0])
def test_sizing_is_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage)
    quantity = _size(strategy)
    # initial_capital x leverage x order_fraction / (price x multiplier)
    assert quantity == pytest.approx(100000.0 * leverage * 0.3 / (100.0 * 2.0))
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG
    assert event["context"]["target_notional"] == pytest.approx(30000.0 * leverage)
    assert event["context"]["actual_notional"] == pytest.approx(30000.0 * leverage)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    cfg = strategy.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        result = _size(strategy, gross=cap)
    elif kind == "reservation":
        result = _size(strategy, reserved=cap)
    assert result is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["strategy_slug"] == SLUG
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "capital_fraction_decision"
    ]
    assert calls
    for call in calls:
        assert {
            "current_equity",
            "current_gross_exposure",
            "reserved_open_order_exposure",
            "max_equivalent_leverage",
        } <= {keyword.arg for keyword in call.keywords}
    balance_reads = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in {"balance_total", "account_for_venue"}
    ]
    assert balance_reads == []


# --------------------------------------------------------- order-path harness


def _bar(low=100.0, high=110.0, close=105.0):
    return SimpleNamespace(
        bar_type="signal",
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _harness(*, long=False, short=False, position_qty=None, open_orders=(), signals=None):
    calls = []
    positions = [] if position_qty is None else [SimpleNamespace(quantity=position_qty, is_long=long)]
    state = SimpleNamespace(long=long, short=short, positions=positions, orders=list(open_orders))
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST"),
        id="strategy",
        signal_bar_type="signal",
        instrument=SimpleNamespace(make_price=lambda value: value),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            order=lambda client_order_id: None,
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", client_order_id="E-1", **kw),
            stop_market=lambda **kw: SimpleNamespace(kind="stop", is_closed=False, **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
        _lowest_close=90.0,
        _highest_close=120.0,
        _entry_order_id=None,
        _stop_order=None,
        _stop_level=None,
        _pending_reversal=None,
        _exit_pending=False,
    )
    for name, value in vars(DmiStochasticDynamicStopLoss).items():
        if isinstance(value, FunctionType):
            setattr(strategy, name, MethodType(value, strategy))
    strategy._advance = lambda bar, trade: signals
    strategy._quantity = Mock(return_value=3.0)
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def test_crossed_stop_level_latches_reduce_only_close_until_flat():
    strategy, calls, state = _harness(long=True, position_qty=2.5)
    strategy._stop_level = 95.0
    strategy._stop_order = SimpleNamespace(is_closed=True)  # stop rejected or not triggered
    strategy.on_bar(_bar(low=94.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    strategy._quantity.assert_not_called()
    # Still open on the next bar: keep closing even without a new breach.
    calls.clear()
    strategy.on_bar(_bar(low=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    # Actually flat but a working order remains: keep the latch.
    state.long, state.positions, state.orders = False, [], [object()]
    calls.clear()
    strategy.on_bar(_bar())
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    # Flat with no working orders: latch releases without opening on that bar.
    state.orders = []
    strategy.on_bar(_bar())
    assert strategy._exit_pending is False
    strategy._quantity.assert_not_called()


def test_short_crossed_stop_level_closes_reduce_only():
    strategy, calls, _ = _harness(short=True, position_qty=1.0)
    strategy._stop_level = 108.0
    strategy.on_bar(_bar(high=109.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_open_position_without_stop_level_is_closed():
    strategy, calls, _ = _harness(short=True, position_qty=1.0)
    strategy.on_bar(_bar())
    assert ("close", "TEST", True) in calls


def test_missing_stop_is_restored_from_actual_position():
    strategy, calls, _ = _harness(long=True, position_qty=2.5)
    strategy._stop_level = 95.0
    strategy._stop_order = SimpleNamespace(is_closed=True)  # e.g. rejected
    strategy.on_bar(_bar(low=100.0))
    stops = _submitted(calls)
    assert len(stops) == 1
    assert stops[0].kind == "stop"
    assert stops[0].order_side == OrderSide.SELL
    assert stops[0].quantity == 2.5
    assert stops[0].trigger_price == 95.0
    assert stops[0].reduce_only is True


def test_entry_fill_places_reduce_only_stop_from_actual_position():
    strategy, calls, _ = _harness(short=True, position_qty=4.0)
    strategy._entry_order_id = "E-1"  # cache.order returns None: entry no longer working
    strategy._stop_level = 120.0
    strategy.on_position_opened(object())
    submitted = _submitted(calls)
    assert submitted[0].order_side == OrderSide.BUY
    assert submitted[0].quantity == 4.0
    assert submitted[0].reduce_only is True
    assert strategy._entry_order_id is None


def test_flat_long_signal_sizes_one_opening_and_records_stop_level():
    strategy, calls, _ = _harness(signals=(True, False))
    strategy.on_bar(_bar(close=105.0))
    strategy._quantity.assert_called_once_with(105.0)
    submitted = _submitted(calls)
    assert len(submitted) == 1
    assert submitted[0].kind == "market"
    assert submitted[0].order_side == OrderSide.BUY
    assert strategy._stop_level == 90.0


def test_pending_order_blocks_new_opening():
    strategy, calls, _ = _harness(signals=(True, False), open_orders=[object()])
    strategy.on_bar(_bar())
    strategy._quantity.assert_not_called()
    assert calls == []


def test_same_side_signal_moves_stop_without_opening():
    strategy, calls, _ = _harness(long=True, position_qty=2.0, signals=(True, False))
    working = SimpleNamespace(is_closed=False)
    strategy._stop_order = working
    strategy._stop_level = 95.0
    strategy._lowest_close = 92.0
    strategy.on_bar(_bar(low=100.0))
    strategy._quantity.assert_not_called()
    assert ("cancel_order", working) in calls
    stops = _submitted(calls)
    assert [(s.quantity, s.trigger_price, s.reduce_only) for s in stops] == [(2.0, 92.0, True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(short=True, position_qty=2.0, signals=(True, False))
    working = SimpleNamespace(is_closed=False)
    strategy._stop_order = working
    strategy._stop_level = 125.0
    strategy.on_bar(_bar(high=110.0, close=105.0))
    assert ("cancel_order", working) in calls
    assert ("close", "TEST", True) in calls
    strategy._quantity.assert_not_called()  # never sized while the opposite position is open
    assert strategy._pending_reversal == (OrderSide.BUY, 105.0, 90.0)
    # Close fill not yet applied: still not flat.
    strategy.on_order_canceled(object())
    strategy._quantity.assert_not_called()
    # Flat but another working order remains.
    state.short, state.positions, state.orders = False, [], [object()]
    strategy.on_position_closed(object())
    strategy._quantity.assert_not_called()
    # Flat and no working orders: open the reversed position.
    state.orders = []
    strategy.on_position_closed(object())
    strategy._quantity.assert_called_once_with(105.0)
    assert strategy._pending_reversal is None
    assert strategy._stop_level == 90.0


def test_stale_reversal_is_dropped_on_next_bar():
    strategy, _, _ = _harness()
    strategy._pending_reversal = (OrderSide.BUY, 105.0, 90.0)
    strategy.on_bar(_bar())
    assert strategy._pending_reversal is None
    strategy._quantity.assert_not_called()


def test_stop_drops_pending_reversal_and_closes_reduce_only():
    strategy, calls, state = _harness(long=True, position_qty=1.0)
    strategy._pending_reversal = (OrderSide.SELL, 100.0, 120.0)
    strategy.on_stop()
    assert strategy._pending_reversal is None
    assert ("cancel_all", "TEST") in calls
    assert ("close", "TEST", True) in calls
    state.long, state.positions = False, []
    strategy.on_position_closed(object())
    strategy._quantity.assert_not_called()


if __name__ == "__main__":
    unittest.main()
