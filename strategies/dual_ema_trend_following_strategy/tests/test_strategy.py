from __future__ import annotations

import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_ema_trend_following_strategy.strategy import crossover_action
from strategies.dual_ema_trend_following_strategy.strategy import DualEmaTrendFollowing
from strategies.dual_ema_trend_following_strategy.strategy import DualEmaTrendFollowingConfig
from strategies.dual_ema_trend_following_strategy.strategy import protective_exit_reason
from strategies.dual_ema_trend_following_strategy import strategy as module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dual-ema-trend-following-strategy"
CLS = DualEmaTrendFollowing


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> DualEmaTrendFollowingConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return DualEmaTrendFollowingConfig(**values)


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def make_config(**overrides) -> DualEmaTrendFollowingConfig:
    """Build a configuration with explicit FMZ source defaults."""
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "fast_ema_period": 8,
        "slow_ema_period": 21,
        "sides": "Both",
        "percent_or_pips": "Percent",
        "stop_loss_long": 0.0,
        "stop_loss_short": 0.0,
        "take_profit_long": 0.0,
        "take_profit_short": 0.0,
        "initial_capital": 100000.0,
        "order_fraction": 1.0,
        "warmup_days": 5,
    }
    values.update(overrides)
    return DualEmaTrendFollowingConfig(**values)


class DualEmaTrendFollowingTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = make_config()
        self.assertEqual(config.fast_ema_period, 8)
        self.assertEqual(config.slow_ema_period, 21)
        self.assertEqual(config.sides, "Both")
        self.assertEqual(config.percent_or_pips, "Percent")
        self.assertEqual(config.stop_loss_long, 0.0)
        self.assertEqual(config.stop_loss_short, 0.0)
        self.assertEqual(config.take_profit_long, 0.0)
        self.assertEqual(config.take_profit_short, 0.0)

    def test_crossover_actions_preserve_direction_and_side_modes(self) -> None:
        cross_up = {
            "previous_fast": 99.0,
            "previous_slow": 100.0,
            "current_fast": 101.0,
            "current_slow": 100.0,
        }
        cross_down = {
            "previous_fast": 101.0,
            "previous_slow": 100.0,
            "current_fast": 99.0,
            "current_slow": 100.0,
        }
        self.assertEqual(crossover_action(sides="Both", **cross_up), "ENTER_LONG")
        self.assertEqual(crossover_action(sides="Both", **cross_down), "ENTER_SHORT")
        self.assertEqual(crossover_action(sides="Short", **cross_up), "EXIT_SHORT")
        self.assertEqual(crossover_action(sides="Long", **cross_down), "EXIT_LONG")
        self.assertIsNone(crossover_action(sides="None", **cross_up))

    def test_equal_current_emas_do_not_create_a_cross(self) -> None:
        self.assertIsNone(
            crossover_action(
                previous_fast=99.0,
                previous_slow=100.0,
                current_fast=100.0,
                current_slow=100.0,
                sides="Both",
            ),
        )

    def test_percent_protective_exits_are_symmetric(self) -> None:
        common = {
            "entry_price": 100.0,
            "stop_input": 2.0,
            "take_profit_input": 4.0,
            "percent_or_pips": "Percent",
            "tick_size": 0.1,
            "point_value": 1.0,
        }
        self.assertEqual(
            protective_exit_reason(is_long=True, high=101.0, low=97.9, **common),
            "STOP",
        )
        self.assertEqual(
            protective_exit_reason(is_long=False, high=101.0, low=95.9, **common),
            "TARGET",
        )

    def test_zero_protective_inputs_disable_exits(self) -> None:
        self.assertIsNone(
            protective_exit_reason(
                is_long=True,
                entry_price=100.0,
                high=200.0,
                low=1.0,
                stop_input=0.0,
                take_profit_input=0.0,
                percent_or_pips="Percent",
                tick_size=0.1,
                point_value=1.0,
            ),
        )

    def test_pips_are_interpreted_as_strategy_exit_ticks(self) -> None:
        self.assertEqual(
            protective_exit_reason(
                is_long=True,
                entry_price=100.0,
                high=101.0,
                low=99.4,
                stop_input=5.0,
                take_profit_input=0.0,
                percent_or_pips="Pips",
                tick_size=0.1,
                point_value=2.0,
            ),
            "STOP",
        )

    def test_invalid_config_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "fast_ema_period"):
            DualEmaTrendFollowing(make_config(fast_ema_period=21))
        with self.assertRaisesRegex(ValueError, "sides"):
            DualEmaTrendFollowing(make_config(sides="Invalid"))
        with self.assertRaisesRegex(ValueError, "non-negative"):
            DualEmaTrendFollowing(make_config(stop_loss_long=-1.0))

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        market = preset["backtest"]["markets"][0]
        strategy = preset["strategy"]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertLess(strategy["fast_ema_period"], strategy["slow_ema_period"])
        self.assertGreaterEqual(strategy["warmup_days"] * 12, strategy["slow_ema_period"])
        DualEmaTrendFollowingConfig(**strategy)
        config = _config_from_preset()
        DualEmaTrendFollowing(config)
        venue = preset["backtest"]["venues"][market["venue"]]
        self.assertNotIn("notional_fraction", strategy)
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertEqual(config.leverage, venue["default_leverage"])
        # Old default: notional_fraction 1.0 x balance at 1x venue leverage.
        self.assertAlmostEqual(config.leverage * config.order_fraction, 0.95)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertGreaterEqual(config.max_equivalent_leverage, config.leverage)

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
        self.assertGreater(definitions["stop_loss_pct"]["constraints"]["minimum"], 0)
        profile = manifest["execution_profile"]
        leverage = preset["strategy"]["leverage"]
        self.assertEqual(profile["default_leverage"], leverage)
        self.assertEqual(profile["required_leverage"], leverage)
        self.assertGreaterEqual(profile["maximum_supported_leverage"], leverage)
        for variant in [preset["backtest"], *preset["backtest"]["venue_variants"].values()]:
            for venue in variant["venues"].values():
                self.assertEqual(venue["default_leverage"], leverage)
        self.assertIs(profile["shorting_supported"], True)
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")
        kinds = {control["kind"] for control in manifest["risk_controls"]}
        self.assertTrue({"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds)


@pytest.mark.parametrize(
    "overrides",
    [
        {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
        {"leverage": 0.5},
        {"max_total_exposure_fraction": 1.5},
        {"stop_loss_pct": 0.0001},
        {"stop_loss_pct": 100.0},
    ],
)
def test_invalid_managed_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config_from_preset(**overrides))


# ------------------------------------------------------------------ sizing


def _sizing_strategy(**config):
    values = dict(_preset()["strategy"])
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
        result = CLS._position_quantity(strategy, price)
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
    strategy = _sizing_strategy(leverage=leverage, max_equivalent_leverage=leverage)
    cfg = strategy.config
    quantity = _size(strategy)
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG
    assert event["context"]["target_notional"] == pytest.approx(
        cfg.initial_capital * leverage * cfg.order_fraction
    )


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
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not attributes & {"balance_total", "balance_free", "account_for_venue"}


# --------------------------------------------------------- order-path harness


def _bar(low=100.0, high=110.0, close=105.0):
    return SimpleNamespace(
        bar_type=BAR_TYPE,
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
    )


class _Ema:
    def __init__(self, values):
        self._values = list(values)
        self.value = self._values.pop(0)
        self.initialized = True

    def update_raw(self, close):
        if self._values:
            self.value = self._values.pop(0)


def _harness(*, side=None, avg=100.0, open_orders=(), cross=None, **config):
    """``side`` is None (flat), "long" or "short"; ``cross`` is "up"/"down"/None."""
    calls = []
    state = SimpleNamespace(side=side, avg=avg, orders=list(open_orders))
    values = dict(
        instrument_id="TEST", bar_type=BAR_TYPE, sides="Both", percent_or_pips="Percent",
        stop_loss_long=0.0, stop_loss_short=0.0, take_profit_long=0.0, take_profit_short=0.0,
        stop_loss_pct=5.0,
    )
    values.update(config)
    fast = {"up": (99.0, 101.0), "down": (101.0, 99.0), None: (101.0, 101.0)}[cross]
    strategy = SimpleNamespace(
        config=SimpleNamespace(**values),
        id="strategy",
        instrument=SimpleNamespace(
            price_increment=SimpleNamespace(as_double=lambda: 0.01), multiplier=1.0,
        ),
        fast_ema=_Ema(fast),
        slow_ema=_Ema((100.0, 100.0)),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.side == "long",
            is_net_short=lambda ident: state.side == "short",
            is_flat=lambda ident: state.side is None,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: (
                [SimpleNamespace(avg_px_open=state.avg)] if state.side else []
            ),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        _entry_reference=0.0,
        _exit_pending=False,
        _pending_entry=None,
    )
    for name, value in vars(CLS).items():
        if isinstance(value, FunctionType):
            setattr(strategy, name, MethodType(value, strategy))
    strategy._position_quantity = Mock(return_value=3.0)
    return strategy, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def test_backstop_is_scaled_and_fails_closed():
    hit = module.backstop_stop_hit
    assert hit(is_long=True, avg_entry_price=100.0, high=101.0, low=95.0, stop_loss_pct=5.0)
    assert not hit(is_long=True, avg_entry_price=100.0, high=101.0, low=95.01, stop_loss_pct=5.0)
    assert hit(is_long=False, avg_entry_price=100.0, high=105.0, low=99.0, stop_loss_pct=5.0)
    assert not hit(is_long=False, avg_entry_price=100.0, high=104.99, low=99.0, stop_loss_pct=5.0)
    assert hit(is_long=True, avg_entry_price=None, high=1.0, low=1.0, stop_loss_pct=5.0)


def test_backstop_latches_reduce_only_close_until_flat_without_pending():
    strategy, calls, state = _harness(side="short", avg=100.0, cross="up")
    strategy.on_bar(_bar(high=106.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_bar(high=101.0))  # price recovered, still short: keep closing
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.side, state.orders = None, [object()]
    calls.clear()
    strategy.on_bar(_bar())
    assert calls == [("cancel_all", "TEST")]
    state.orders = []
    strategy.on_bar(_bar())
    assert strategy._exit_pending is False
    strategy.on_position_closed(object())
    strategy._position_quantity.assert_not_called()


def test_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(side="short", avg=100.0, cross="up")
    strategy.on_bar(_bar(high=103.0, close=102.0))
    assert calls == [("close", "TEST", True)]
    strategy._position_quantity.assert_not_called()
    assert strategy._pending_entry == (OrderSide.BUY, 102.0)
    # Close order still working: a cancel event must not open yet.
    state.orders = [object()]
    strategy.on_order_canceled(object())
    strategy._position_quantity.assert_not_called()
    state.side, state.orders = None, []
    strategy.on_position_closed(object())
    strategy._position_quantity.assert_called_once_with(102.0)
    orders = _submitted(calls)
    assert len(orders) == 1 and orders[0].order_side == OrderSide.BUY
    assert strategy._pending_entry is None


def test_flat_cross_sizes_one_opening_and_pending_blocks():
    strategy, calls, _ = _harness(cross="down")
    strategy.on_bar(_bar())
    strategy._position_quantity.assert_called_once_with(105.0)
    assert _submitted(calls)[0].order_side == OrderSide.SELL
    strategy, calls, _ = _harness(cross="down", open_orders=[object()])
    strategy.on_bar(_bar())
    strategy._position_quantity.assert_not_called()
    assert calls == []


def test_source_protective_stop_still_closes_reduce_only():
    strategy, calls, _ = _harness(side="long", avg=100.0, stop_loss_long=2.0)
    strategy.on_bar(_bar(low=97.9))
    assert calls == [("close", "TEST", True)]
    assert strategy._exit_pending is False


if __name__ == "__main__":
    unittest.main()
