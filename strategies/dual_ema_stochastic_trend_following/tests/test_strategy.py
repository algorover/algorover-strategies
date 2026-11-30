import ast
import json
import unittest
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_ema_stochastic_trend_following import (
    DualEmaStochasticTrendFollowing,
    DualEmaStochasticTrendFollowingConfig,
)
from strategies.dual_ema_stochastic_trend_following import strategy as module
from strategies.dual_ema_stochastic_trend_following.strategy import _Ema

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dual-ema-stochastic-trend-following"
CLS = DualEmaStochasticTrendFollowing
CONFIG_CLS = DualEmaStochasticTrendFollowingConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides):
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return CONFIG_CLS(**values)


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, high: float, low: float, index: int) -> Bar:
    ts = (index + 1) * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualEmaStochasticTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_ema_period=50,
            slow_ema_period=150,
            stoch_k_length=14,
            stoch_k_smoothing=3,
            stoch_d_length=3,
            oversold_level=30.0,
            overbought_level=70.0,
            stop_lookback=5,
            risk_reward_ratio=2.0,
            initial_capital=100000.0,
            order_fraction=0.3,
        )
        strategy = DualEmaStochasticTrendFollowing(config)
        self.assertEqual(strategy.config.stop_lookback, 5)
        self.assertEqual(strategy.config.risk_reward_ratio, 2.0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        config = DualEmaStochasticTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(values.pop("instrument_id")),
            bar_type=BarType.from_str(values.pop("bar_type")),
            **values,
        )
        self.assertLess(config.fast_ema_period, config.slow_ema_period)
        self.assertLess(config.oversold_level, config.overbought_level)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        CLS(config)
        preset = json.loads(path.read_text(encoding="utf-8"))
        venue = preset["backtest"]["venues"][market["venue"]]
        self.assertNotIn("notional_fraction", preset["strategy"])
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertEqual(config.leverage, venue["default_leverage"])
        # Old default: notional_fraction 0.30 x balance at 1x venue leverage.
        self.assertAlmostEqual(config.leverage * config.order_fraction, 0.3)
        self.assertLessEqual(config.order_fraction, config.max_total_exposure_fraction)
        self.assertGreaterEqual(config.max_equivalent_leverage, config.leverage)

    def test_ema_uses_first_value_seed_then_exponential_updates(self):
        ema = _Ema(3)
        self.assertEqual(ema.update(1.0), 1.0)
        self.assertEqual(ema.update(2.0), 1.5)
        self.assertEqual(ema.update(3.0), 2.25)

    def test_brackets_preserve_five_bar_stop_and_two_to_one_target(self):
        strategy = DualEmaStochasticTrendFollowing(
            DualEmaStochasticTrendFollowingConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100000.0,
                order_fraction=0.3,
            ),
        )
        for index, low in enumerate([95.0, 94.0, 93.0, 92.0, 90.0]):
            strategy._advance(_bar(100.0, 105.0, low, index), trade=False)
        strategy._set_bracket(100.0, min(strategy._stop_lows), is_long=True)
        self.assertEqual(strategy._stop_price, 90.0)
        self.assertEqual(strategy._take_profit_price, 120.0)
        self.assertTrue(strategy._bracket_hit(121.0, 99.0, is_long=True))


STOP_PARAM = "stop_lookback"
LONG_SIGNAL = (True, False, 90.0)
SHORT_SIGNAL = (False, True, 120.0)
INVALID_OVERRIDES = [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"leverage": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"fast_ema_period": 150, "slow_ema_period": 50},
]


def _init_state(strategy):
    strategy._exit_pending = False
    strategy._pending_reversal = None
    strategy._stop_price = 0.0
    strategy._take_profit_price = 0.0


def _stub_signals(strategy, signals):
    strategy._advance = lambda bar, trade: signals or (False, False, 0.0)


class ManifestTests(unittest.TestCase):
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
        constraints = definitions[STOP_PARAM]["constraints"]
        self.assertTrue(
            constraints.get("minimum", 0) > 0 or constraints.get("exclusive_minimum", -1) >= 0
        )
        profile = manifest["execution_profile"]
        leverage = preset["strategy"]["leverage"]
        self.assertEqual(profile["default_leverage"], leverage)
        self.assertEqual(profile["required_leverage"], leverage)
        self.assertGreaterEqual(profile["maximum_supported_leverage"], leverage)
        for variant in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
            for venue in variant["venues"].values():
                self.assertEqual(venue["default_leverage"], leverage)
        # The source opens shorts, so the declaration must allow shorting.
        self.assertIs(profile["shorting_supported"], True)
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")
        kinds = {control["kind"] for control in manifest["risk_controls"]}
        self.assertTrue({"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds)


@pytest.mark.parametrize("overrides", INVALID_OVERRIDES)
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
        result = CLS._quantity(strategy, price)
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


def _sbar(low=100.0, high=110.0, close=105.0):
    return SimpleNamespace(
        bar_type="signal",
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _harness(*, side=None, qty=1.0, avg=100.0, open_orders=(), signals=None):
    calls = []
    state = SimpleNamespace(side=side, qty=qty, avg=avg, orders=list(open_orders))
    config = dict(_preset()["strategy"])
    config["instrument_id"] = "TEST"
    strategy = SimpleNamespace(
        config=SimpleNamespace(**config),
        id="strategy",
        signal_bar_type="signal",
        instrument=SimpleNamespace(make_price=lambda value: value, make_qty=lambda v, **kw: v),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.side == "long",
            is_net_short=lambda ident: state.side == "short",
            is_flat=lambda ident: state.side is None,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            order=lambda client_order_id: None,
            positions_open=lambda **kw: (
                [SimpleNamespace(avg_px_open=state.avg, quantity=state.qty,
                                 is_long=state.side == "long")]
                if state.side else []
            ),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", client_order_id="E-1", **kw),
            stop_market=lambda **kw: SimpleNamespace(kind="stop", is_closed=False, **kw),
            limit=lambda **kw: SimpleNamespace(kind="limit", is_closed=False, **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(CLS).items():
        if isinstance(value, FunctionType):
            setattr(strategy, name, MethodType(value, strategy))
    _init_state(strategy)
    _stub_signals(strategy, signals)
    strategy._quantity = Mock(return_value=3.0)
    return strategy, calls, state


def _entries(calls):
    return [call[1] for call in calls if call[0] == "submit" and call[1].kind == "market"
            and not getattr(call[1], "reduce_only", False)]


def test_bracket_hit_latches_reduce_only_close_until_flat_without_pending():
    strategy, calls, state = _harness(side="long", avg=100.0, signals=LONG_SIGNAL)
    strategy._stop_price, strategy._take_profit_price = 90.0, 120.0
    strategy.on_bar(_sbar(low=89.0, high=101.0, close=95.0))
    assert calls[:2] == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_sbar(low=100.0, high=101.0, close=100.5))  # still long: keep closing
    assert ("close", "TEST", True) in calls
    state.side, state.orders = None, [object()]
    calls.clear()
    strategy.on_bar(_sbar())  # flat but a working order remains
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    strategy.on_bar(_sbar())  # flat and idle: latch clears, no entry on this bar
    assert strategy._exit_pending is False
    assert strategy._stop_price == 0.0
    strategy._quantity.assert_not_called()
    assert _entries(calls) == []


def test_short_bracket_stop_closes_reduce_only():
    strategy, calls, _ = _harness(side="short", avg=100.0, signals=SHORT_SIGNAL)
    strategy._stop_price, strategy._take_profit_price = 110.0, 80.0
    strategy.on_bar(_sbar(low=99.0, high=111.0, close=105.0))
    assert ("close", "TEST", True) in calls
    assert strategy._exit_pending is True
    strategy._quantity.assert_not_called()


def test_open_position_without_bracket_fails_closed():
    strategy, calls, _ = _harness(side="long", avg=100.0)
    strategy.on_bar(_sbar(low=100.0, high=101.0, close=100.5))
    assert ("close", "TEST", True) in calls
    assert strategy._exit_pending is True


def test_bracket_inside_levels_keeps_position():
    strategy, calls, _ = _harness(side="long", avg=100.0)
    strategy._stop_price, strategy._take_profit_price = 90.0, 120.0
    strategy.on_bar(_sbar(low=95.0, high=110.0, close=100.0))
    assert calls == []
    assert strategy._exit_pending is False


def test_entry_sets_source_bracket():
    strategy, calls, _ = _harness(signals=LONG_SIGNAL)
    strategy.on_bar(_sbar(low=100.0, high=106.0, close=105.0))
    assert strategy._stop_price == 90.0
    assert strategy._take_profit_price == 135.0


def test_flat_signal_sizes_one_opening():
    strategy, calls, _ = _harness(signals=LONG_SIGNAL)
    strategy.on_bar(_sbar(low=100.0, high=106.0, close=105.0))
    strategy._quantity.assert_called_once_with(105.0)
    entries = _entries(calls)
    assert len(entries) == 1 and entries[0].order_side == OrderSide.BUY


def test_pending_order_blocks_new_opening():
    strategy, calls, _ = _harness(signals=LONG_SIGNAL, open_orders=[object()])
    strategy.on_bar(_sbar(low=100.0, high=106.0, close=105.0))
    strategy._quantity.assert_not_called()
    assert _entries(calls) == []


def test_reversal_closes_first_and_opens_only_when_flat():
    strategy, calls, state = _harness(side="short", avg=105.0, signals=LONG_SIGNAL)
    strategy._stop_price, strategy._take_profit_price = 130.0, 60.0
    strategy.on_bar(_sbar(low=100.0, high=106.0, close=105.0))
    assert ("close", "TEST", True) in calls
    strategy._quantity.assert_not_called()
    assert _entries(calls) == []
    # Close fill still reported while a working order remains: no opening yet.
    state.side, state.orders = None, [object()]
    strategy.on_position_closed(object())
    strategy._quantity.assert_not_called()
    # Flat with no working orders: the pending reversal opens once.
    state.orders = []
    strategy.on_position_closed(object())
    strategy._quantity.assert_called_once_with(105.0)
    entries = _entries(calls)
    assert len(entries) == 1 and entries[0].order_side == OrderSide.BUY
    strategy.on_position_closed(object())
    assert strategy._quantity.call_count == 1


if __name__ == "__main__":
    unittest.main()
