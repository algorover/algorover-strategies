import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_pivot_point_backtest import (
    DynamicPivotPointBacktest,
    DynamicPivotPointBacktestConfig,
)
from strategies.dynamic_pivot_point_backtest import strategy as module
from strategies.dynamic_pivot_point_backtest.strategy import (
    calculate_pivot_levels,
    stop_hit,
    update_signal_position,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class DynamicPivotPointBacktestTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DynamicPivotPointBacktestConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            reverse=False,
            warmup_days=1,
        )
        strategy = DynamicPivotPointBacktest(config)
        self.assertFalse(strategy.config.reverse)

    def test_pivot_levels_match_source_formula(self) -> None:
        resistance, support = calculate_pivot_levels(110.0, 90.0, 100.0)
        self.assertEqual(resistance, 110.0)
        self.assertEqual(support, 90.0)

    def test_signal_persists_and_breakouts_change_direction(self) -> None:
        self.assertEqual(update_signal_position(111.0, 110.0, 90.0, 0), 1)
        self.assertEqual(update_signal_position(100.0, 110.0, 90.0, 1), 1)
        self.assertEqual(update_signal_position(89.0, 110.0, 90.0, 1), -1)

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = DynamicPivotPointBacktestConfig.parse(json.dumps(strategy_payload))
        DynamicPivotPointBacktest(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_payload["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_payload["bar_type"])

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "dynamic_pivot_point_backtest",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIsNotNone(resolved)


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _sizing_strategy(**overrides):
    cfg = {**_preset(), **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DynamicPivotPointBacktest._qty(strategy, 100.0)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage)
    c = strategy.config
    quantity = _size(strategy)
    assert quantity == pytest.approx(c.initial_capital * leverage * c.order_fraction / 200.0, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-pivot-point-backtest"
    assert event["context"]["target_notional"] == pytest.approx(
        c.initial_capital * leverage * c.order_fraction)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    cap = c.initial_capital * c.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(strategy, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    reads = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
             and n.attr in {"balance_total", "balance_free", "account_for_venue", "trade_size"}]
    assert reads == []


def test_stop_hit_uses_actual_average_fill_and_fails_closed():
    assert not stop_hit(100.0, 120.0, 90.01, 10.0, is_long=True)
    assert stop_hit(100.0, 120.0, 90.0, 10.0, is_long=True)
    assert not stop_hit(100.0, 109.99, 80.0, 10.0, is_long=False)
    assert stop_hit(100.0, 110.0, 80.0, 10.0, is_long=False)
    assert stop_hit(None, 100.0, 100.0, 10.0, is_long=True)


def _px(value: float):
    return SimpleNamespace(as_double=lambda: value)


def _daily_bar(high: float, low: float, close: float):
    return SimpleNamespace(bar_type=BAR_TYPE, high=_px(high), low=_px(low), close=_px(close))


def _live_strategy(*, side: str, avg: float = 100.0, pending: bool = False):
    config = DynamicPivotPointBacktestConfig(instrument_id=INSTRUMENT, bar_type=BAR_TYPE)
    strategy = DynamicPivotPointBacktest(config)
    state = {"side": side, "pending": pending}
    calls = []
    strategy.instrument = object()
    portfolio = SimpleNamespace(
        is_net_long=lambda ident: state["side"] == "long",
        is_net_short=lambda ident: state["side"] == "short",
        is_flat=lambda ident: state["side"] == "flat",
    )
    cache = SimpleNamespace(
        positions_open=lambda **kw: ([SimpleNamespace(avg_px_open=avg)]
                                     if state["side"] != "flat" else []),
        orders_open=lambda **kw: [object()] if state["pending"] else [],
        orders_inflight=lambda **kw: [],
    )
    return strategy, state, calls, portfolio, cache


def _patched(strategy, portfolio, cache, calls):
    return [
        patch.object(type(strategy), "portfolio", property(lambda self: portfolio)),
        patch.object(type(strategy), "cache", property(lambda self: cache)),
        patch.object(strategy, "cancel_all_orders", lambda ident: calls.append("cancel")),
        patch.object(strategy, "close_all_positions",
                     lambda ident, reduce_only: calls.append(("close", reduce_only))),
        patch.object(strategy, "_submit_entry", Mock()),
    ]


def _run(strategy, portfolio, cache, calls, fn):
    patches = _patched(strategy, portfolio, cache, calls)
    for item in patches:
        item.start()
    try:
        fn()
        return strategy._submit_entry
    finally:
        for item in reversed(patches):
            item.stop()


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, state, calls, portfolio, cache = _live_strategy(side="long")
    strategy._previous_ohlc = (120.0, 80.0, 100.0)
    strategy._raw_position = 1

    def scenario():
        strategy.on_bar(_daily_bar(100.0, 89.0, 95.0))
        assert calls == ["cancel", ("close", True)] and strategy._exit_pending
        strategy.on_bar(_daily_bar(130.0, 99.0, 125.0))  # still long, recovered: keep closing
        assert calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
        state["side"] = "flat"
        strategy.on_bar(_daily_bar(140.0, 120.0, 135.0))  # flat, nothing pending: clear, no entry
        assert not strategy._exit_pending
    entry = _run(strategy, portfolio, cache, calls, scenario)
    entry.assert_not_called()


def test_stop_latch_waits_for_pending_orders_when_flat():
    strategy, state, calls, portfolio, cache = _live_strategy(side="flat", pending=True)
    strategy._exit_pending = True
    entry = _run(strategy, portfolio, cache, calls,
                 lambda: strategy.on_bar(_daily_bar(100.0, 90.0, 95.0)))
    assert calls == ["cancel"] and strategy._exit_pending
    entry.assert_not_called()


def test_reversal_closes_first_and_opens_only_when_flat():
    strategy, state, calls, portfolio, cache = _live_strategy(side="short", avg=100.0)
    strategy._previous_ohlc = (101.0, 99.0, 100.0)  # R1 = 102, S1 = 98

    def scenario():
        strategy.on_bar(_daily_bar(103.0, 99.5, 102.5))  # long breakout while short
        assert calls == [("close", True)]
        strategy._submit_entry.assert_not_called()
        event = SimpleNamespace(instrument_id=INSTRUMENT)
        state["pending"] = True
        state["side"] = "flat"
        strategy.on_position_closed(event)  # pending order: still no entry
        strategy._submit_entry.assert_not_called()
        strategy._deferred_entry = (module.OrderSide.BUY, 102.5)
        state["pending"] = False
        strategy.on_position_closed(event)
        strategy._submit_entry.assert_called_once_with(module.OrderSide.BUY, 102.5)
    _run(strategy, portfolio, cache, calls, scenario)


def test_invalid_config_rejected():
    with pytest.raises(ValueError, match="exposure envelope"):
        DynamicPivotPointBacktest(DynamicPivotPointBacktestConfig(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE,
            order_fraction=0.5, max_total_exposure_fraction=0.4))
    with pytest.raises(ValueError, match="max_total_exposure_fraction"):
        DynamicPivotPointBacktest(DynamicPivotPointBacktestConfig(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE, max_total_exposure_fraction=1.5))
    with pytest.raises(ValueError, match="stop_loss_pct"):
        DynamicPivotPointBacktest(DynamicPivotPointBacktestConfig(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE, stop_loss_pct=0.01))


def test_manifest_declarations_match_preset():
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    preset = _preset()
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    venue = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]["venues"]["BINANCE"]
    assert venue["starting_balance"] == preset["initial_capital"]
    assert venue["default_leverage"] == preset["leverage"]
    assert preset["order_fraction"] <= preset["max_total_exposure_fraction"] <= 1.0
    # Legacy fixed 1 ETH at the 1860.175 median daily close over 100000 x 1 capital.
    assert preset["order_fraction"] == pytest.approx(1.0 * 1860.175 / 100000.0)


if __name__ == "__main__":
    unittest.main()
