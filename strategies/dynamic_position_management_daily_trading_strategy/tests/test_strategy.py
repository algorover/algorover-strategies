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
from strategies.dynamic_position_management_daily_trading_strategy import (
    DynamicPositionManagementDailyTradingStrategy,
    DynamicPositionManagementDailyTradingStrategyConfig,
)
from strategies.dynamic_position_management_daily_trading_strategy import (
    strategy as _sizing_module,
)
from strategies.dynamic_position_management_daily_trading_strategy.strategy import stop_hit


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicPositionManagementDailyTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            profit_target_pct=0.3,
            loss_target_pct=0.2,
            start_year=2021,
        )
        strategy = DynamicPositionManagementDailyTradingStrategy(config)
        self.assertEqual(strategy.config.profit_target_pct, 0.3)
        self.assertEqual(strategy.config.loss_target_pct, 0.2)
        self.assertEqual(strategy.config.start_year, 2021)
        # Legacy equity_fraction 2.0 == leverage 2 x order_fraction 1.0.
        self.assertEqual(strategy.config.leverage * strategy.config.order_fraction, 2.0)

    def test_reachable_daily_lifecycle(self):
        decide = DynamicPositionManagementDailyTradingStrategy._daily_action
        common = {"bar_year": 2026, "start_year": 2021, "profit_target_pct": 0.3}
        self.assertEqual(
            decide(
                has_previous_day=False,
                long_open=False,
                entry_price=None,
                close=100.0,
                **common,
            ),
            "hold",
        )
        self.assertEqual(
            decide(
                has_previous_day=True,
                long_open=False,
                entry_price=None,
                close=100.0,
                **common,
            ),
            "enter",
        )
        self.assertEqual(
            decide(
                has_previous_day=True,
                long_open=True,
                entry_price=100.0,
                close=100.29,
                **common,
            ),
            "hold",
        )
        self.assertEqual(
            decide(
                has_previous_day=True,
                long_open=True,
                entry_price=100.0,
                close=100.3,
                **common,
            ),
            "replace",
        )

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DynamicPositionManagementDailyTradingStrategyConfig.parse(
            json.dumps(strategy_values),
        )
        DynamicPositionManagementDailyTradingStrategy(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.profit_target_pct, 0.0)
        self.assertEqual(config.leverage * config.order_fraction, 1.9)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "dynamic_position_management_daily_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DynamicPositionManagementDailyTradingStrategy)
        self.assertIs(descriptor.config_cls, DynamicPositionManagementDailyTradingStrategyConfig)


PACKAGE = Path(__file__).resolve().parents[1]


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _sizing_strategy(**overrides):
    cfg = {**_preset(), **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(_sizing_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DynamicPositionManagementDailyTradingStrategy._qty(strategy, 100.0, **kwargs)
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
    assert float(quantity) == pytest.approx(
        c.initial_capital * leverage * c.order_fraction / 200.0, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-position-management-daily-trading-strategy"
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
             and n.attr in {"balance_total", "balance_free", "account_for_venue"}]
    assert reads == []


def test_manifest_declarations_match_preset():
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    preset = _preset()
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    assert profile["maximum_supported_leverage"] >= preset["leverage"]
    backtest = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]
    for venue in backtest["venues"].values():
        assert venue["starting_balance"] == preset["initial_capital"]
        assert venue["default_leverage"] == preset["leverage"]
    assert preset["order_fraction"] <= preset["max_total_exposure_fraction"] <= 1.0


def _px(value: float):
    return SimpleNamespace(as_double=lambda: value)


class _Harness:
    """Patch portfolio/cache/order hooks on a real strategy instance."""

    def __init__(self, strategy, *, side: str = "flat", avg: float = 100.0, pending: bool = False):
        self.strategy = strategy
        self.state = {"side": side, "pending": pending, "avg": avg}
        self.calls = []
        state = self.state
        self.portfolio = SimpleNamespace(
            is_net_long=lambda ident: state["side"] == "long",
            is_net_short=lambda ident: state["side"] == "short",
            is_flat=lambda ident: state["side"] == "flat",
        )
        self.cache = SimpleNamespace(
            positions_open=lambda **kw: ([SimpleNamespace(
                avg_px_open=state["avg"], quantity=_px(1.0),
                side=SimpleNamespace(name="LONG" if state["side"] == "long" else "SHORT"),
            )] if state["side"] != "flat" else []),
            orders_open=lambda **kw: [object()] if state["pending"] else [],
            orders_inflight=lambda **kw: [],
            instrument=lambda ident: strategy.instrument,
        )

    def __enter__(self):
        cls = type(self.strategy)
        self._patches = [
            patch.object(cls, "portfolio", property(lambda s: self.portfolio)),
            patch.object(cls, "cache", property(lambda s: self.cache)),
            patch.object(self.strategy, "cancel_all_orders", lambda *a, **k: self.calls.append("cancel")),
            patch.object(self.strategy, "close_all_positions",
                         lambda ident, reduce_only=False, **k: self.calls.append(("close", reduce_only))),
            patch.object(self.strategy, "submit_order", lambda order, *a, **k: self.calls.append(("submit", order))),
        ]
        for item in self._patches:
            item.start()
        return self

    def __exit__(self, *exc):
        for item in reversed(self._patches):
            item.stop()


INSTRUMENT = InstrumentId.from_str("HYPEUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
TS_2026 = 1_780_000_000_000_000_000


def _live(**kw):
    strategy = DynamicPositionManagementDailyTradingStrategy(
        DynamicPositionManagementDailyTradingStrategyConfig(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE),
    )
    strategy.instrument = object()
    strategy._enter_long = Mock(return_value=True)
    return strategy, _Harness(strategy, **kw)


def _daily_bar(*, low: float = 99.0, close: float = 100.0):
    return SimpleNamespace(bar_type=BAR_TYPE, low=_px(low), high=_px(close + 1.0),
                           close=_px(close), ts_event=TS_2026)


def test_stop_hit_uses_actual_average_fill_and_fails_closed():
    assert not stop_hit(100.0, 90.01, 10.0)
    assert stop_hit(100.0, 90.0, 10.0)
    assert stop_hit(None, 100.0, 10.0)


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, harness = _live(side="long")
    strategy._has_previous_day = True
    strategy._long_open = True
    strategy._entry_price_long = 100.0
    with harness:
        strategy.on_bar(_daily_bar(low=89.0))
        assert harness.calls == ["cancel", ("close", True)] and strategy._exit_pending
        assert not strategy._long_open
        strategy.on_bar(_daily_bar(low=99.0))
        assert harness.calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
        harness.state["side"] = "flat"
        strategy.on_bar(_daily_bar(low=99.0))
        assert not strategy._exit_pending
    strategy._enter_long.assert_not_called()


def test_stop_latch_waits_for_pending_orders_when_flat():
    strategy, harness = _live(side="flat", pending=True)
    strategy._exit_pending = True
    with harness:
        strategy.on_bar(_daily_bar())
    assert harness.calls == ["cancel"] and strategy._exit_pending
    strategy._enter_long.assert_not_called()


def test_profit_replacement_closes_first_and_reopens_only_when_flat():
    strategy, harness = _live(side="long", avg=100.0)
    strategy._has_previous_day = True
    strategy._long_open = True
    strategy._entry_price_long = 100.0
    with harness:
        strategy.on_bar(_daily_bar(low=100.0, close=101.0))  # profit target reached
        assert harness.calls == [("close", True)]
        strategy._enter_long.assert_not_called()
        event = SimpleNamespace(instrument_id=INSTRUMENT)
        harness.state["side"] = "flat"
        strategy.on_position_closed(event)
    strategy._enter_long.assert_called_once_with(101.0)
    assert strategy._long_open and strategy._entry_price_long == 101.0


def test_invalid_config_rejected():
    base = {"instrument_id": INSTRUMENT, "bar_type": BAR_TYPE}
    with pytest.raises(ValueError, match="exposure envelope"):
        DynamicPositionManagementDailyTradingStrategy(
            DynamicPositionManagementDailyTradingStrategyConfig(
                **base, order_fraction=0.5, max_total_exposure_fraction=0.4))
    with pytest.raises(ValueError, match="max_total_exposure_fraction"):
        DynamicPositionManagementDailyTradingStrategy(
            DynamicPositionManagementDailyTradingStrategyConfig(
                **base, max_total_exposure_fraction=1.5))
    with pytest.raises(ValueError, match="stop_loss_pct"):
        DynamicPositionManagementDailyTradingStrategy(
            DynamicPositionManagementDailyTradingStrategyConfig(**base, stop_loss_pct=0.01))


if __name__ == "__main__":
    unittest.main()
