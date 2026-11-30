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

from strategies.dual_ema_range_filter_trail import (
    DualEmaRangeFilterTrail,
    DualEmaRangeFilterTrailConfig,
)
from strategies.dual_ema_range_filter_trail import strategy as module

BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")
PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "dual-ema-range-filter-trail"
CLS = DualEmaRangeFilterTrail
SIZER = "_qty"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _config_from_preset(**overrides) -> DualEmaRangeFilterTrailConfig:
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return DualEmaRangeFilterTrailConfig(**values)


def _bar(close: float, i: int) -> Bar:
    ts = 1_700_000_000_000_000_000 + i * 900_000_000_000
    px = Price.from_str(f"{close:.2f}")
    drift = 5.0 + (i % 7)
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - drift:.2f}"),
        high=Price.from_str(f"{close + drift:.2f}"),
        low=Price.from_str(f"{close - drift * 2:.2f}"),
        close=px,
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DualEmaRangeFilterTrailConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(config.fast_ema_period, 50)
        self.assertEqual(config.order_fraction, 0.30)

    def test_advance_smoke(self):
        strategy = DualEmaRangeFilterTrail(
            DualEmaRangeFilterTrailConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                warmup_days=30,
            ),
        )
        price = 3000.0
        for i in range(260):
            price += (i % 5) - 2
            strategy._advance(_bar(price, i), trade=False)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset = _preset()
        config = _config_from_preset()
        CLS(config)
        market = preset["backtest"]["markets"][0]
        venue = preset["backtest"]["venues"][market["venue"]]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertNotIn("notional_fraction", preset["strategy"])
        self.assertEqual(config.initial_capital, venue["starting_balance"])
        self.assertEqual(config.leverage, venue["default_leverage"])
        # Old default: notional_fraction 0.30 x balance at 1x venue leverage.
        self.assertAlmostEqual(config.leverage * config.order_fraction, 0.3)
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
        result = getattr(CLS, SIZER)(strategy, price)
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


def _fake_bar(low=100.0, high=101.0, close=100.5, open_=100.0):
    return SimpleNamespace(
        bar_type="signal",
        open=SimpleNamespace(as_double=lambda: open_),
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _harness(*, side=None, open_orders=(), sized=3.0):
    calls = []
    state = SimpleNamespace(side=side, orders=list(open_orders))
    strategy = SimpleNamespace(
        config=SimpleNamespace(
            instrument_id="TEST", stop_loss_pct=1.0, trail_activation_pct=1.0, trail_offset_pct=1.0,
        ),
        id="strategy",
        signal_bar_type="signal",
        instrument=object(),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.side == "long",
            is_net_short=lambda ident: state.side == "short",
            is_flat=lambda ident: state.side is None,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: (
                [SimpleNamespace(avg_px_open=100.0)] if state.side else []
            ),
        ),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        _cond_ini=-1,
        _filt=None,
        _fdir=0.0,
        _ema_fast=SimpleNamespace(value=None),
        _ema_slow=SimpleNamespace(value=None),
        _entry_price=None,
        _stop_price=None,
        _trail_active=False,
        _extreme_since_entry=None,
        _exit_pending=False,
    )
    for name, value in vars(CLS).items():
        if isinstance(value, FunctionType):
            setattr(strategy, name, MethodType(value, strategy))
    strategy._advance = lambda bar, trade: True
    strategy._sizer = Mock(return_value=sized)
    setattr(strategy, SIZER, strategy._sizer)
    return strategy, calls, state


def _arm_buy_signal(strategy):
    strategy._filt = 99.0
    strategy._fdir = 1.0
    strategy._ema_fast.value = 100.0
    strategy._ema_slow.value = 95.0


def test_long_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, calls, state = _harness(side="long")
    strategy._arm_bracket(entry=100.0, is_long=True)
    strategy.on_bar(_fake_bar(low=98.9, high=100.5))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True
    calls.clear()
    strategy.on_bar(_fake_bar(low=100.0, high=102.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    state.side, state.orders = None, [object()]
    calls.clear()
    strategy.on_bar(_fake_bar())
    assert calls == [("cancel_all", "TEST")]
    assert strategy._exit_pending is True
    state.orders = []
    _arm_buy_signal(strategy)
    strategy.on_bar(_fake_bar(open_=99.5, close=101.0))
    assert strategy._exit_pending is False
    strategy._sizer.assert_not_called()


def test_short_stop_closes_reduce_only_and_latches():
    strategy, calls, _ = _harness(side="short")
    strategy._arm_bracket(entry=100.0, is_long=False)
    strategy.on_bar(_fake_bar(low=99.5, high=101.2))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert strategy._exit_pending is True


def test_flat_buy_signal_sizes_one_opening_and_arms_bracket():
    strategy, calls, _ = _harness()
    _arm_buy_signal(strategy)
    strategy.on_bar(_fake_bar(open_=99.5, close=101.0))
    strategy._sizer.assert_called_once_with(101.0)
    orders = [call[1] for call in calls if call[0] == "submit"]
    assert len(orders) == 1 and orders[0].order_side == OrderSide.BUY
    assert strategy._stop_price == pytest.approx(101.0 * 0.99)


def test_rejected_sizing_does_not_arm_bracket_and_pending_blocks_entry():
    strategy, calls, _ = _harness(sized=None)
    _arm_buy_signal(strategy)
    strategy.on_bar(_fake_bar(open_=99.5, close=101.0))
    assert calls == [] and strategy._entry_price is None
    strategy, calls, _ = _harness(open_orders=[object()])
    _arm_buy_signal(strategy)
    strategy.on_bar(_fake_bar(open_=99.5, close=101.0))
    strategy._sizer.assert_not_called()
    assert calls == []


def test_open_position_blocks_new_opening():
    strategy, calls, _ = _harness(side="short")
    strategy._arm_bracket(entry=100.0, is_long=False)
    _arm_buy_signal(strategy)
    strategy.on_bar(_fake_bar(open_=99.5, close=100.2, low=99.9, high=100.3))
    strategy._sizer.assert_not_called()
    assert calls == []


if __name__ == "__main__":
    unittest.main()
