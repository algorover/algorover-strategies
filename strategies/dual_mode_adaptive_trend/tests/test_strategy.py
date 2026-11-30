import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_mode_adaptive_trend import (
    DualModeAdaptiveTrendStrategy,
    DualModeAdaptiveTrendStrategyConfig,
)


PACKAGE_DIR = Path(__file__).resolve().parents[1]
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct(self):
        config = DualModeAdaptiveTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            fast_ema_period=3,
            slow_ema_period=8,
            trend_ema_period=55,
            atr_period=14,
            trade_interval_bars=72,
            stop_loss_atr=1.2,
            take_profit_atr=2.0,
            risk_pct=1.0,
            leverage=5.0,
            use_adaptive=True,
            adaptive_period=14,
            initial_capital=100000.0,
            order_fraction=0.5,
        )
        strategy = DualModeAdaptiveTrendStrategy(config)
        self.assertEqual(strategy.config.trade_interval_bars, 72)
        self.assertEqual(strategy.config.leverage, 5.0)

    def test_trending_mode_preserves_direction(self):
        long_signal = DualModeAdaptiveTrendStrategy._entry_signals(
            cross_up=True,
            cross_down=False,
            close=110.0,
            trend_ema=100.0,
            short_sma=105.0,
            long_sma=95.0,
            rsi=70.0,
            use_adaptive=True,
        )
        short_signal = DualModeAdaptiveTrendStrategy._entry_signals(
            cross_up=False,
            cross_down=True,
            close=90.0,
            trend_ema=100.0,
            short_sma=95.0,
            long_sma=105.0,
            rsi=30.0,
            use_adaptive=True,
        )
        self.assertEqual(long_signal, (True, False))
        self.assertEqual(short_signal, (False, True))

    def test_counter_trend_mode_preserves_direction(self):
        self.assertEqual(
            DualModeAdaptiveTrendStrategy._entry_signals(
                cross_up=True,
                cross_down=False,
                close=90.0,
                trend_ema=100.0,
                short_sma=100.0,
                long_sma=100.0,
                rsi=50.0,
                use_adaptive=True,
            ),
            (True, False),
        )
        self.assertEqual(
            DualModeAdaptiveTrendStrategy._entry_signals(
                cross_up=False,
                cross_down=True,
                close=110.0,
                trend_ema=100.0,
                short_sma=100.0,
                long_sma=100.0,
                rsi=50.0,
                use_adaptive=True,
            ),
            (False, True),
        )

    def test_default_preset_is_loadable_and_consistent(self):
        preset = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        strategy_data = preset["strategy"]
        config = DualModeAdaptiveTrendStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            **{
                key: value
                for key, value in strategy_data.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        DualModeAdaptiveTrendStrategy(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_data["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_data["bar_type"])
        self.assertTrue(strategy_data["bar_type"].startswith(f"{strategy_data['instrument_id']}-"))

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dual_mode_adaptive_trend", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualModeAdaptiveTrendStrategy)
        self.assertIs(descriptor.config_cls, DualModeAdaptiveTrendStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.dual_mode_adaptive_trend import strategy as strategy_module
from strategies.dual_mode_adaptive_trend.strategy import risk_size_multiplier

PACKAGE = PACKAGE_DIR
CLS = DualModeAdaptiveTrendStrategy


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, multiplier=None):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        if multiplier is None:
            result = CLS._quantity(stub, 100.0)
        else:
            result = CLS._quantity(stub, 100.0, multiplier)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


def test_risk_multiplier_scales_budget_and_is_capped(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    # Source risk 1% with a 4% stop distance -> 0.25 of the budget base -> multiplier 0.5.
    multiplier = risk_size_multiplier(risk_pct=1.0, stop_distance=4.0, price=100.0,
                                      order_fraction=cfg.order_fraction)
    assert multiplier == pytest.approx(0.25 / cfg.order_fraction)
    quantity = _size(stub, multiplier=multiplier)
    event = _event(capsys)
    expected = cfg.initial_capital * cfg.leverage * 0.25 / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    assert event["context"]["strategy_size_multiplier"] == pytest.approx(multiplier)
    # A tight stop cannot push the order past order_fraction; the capped maximum still fits.
    assert risk_size_multiplier(risk_pct=1.0, stop_distance=0.1, price=100.0,
                                order_fraction=cfg.order_fraction) == 1.0
    assert _size(stub, multiplier=1.0) is not None
    _event(capsys)
    assert risk_size_multiplier(risk_pct=1.0, stop_distance=0.0, price=100.0,
                                order_fraction=cfg.order_fraction) == 0.0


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
    return DualModeAdaptiveTrendStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_atr"]["constraints"]["exclusive_minimum"] == 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def test_bracket_exits_are_reduce_only_and_sized_from_entry():
    submitted, sized, calls = [], [], []

    def order(kind):
        def make(**kw):
            return SimpleNamespace(kind=kind, client_order_id=f"{kind}-{len(submitted)}", **kw)
        return make

    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_atr=1.2, take_profit_atr=2.0,
                               risk_pct=1.0, order_fraction=0.5),
        instrument=SimpleNamespace(make_price=lambda raw: round(raw, 4)),
        order_factory=SimpleNamespace(market=order("market"), stop_market=order("stop"),
                                      limit=order("limit")),
        _quantity=lambda price, multiplier: sized.append((price, multiplier)) or 3.0,
        _has_open_orders=lambda: True,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        submit_order=lambda o: submitted.append(o),
        _exit_order_ids=set(),
    )
    CLS._enter_with_bracket(stub, OrderSide.BUY, 100.0, 5.0)
    assert sized == [(100.0, pytest.approx(0.01 / 0.06 / 0.5))]
    assert calls == [("cancel", INSTRUMENT)]  # stale flat-state exits cancelled first
    entry, stop, target = submitted
    assert entry.kind == "market" and not getattr(entry, "reduce_only", False)
    assert stop.kind == "stop" and stop.reduce_only and stop.order_side == OrderSide.SELL
    assert target.kind == "limit" and target.reduce_only and target.order_side == OrderSide.SELL
    assert entry.quantity == stop.quantity == target.quantity == 3.0
    assert stop.trigger_price == pytest.approx(94.0) and target.price == pytest.approx(110.0)


def test_rejected_sizing_submits_nothing():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_atr=1.2, take_profit_atr=2.0,
                               risk_pct=1.0, order_fraction=0.5),
        _quantity=lambda price, multiplier: None,
        submit_order=lambda o: submitted.append(o),
    )
    CLS._enter_with_bracket(stub, OrderSide.SELL, 100.0, 5.0)
    assert submitted == []


def _bar_stub(*, flat=True, open_orders=False, pending=False, signal=(False, False, 5.0)):
    calls = []
    holder = {"flat": flat, "open": open_orders, "pending": pending, "signal": signal}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type="BAR", instrument=object(), _bar_index=10,
        _last_trade_bar_index=0, _exit_pending=False, _exit_order_ids=set(),
        config=SimpleNamespace(instrument_id=INSTRUMENT),
        _advance=lambda bar, trade: holder["signal"],
        portfolio=SimpleNamespace(is_flat=lambda i: holder["flat"]),
        _has_open_orders=lambda: holder["open"],
        _has_pending=lambda: holder["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_with_bracket=lambda side, close, atr: calls.append(("enter", side, close)),
    )
    for name in ("on_bar", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, holder


BAR = SimpleNamespace(bar_type="BAR", close=SimpleNamespace(as_double=lambda: 100.0))


def test_unprotected_position_latches_reduce_only_close_until_flat():
    stub, calls, holder = _bar_stub(flat=False, open_orders=False, signal=(True, False, 5.0))
    stub.on_bar(BAR)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    holder.update(flat=True, pending=True)
    stub.on_bar(BAR)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    holder["pending"] = False
    stub.on_bar(BAR)
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_protected_position_is_kept_and_not_added_to():
    stub, calls, _ = _bar_stub(flat=False, open_orders=True, signal=(False, True, 5.0))
    stub.on_bar(BAR)
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"risk_pct": 150.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))
