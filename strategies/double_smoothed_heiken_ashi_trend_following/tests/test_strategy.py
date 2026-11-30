from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy
from strategies.double_smoothed_heiken_ashi_trend_following import __all__
from strategies.double_smoothed_heiken_ashi_trend_following.strategy import (
    DoubleSmoothedHeikenAshiSignal,
)
from strategies.double_smoothed_heiken_ashi_trend_following.strategy import (
    DoubleSmoothedHeikenAshiTrendFollowing,
)
from strategies.double_smoothed_heiken_ashi_trend_following.strategy import (
    DoubleSmoothedHeikenAshiTrendFollowingConfig,
)
from strategies.double_smoothed_heiken_ashi_trend_following.strategy import PineEma


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


class DoubleSmoothedHeikenAshiTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DoubleSmoothedHeikenAshiTrendFollowingConfig(
            instrument_id=INSTRUMENT,
            bar_type=BAR_TYPE,
            ema_length=10,
            smoothing_length=10,
            warmup_days=1,
        )
        strategy = DoubleSmoothedHeikenAshiTrendFollowing(config)
        self.assertEqual(config.ema_length, 10)
        self.assertEqual(config.smoothing_length, 10)
        self.assertIsInstance(strategy, Strategy)

    def test_pine_ema_uses_sma_seed_then_recursive_updates(self) -> None:
        ema = PineEma(3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_signal_preserves_long_only_color_transitions(self) -> None:
        signal = DoubleSmoothedHeikenAshiSignal(ema_length=1, smoothing_length=1)
        bars = [
            (10.0, 10.0, 10.0, 10.0),
            (9.0, 9.0, 9.0, 9.0),
            (12.0, 12.0, 12.0, 12.0),
            (8.0, 8.0, 8.0, 8.0),
        ]
        actions = [signal.update(*bar) for bar in bars]
        self.assertEqual(actions, [None, "exit_long", "enter_long", "exit_long"])

    def test_warmup_must_cover_both_ema_stages(self) -> None:
        with self.assertRaises(ValueError):
            DoubleSmoothedHeikenAshiTrendFollowing(
                DoubleSmoothedHeikenAshiTrendFollowingConfig(
                    instrument_id=INSTRUMENT,
                    bar_type=BAR_TYPE,
                    ema_length=20,
                    smoothing_length=20,
                    warmup_days=1,
                ),
            )

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(
            strategy_values["instrument_id"],
        )
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = DoubleSmoothedHeikenAshiTrendFollowingConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, InstrumentId.from_str(market["instrument_id"]))
        self.assertEqual(config.bar_type, BarType.from_str(market["bar_type"]))
        self.assertGreaterEqual(config.warmup_days, 1)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "DoubleSmoothedHeikenAshiTrendFollowing",
                "DoubleSmoothedHeikenAshiTrendFollowingConfig",
            ],
        )
        self.assertTrue(issubclass(DoubleSmoothedHeikenAshiTrendFollowingConfig, StrategyConfig))
        self.assertTrue(issubclass(DoubleSmoothedHeikenAshiTrendFollowing, Strategy))

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "double_smoothed_heiken_ashi_trend_following",
            strategies_root=PACKAGE_ROOT.parent,
        )
        self.assertIs(resolved.strategy_cls, DoubleSmoothedHeikenAshiTrendFollowing)
        self.assertIs(resolved.config_cls, DoubleSmoothedHeikenAshiTrendFollowingConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.double_smoothed_heiken_ashi_trend_following import strategy as strategy_module  # noqa: E402

STRATEGY = DoubleSmoothedHeikenAshiTrendFollowing
SIZING = "_quantity"
SLUG = "double-smoothed-heiken-ashi-trend-following"
IID = "HYPEUSDT-PERP.BINANCE"


def _preset() -> dict:
    return json.loads((PACKAGE_ROOT / "configs/default.json").read_text())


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
        result = getattr(STRATEGY, SIZING)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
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
    tree = ast.parse((PACKAGE_ROOT / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _bar_stub(*, long=False, pending=False, action=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=IID, bar_type=BAR_TYPE, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False,
        _update_signal=lambda bar: action,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", OrderSide.BUY, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(STRATEGY, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR_TYPE, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_signal_entry_and_exit_paths_preserved():
    stub, calls, _ = _bar_stub(action="enter_long")
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _bar_stub(long=True, action="exit_long")
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", IID, True)]
    stub, calls, _ = _bar_stub(long=True, action="enter_long")
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_stop_loss_cancels_and_closes_reduce_only_without_entry():
    stub, calls, _ = _bar_stub(long=True, action="enter_long", avg_px_open=100.0)
    STRATEGY.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    STRATEGY.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", IID), ("close", IID, True)]
    assert stub._exit_pending is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", IID, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, action="enter_long")
    stub._exit_pending = True
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    STRATEGY.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DoubleSmoothedHeikenAshiTrendFollowingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY(_config())
    manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in [preset["backtest"]["venues"]["BINANCE"],
                  *[v for variant in preset["backtest"]["venue_variants"].values()
                    for v in variant["venues"].values()]]:
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1.0 HYPE at the 2026-05-22..08-20 median daily close 61.133.
    assert strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction \
        == pytest.approx(61.133, rel=0.01)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
