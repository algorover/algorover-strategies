from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dual_moving_average_triple_exponential_indicator_trading_strategy.strategy import (
    DualMovingAverageTripleExponentialIndicatorTradingStrategy,
)
from strategies.dual_moving_average_triple_exponential_indicator_trading_strategy.strategy import (
    DualMovingAverageTripleExponentialIndicatorTradingStrategyConfig,
)
from strategies.dual_moving_average_triple_exponential_indicator_trading_strategy import (
    strategy as strategy_module,
)

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
CLS = DualMovingAverageTripleExponentialIndicatorTradingStrategy
CONFIG_CLS = DualMovingAverageTripleExponentialIndicatorTradingStrategyConfig
SLUG = "dual-moving-average-triple-exponential-indicator-trading-strategy"


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DualMovingAverageTripleExponentialIndicatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"
            ),
        )
        self.strategy = DualMovingAverageTripleExponentialIndicatorTradingStrategy(
            self.config
        )

    def test_source_defaults_from_explicit_config(self) -> None:
        self.assertEqual(self.config.smooth_k, 6)
        self.assertEqual(self.config.smooth_d, 6)
        self.assertEqual(self.config.rsi_period, 28)
        self.assertEqual(self.config.stoch_period, 28)
        self.assertEqual(self.config.ema_fast_period, 50)
        self.assertEqual(self.config.ema_mid_period, 100)
        self.assertEqual(self.config.ema_slow_period, 200)
        self.assertEqual(self.config.oversold_level, 23.0)
        self.assertEqual(self.config.overbought_level, 77.0)
        self.assertEqual(self.config.order_fraction, 0.1)

    def test_long_entry_preserves_source_direction_and_filters(self) -> None:
        events = self.strategy._signal_events(
            low=115.0,
            high=118.0,
            previous_emas=(110.0, 105.0, 100.0),
            current_emas=(111.0, 106.0, 101.0),
            previous_k=15.0,
            previous_d=16.0,
            current_k=20.0,
            current_d=18.0,
        )
        self.assertEqual(events, (1, False, False))

    def test_short_entry_preserves_source_direction_and_filters(self) -> None:
        events = self.strategy._signal_events(
            low=82.0,
            high=85.0,
            previous_emas=(90.0, 95.0, 100.0),
            current_emas=(89.0, 94.0, 99.0),
            previous_k=85.0,
            previous_d=84.0,
            current_k=80.0,
            current_d=82.0,
        )
        self.assertEqual(events, (-1, False, False))

    def test_source_exit_events_include_stochastic_and_ema_crosses(self) -> None:
        stochastic_exit = self.strategy._signal_events(
            low=99.0,
            high=101.0,
            previous_emas=(105.0, 100.0, 90.0),
            current_emas=(104.0, 101.0, 91.0),
            previous_k=70.0,
            previous_d=69.0,
            current_k=65.0,
            current_d=67.0,
        )
        ema_exit = self.strategy._signal_events(
            low=99.0,
            high=101.0,
            previous_emas=(101.0, 100.0, 90.0),
            current_emas=(99.0, 100.0, 91.0),
            previous_k=50.0,
            previous_d=50.0,
            current_k=50.0,
            current_d=50.0,
        )
        self.assertEqual(stochastic_exit, (0, True, False))
        self.assertEqual(ema_exit, (0, True, False))

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DualMovingAverageTripleExponentialIndicatorTradingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.oversold_level, config.overbought_level)
        self.assertLess(config.ema_fast_period, config.ema_mid_period)
        self.assertLess(config.ema_mid_period, config.ema_slow_period)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "dual_moving_average_triple_exponential_indicator_trading_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(
            descriptor.strategy_cls,
            DualMovingAverageTripleExponentialIndicatorTradingStrategy,
        )
        self.assertIs(
            descriptor.config_cls,
            DualMovingAverageTripleExponentialIndicatorTradingStrategyConfig,
        )




# --- Strategy Refactor V3 contract -------------------------------------------------


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(expected, abs=0.01)
    assert two == pytest.approx(2 * expected, abs=0.01)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_risk_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_opposite_entry_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _stub(short=True)
    CLS._apply_events(stub, 1, False, False, 101.0)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still exposed
    stub._deferred_entry = (OrderSide.BUY, 101.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_deferred_entry_not_opened_with_pending_orders():
    stub, calls, state = _stub(short=True)
    CLS._apply_events(stub, 1, False, False, 101.0)
    state["positions"] = []
    stub._has_pending = lambda: True
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_long_loss_stop_boundary_and_latch():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    assert CLS._risk_exit(stub, 101.0, 95.01) is False and calls == []
    assert CLS._risk_exit(stub, 101.0, 95.0) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_loss_stop_uses_actual_average_entry():
    stub, calls, _ = _stub(short=True, avg_px_open=100.0)
    assert CLS._risk_exit(stub, 104.99, 99.0) is False
    assert CLS._risk_exit(stub, 105.0, 99.0) is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    assert CLS._risk_exit(stub, 101.0, 99.0) is True
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True)
    stub._exit_pending = True
    assert CLS._risk_exit(stub, 101.0, 99.0) is True
    stub._has_pending = lambda: False
    assert CLS._risk_exit(stub, 101.0, 99.0) is False
    assert stub._exit_pending is False


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.1},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"oversold_level": 80.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
