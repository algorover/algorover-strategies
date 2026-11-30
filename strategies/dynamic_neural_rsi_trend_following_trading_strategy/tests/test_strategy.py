import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_neural_rsi_trend_following_trading_strategy import (
    DynamicNeuralRsiTrendFollowingStrategy,
)
from strategies.dynamic_neural_rsi_trend_following_trading_strategy import (
    DynamicNeuralRsiTrendFollowingStrategyConfig,
)


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DynamicNeuralRsiTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            sma_length=200,
            rsi_length=14,
            rsi_threshold=40.0,
            trail_stop_percent=5.0,
            waiting_period_days=10,
        )
        strategy = DynamicNeuralRsiTrendFollowingStrategy(config)
        self.assertEqual(strategy.config.sma_length, 200)
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.rsi_threshold, 40.0)
        self.assertEqual(strategy.config.trail_stop_percent, 5.0)
        self.assertEqual(strategy.config.waiting_period_days, 10)

    def test_source_signal_boundaries_are_strict(self) -> None:
        signal = DynamicNeuralRsiTrendFollowingStrategy.entry_signal
        self.assertTrue(
            signal(close=101.0, sma_value=100.0, rsi_value=39.0, rsi_threshold=40.0, can_enter=True),
        )
        self.assertFalse(
            signal(close=100.0, sma_value=100.0, rsi_value=39.0, rsi_threshold=40.0, can_enter=True),
        )
        self.assertFalse(
            signal(close=101.0, sma_value=100.0, rsi_value=40.0, rsi_threshold=40.0, can_enter=True),
        )

    def test_trailing_stop_ratchets_and_exit_is_strict(self) -> None:
        strategy_type = DynamicNeuralRsiTrendFollowingStrategy
        self.assertEqual(strategy_type.next_trail_stop(current_stop=None, candidate_stop=95.0), 95.0)
        self.assertEqual(strategy_type.next_trail_stop(current_stop=95.0, candidate_stop=93.0), 95.0)
        self.assertFalse(strategy_type.exit_signal(close=95.0, sma_value=90.0, trail_stop=95.0))
        self.assertTrue(strategy_type.exit_signal(close=94.9, sma_value=90.0, trail_stop=95.0))
        self.assertTrue(strategy_type.exit_signal(close=89.9, sma_value=90.0, trail_stop=80.0))

    def test_waiting_period_requires_more_than_ten_days(self) -> None:
        config = DynamicNeuralRsiTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            waiting_period_days=10,
        )
        strategy = DynamicNeuralRsiTrendFollowingStrategy(config)
        day_ns = 24 * 60 * 60 * 1_000_000_000
        strategy._last_exit_ns = 1_000
        self.assertFalse(strategy._can_enter(1_000 + 10 * day_ns))
        self.assertTrue(strategy._can_enter(1_000 + 10 * day_ns + 1))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DynamicNeuralRsiTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24 * 4, config.sma_length)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402

from strategies.dynamic_neural_rsi_trend_following_trading_strategy import (  # noqa: E402
    strategy as strategy_module,
)

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = DynamicNeuralRsiTrendFollowingStrategy
CONFIG_CLS = DynamicNeuralRsiTrendFollowingStrategyConfig
SIZE_METHOD = "_quantity"
SLUG = "dynamic-neural-rsi-trend-following-trading-strategy"
LEGACY_NOTIONAL = 1.0
STOP_PARAM = "trail_stop_percent"
INVALID = [
    {"order_fraction": 1.0, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"trail_stop_percent": 0.05},
    {"trail_stop_percent": 100.0},
]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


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
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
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
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions[STOP_PARAM]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


SIGNAL_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


def _bar(close, ts=10**18):
    return SimpleNamespace(bar_type=SIGNAL_BAR, ts_event=ts,
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, actually_long=False, is_long=None, pending=False, sma=100.0, rsi=30.0, trail=None):
    calls = []
    state = {"long": actually_long, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(), _exit_pending=False,
        _is_long=actually_long if is_long is None else is_long, _last_exit_ns=None,
        _trail_stop_price=trail,
        config=SimpleNamespace(instrument_id=INSTRUMENT, rsi_threshold=40.0, trail_stop_percent=5.0,
                               waiting_period_days=10),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"]),
        _sma=SimpleNamespace(value=sma), _rsi=SimpleNamespace(value=rsi),
        _update_indicators=lambda close: None, _indicators_ready=lambda: True,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)) or True,
    )
    for name in ("_latch_exit", "_can_enter", "entry_signal", "exit_signal", "next_trail_stop"):
        setattr(stub, name, getattr(Strategy, name) if name in {"entry_signal", "exit_signal",
                "next_trail_stop"} else MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_flat_signal_enters_through_sizing_path_and_same_side_does_not_add():
    stub, calls, state = _bar_stub()
    Strategy.on_bar(stub, _bar(101.0))
    assert calls == [("enter", 101.0)] and stub._is_long is True
    state["long"] = True
    Strategy.on_bar(stub, _bar(102.0))
    assert calls == [("enter", 101.0)]


def test_trailing_stop_is_loss_exit_with_reduce_only_close_and_latch():
    stub, calls, state = _bar_stub(actually_long=True, sma=50.0, rsi=60.0, trail=95.0)
    Strategy.on_bar(stub, _bar(95.0))
    assert calls == []
    Strategy.on_bar(stub, _bar(94.9))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._is_long is False


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(actually_long=True, rsi=30.0)
    stub._exit_pending = True
    Strategy.on_bar(stub, _bar(101.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    state["long"] = False
    state["pending"] = True
    Strategy.on_bar(stub, _bar(101.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._is_long = False
    Strategy.on_bar(stub, _bar(101.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 101.0)


def test_actual_long_without_internal_state_is_trailed():
    stub, calls, _ = _bar_stub(actually_long=True, is_long=False, sma=50.0, rsi=60.0)
    Strategy.on_bar(stub, _bar(100.0))
    assert stub._is_long is True and stub._trail_stop_price == pytest.approx(95.0)
    assert calls == []


def test_discovery_resolves_package():
    descriptor = resolve_strategy(
        "dynamic_neural_rsi_trend_following_trading_strategy",
        strategies_root=Path(__file__).resolve().parents[2],
    )
    assert descriptor.strategy_cls is DynamicNeuralRsiTrendFollowingStrategy


if __name__ == "__main__":
    unittest.main()
