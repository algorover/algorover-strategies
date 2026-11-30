import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.dynamic_moving_average_retracement_martin import (
    DynamicMovingAverageRetracementMartin,
    DynamicMovingAverageRetracementMartinConfig,
)
from strategies.dynamic_moving_average_retracement_martin.strategy import (
    action_for_state,
    sma_state,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicMovingAverageRetracementMartinConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            fast_period=3,
            slow_period=8,
            take_profit_factor=1.03,
            stop_loss_factor=0.95,
            trading_mode="Long",
            max_entries=5,
            stop_loss_pct=10.0,
            warmup_days=10,
        )
        strategy = DynamicMovingAverageRetracementMartin(config)
        self.assertEqual(strategy.config.trading_mode, "Long")
        self.assertEqual(strategy.config.max_entries, 5)

    def test_sma_state_uses_source_periods(self):
        rising = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        falling = list(reversed(rising))
        self.assertEqual(sma_state(rising, 3, 8), 1)
        self.assertEqual(sma_state(falling, 3, 8), -1)
        self.assertEqual(sma_state(rising[:7], 3, 8), 0)

    def test_position_lifecycle_matches_reset_threshold_behavior(self):
        self.assertEqual(action_for_state(0, 1, "Long"), "enter_long")
        self.assertEqual(action_for_state(1, 1, "Long"), "add_long")
        self.assertEqual(action_for_state(1, 0, "Long"), "add_long")
        self.assertEqual(action_for_state(1, -1, "Long"), "close")
        self.assertEqual(action_for_state(0, -1, "Long"), "hold")
        self.assertEqual(action_for_state(0, -1, "Short"), "enter_short")
        self.assertEqual(action_for_state(-1, 1, "Short"), "close")

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DynamicMovingAverageRetracementMartinConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        self.assertLess(config.fast_period, config.slow_period)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            strategy_values["bar_type"],
        )

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dynamic_moving_average_retracement_martin",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DynamicMovingAverageRetracementMartin)
        self.assertIs(descriptor.config_cls, DynamicMovingAverageRetracementMartinConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_moving_average_retracement_martin import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
Strategy = DynamicMovingAverageRetracementMartin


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
        result = Strategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(max_equivalent_leverage=5.0)
    one = _size(stub)
    event = _event(capsys)
    stub.config.leverage = 3.0
    three = _size(stub)
    _event(capsys)
    assert one == pytest.approx(100000.0 * 0.01860175 / (100.0 * 2.0), abs=0.01)
    assert three == pytest.approx(3 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-moving-average-retracement-martin"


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


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    # Envelope exactly at the static invariant: max_entries legs fit, one more does not.
    legs = 5
    stub = _sizing_stub(max_total_exposure_fraction=0.01860175 * legs + 1e-9)
    # Use an explicit leverage cap for this ladder-boundary scenario.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = stub.config.initial_capital * stub.config.order_fraction
    assert _size(stub, gross=leg * (legs - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * (legs - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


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


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
              entry_count=0, closes=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)):
    from collections import deque
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=10.0,
                               fast_period=3, slow_period=10, trading_mode="Long", max_entries=5),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _closes=deque(closes, maxlen=10), _entry_count=entry_count, _exit_pending=False,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    stub._submit_entry = lambda side, price: calls.append(("enter", side, price))
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def test_rising_state_adds_until_max_entries_then_stops():
    stub, calls, _ = _bar_stub(long=True, entry_count=4, avg_px_open=9.0)
    Strategy.on_bar(stub, _market_bar(10.5, 9.5, 10.0))
    assert calls == [("enter", OrderSide.BUY, 10.0)]
    stub2, calls2, _ = _bar_stub(long=True, entry_count=5, avg_px_open=9.0)
    Strategy.on_bar(stub2, _market_bar(10.5, 9.5, 10.0))
    assert calls2 == []


def test_stop_loss_closes_reduce_only_from_actual_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=11.0, entry_count=2)
    Strategy.on_bar(stub, _market_bar(10.5, 9.91, 10.0))
    assert calls == [("enter", OrderSide.BUY, 10.0)]
    stub2, calls2, _ = _bar_stub(long=True, avg_px_open=11.0, entry_count=2)
    Strategy.on_bar(stub2, _market_bar(10.5, 9.9, 10.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub2._exit_pending is True


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=10.0)
    assert Strategy._stop_hit(stub, 10.99, 9.0, is_long=False) is False
    assert Strategy._stop_hit(stub, 11.0, 9.0, is_long=False) is True


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(10.5, 9.5, 10.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending_and_resets_legs():
    stub, calls, state = _bar_stub(pending=True, entry_count=3)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(10.5, 9.5, 10.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Strategy.on_bar(stub, _market_bar(10.5, 9.5, 10.0))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 10.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicMovingAverageRetracementMartinConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.03},
    {"max_entries": 7},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"fast_period": 20},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    cfg = strategy.config
    assert cfg.initial_capital == venue["starting_balance"]
    assert cfg.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= cfg.leverage
    # 1 ETH per leg at the 1860.175 USDT median daily close of the benchmark window.
    assert cfg.initial_capital * cfg.leverage * cfg.order_fraction == pytest.approx(1860.175)
    assert cfg.order_fraction * cfg.max_entries <= cfg.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
