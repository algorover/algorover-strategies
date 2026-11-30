import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_tracking_mean_reversion_strategy import (
    MomentumTrackingMeanReversionStrategy,
    MomentumTrackingMeanReversionStrategyConfig,
)
from strategies.momentum_tracking_mean_reversion_strategy.strategy import (
    _SourceSignalState,
    _exit_reason,
)


class PackageTests(unittest.TestCase):
    def test_fmz_default_signals(self) -> None:
        signals = _SourceSignalState(
            rsi_period=2,
            rsi_oversold=12.0,
            stoch_period=12,
            stoch_oversold=10.0,
            sell_fast_period=10,
            sell_slow_period=20,
        )
        result = (False, False)
        for close in range(120, 99, -1):
            result = signals.update(close + 0.5, close - 0.5, float(close))
        self.assertEqual(result, (True, False))

    def test_sell_signal_is_a_rising_edge(self) -> None:
        signals = _SourceSignalState(
            rsi_period=2,
            rsi_oversold=12.0,
            stoch_period=12,
            stoch_oversold=10.0,
            sell_fast_period=3,
            sell_slow_period=5,
        )
        edges = []
        for close in [10, 11, 12, 13, 14, 9, 8, 7, 6]:
            _, edge = signals.update(close + 0.5, close - 0.5, float(close))
            edges.append(edge)
        self.assertEqual(sum(edges), 1)
        self.assertTrue(edges[6])

    def test_take_profit_and_stop_loss_match_source_defaults(self) -> None:
        take_profit = _exit_reason(
            entry_price=100.0,
            highest_price=100.0,
            high=101.0,
            low=100.5,
            take_profit_pct=1.0,
            trailing_profit_pct=0.0,
            stop_loss_pct=2.0,
        )
        stop_loss = _exit_reason(
            entry_price=100.0,
            highest_price=100.0,
            high=100.2,
            low=98.0,
            take_profit_pct=1.0,
            trailing_profit_pct=0.0,
            stop_loss_pct=2.0,
        )
        self.assertEqual(take_profit, "take_profit")
        self.assertEqual(stop_loss, "stop_loss")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = MomentumTrackingMeanReversionStrategyConfig(**strategy_values)
        strategy = MomentumTrackingMeanReversionStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.sell_fast_period, config.sell_slow_period)
        self.assertIsInstance(strategy, MomentumTrackingMeanReversionStrategy)

    def test_local_discovery(self) -> None:
        descriptor = resolve_strategy(
            "momentum_tracking_mean_reversion_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, MomentumTrackingMeanReversionStrategy)
        self.assertIs(descriptor.config_cls, MomentumTrackingMeanReversionStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.momentum_tracking_mean_reversion_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MomentumTrackingMeanReversionStrategy
CONFIG_CLS = strategy_module.MomentumTrackingMeanReversionStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "momentum-tracking-mean-reversion-strategy"
LEGACY_NOTIONAL = 0.00075065
INVALID = [{"order_fraction": 0.001}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct"]

# --- Strategy Refactor V3 contract -------------------------------------------------
# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds




# --- Protective exit / latch behaviour (stubbed engine) ------------------------------

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])


def _bar(high, low, close):
    num = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(bar_type=BAR, high=num(high), low=num(low), close=num(close))


def _stub(*, long=False, pending=False, signal=(False, False), avg_px_open=100.0,
          open_positions=None, highest=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    st = {"positions": positions if open_positions is None else open_positions, "long": long}
    cfg = _preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE",
                               take_profit_pct=cfg["take_profit_pct"],
                               trailing_profit_pct=cfg["trailing_profit_pct"],
                               stop_loss_pct=cfg["stop_loss_pct"]),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _update_signals=lambda bar: signal, _highest_price=highest,
        _exit_pending=False, _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=lambda bar: calls.append(("enter", bar.close.as_double())),
    )
    for name in ("_latch_exit", "_avg_entry"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def test_buy_enters_only_when_flat_without_pending():
    stub, calls, _ = _stub(signal=(True, False))
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    stub, calls, _ = _stub(long=True, signal=(True, False), highest=100.0)
    Strategy.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert not calls
    stub, calls, _ = _stub(pending=True, signal=(True, False))
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert not calls


def test_stop_loss_from_actual_average_entry_exits_and_latches():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0, highest=200.0)
    Strategy.on_bar(stub, _bar(200.5, 196.01, 197.0))
    assert not calls
    stub, calls, _ = _stub(long=True, avg_px_open=200.0, highest=200.0, signal=(True, False))
    Strategy.on_bar(stub, _bar(200.5, 196.0, 197.0))  # exact 2 percent boundary
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_restart_levels_rebuilt_from_average_entry_without_strategy_state():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0, highest=None)
    Strategy.on_bar(stub, _bar(200.5, 196.5, 197.0))
    assert not calls and stub._highest_price == 200.5
    stub, calls, _ = _stub(long=True, avg_px_open=200.0, highest=None)
    Strategy.on_bar(stub, _bar(202.0, 199.0, 201.5))  # 1 percent take profit from avg
    assert calls == [("cancel",), ("close", True)]


def test_ema_sell_edge_exits_reduce_only():
    stub, calls, _ = _stub(long=True, highest=100.0, signal=(False, True))
    Strategy.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _stub(long=True, open_positions=[], signal=(True, False))
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _stub(pending=True, signal=(True, False))
    stub._exit_pending = True
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)
