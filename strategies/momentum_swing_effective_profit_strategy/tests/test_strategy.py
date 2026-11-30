from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_swing_effective_profit_strategy.strategy import MomentumSignalState
from strategies.momentum_swing_effective_profit_strategy.strategy import MomentumSwingEffectiveProfitStrategy
from strategies.momentum_swing_effective_profit_strategy.strategy import MomentumSwingEffectiveProfitStrategyConfig
from strategies.momentum_swing_effective_profit_strategy.strategy import protective_exit


INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def source_default_config() -> MomentumSwingEffectiveProfitStrategyConfig:
    """Construct every representable numeric FMZ default explicitly."""
    return MomentumSwingEffectiveProfitStrategyConfig(
        instrument_id=INSTRUMENT,
        bar_type=BAR_TYPE,
        trend_sma_period=60,
        volume_lookback=60,
        fast_ema_period=5,
        ratio_sma_period=9,
        slope_sma_period=50,
        slope_lookback=4,
        exit_ema_period=10,
        wick_ratio_limit=1.03,
        high_momentum_ratio=1.06,
        close_momentum_ratio=1.05,
        stop_loss_multiplier=0.5,
        take_profit_multiplier=1.3,
    )


def compact_state() -> MomentumSignalState:
    """Build a short-period state for focused signal tests."""
    return MomentumSignalState(
        trend_sma_period=3,
        volume_lookback=2,
        fast_ema_period=2,
        ratio_sma_period=2,
        slope_sma_period=2,
        slope_lookback=1,
        exit_ema_period=2,
        wick_ratio_limit=1.03,
        high_momentum_ratio=1.06,
        close_momentum_ratio=1.05,
    )


class MomentumSwingEffectiveProfitStrategyTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = MomentumSwingEffectiveProfitStrategy(source_default_config())
        self.assertEqual(strategy.config.trend_sma_period, 60)
        self.assertEqual(strategy.config.volume_lookback, 60)
        self.assertEqual(strategy.config.fast_ema_period, 5)
        self.assertEqual(strategy.config.ratio_sma_period, 9)
        self.assertEqual(strategy.config.slope_sma_period, 50)
        self.assertEqual(strategy.config.slope_lookback, 4)
        self.assertEqual(strategy.config.exit_ema_period, 10)
        self.assertEqual(strategy.config.stop_loss_multiplier, 0.5)
        self.assertEqual(strategy.config.take_profit_multiplier, 1.3)

    def test_a1_branch_preserves_or_precedence_without_other_filters(self) -> None:
        state = compact_state()
        state.update(open_price=100.0, high=101.0, low=99.0, close=100.0, volume=10.0)
        state.update(open_price=100.0, high=102.0, low=99.0, close=101.0, volume=9.0)
        signal = state.update(open_price=104.0, high=108.0, low=103.0, close=107.0, volume=8.0)
        self.assertTrue(signal.a1)
        self.assertTrue(signal.buy)

    def test_volume_signal_requires_a_true_crossover_of_prior_window_high(self) -> None:
        state = compact_state()
        first = state.update(open_price=100.0, high=101.0, low=99.0, close=100.0, volume=5.0)
        second = state.update(open_price=100.0, high=101.0, low=99.0, close=100.0, volume=6.0)
        third = state.update(open_price=100.0, high=101.0, low=99.0, close=100.0, volume=7.0)
        fourth = state.update(open_price=100.0, high=101.0, low=99.0, close=100.0, volume=8.0)
        self.assertFalse(first.a3)
        self.assertFalse(second.a3)
        self.assertFalse(third.a3)
        self.assertFalse(fourth.a3)

        state = compact_state()
        for volume in (8.0, 10.0, 9.0):
            prior = state.update(
                open_price=100.0,
                high=101.0,
                low=99.0,
                close=100.0,
                volume=volume,
            )
        crossed = state.update(open_price=100.0, high=101.0, low=99.0, close=100.0, volume=11.0)
        self.assertFalse(prior.a3)
        self.assertTrue(crossed.a3)

    def test_sell_is_below_ema_not_a_crossunder(self) -> None:
        state = compact_state()
        first = state.update(open_price=100.0, high=101.0, low=98.0, close=99.0, volume=1.0)
        second = state.update(open_price=99.0, high=100.0, low=97.0, close=98.0, volume=1.0)
        self.assertFalse(first.sell)
        self.assertTrue(second.sell)

    def test_protective_levels_and_ambiguous_bar_path(self) -> None:
        self.assertEqual(
            protective_exit(
                open_price=100.0,
                high=120.0,
                low=49.0,
                entry_price=100.0,
                stop_loss_multiplier=0.5,
                take_profit_multiplier=1.3,
            ),
            "stop_loss",
        )
        self.assertEqual(
            protective_exit(
                open_price=125.0,
                high=131.0,
                low=49.0,
                entry_price=100.0,
                stop_loss_multiplier=0.5,
                take_profit_multiplier=1.3,
            ),
            "take_profit",
        )

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        values = payload["strategy"]
        config = MomentumSwingEffectiveProfitStrategyConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        MomentumSwingEffectiveProfitStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertGreaterEqual(config.warmup_days, config.volume_lookback + 2)
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertLess(config.stop_loss_multiplier, 1.0)
        self.assertGreater(config.take_profit_multiplier, 1.0)

    def test_discovery_resolves_exact_exported_classes(self) -> None:
        descriptor = resolve_strategy(
            "momentum_swing_effective_profit_strategy", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.config_cls, MomentumSwingEffectiveProfitStrategyConfig)
        self.assertIs(descriptor.strategy_cls, MomentumSwingEffectiveProfitStrategy)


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

from strategies.momentum_swing_effective_profit_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MomentumSwingEffectiveProfitStrategy
CONFIG_CLS = strategy_module.MomentumSwingEffectiveProfitStrategyConfig
SIZE_METHOD = "_qty"
SLUG = "momentum-swing-effective-profit-strategy"
LEGACY_NOTIONAL = 0.00061133
INVALID = [{"order_fraction": 0.001}, {"stop_loss_multiplier": 0.005}, {"stop_loss_multiplier": 1.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_multiplier"]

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
from strategies.momentum_swing_effective_profit_strategy.strategy import SignalSnapshot  # noqa: E402


def _snap(buy=False, sell=False):
    return SignalSnapshot(buy=buy, sell=sell, a1=False, a2=False, a3=False, xg=False,
                          weekly_slope=False, trend_sma=None, exit_ema=0.0)


def _bar(open_, high, low, close):
    num = lambda v: SimpleNamespace(as_double=lambda: v)  # noqa: E731
    return SimpleNamespace(open=num(open_), high=num(high), low=num(low), close=num(close),
                           volume=num(1.0), ts_event=2 * 10**18)


def _stub(*, long=False, pending=False, snapshot=None, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    st = {"positions": positions if open_positions is None else open_positions, "long": long}
    cfg = _preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", start_time_ns=0,
                               stop_loss_multiplier=cfg["stop_loss_multiplier"],
                               take_profit_multiplier=cfg["take_profit_multiplier"]),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"], is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _signals=SimpleNamespace(update=lambda **kw: snapshot or _snap()),
        _exit_pending=False, _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_latch_exit", "_avg_entry"):
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, st


def _run(stub, bar):
    Strategy._process_bar(stub, bar, submit_orders=True)


def test_buy_signal_enters_only_when_flat_without_pending():
    stub, calls, _ = _stub(snapshot=_snap(buy=True))
    _run(stub, _bar(100.0, 101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    stub, calls, _ = _stub(long=True, snapshot=_snap(buy=True))
    _run(stub, _bar(100.0, 101.0, 99.0, 100.0))
    assert not calls
    stub, calls, _ = _stub(pending=True, snapshot=_snap(buy=True))
    _run(stub, _bar(100.0, 101.0, 99.0, 100.0))
    assert not calls


def test_stop_loss_from_actual_average_entry_exits_and_latches():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    _run(stub, _bar(150.0, 150.0, 100.01, 120.0))
    assert not calls
    stub, calls, _ = _stub(long=True, avg_px_open=200.0, snapshot=_snap(buy=True))
    _run(stub, _bar(150.0, 150.0, 100.0, 120.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_take_profit_and_ema_exit_close_reduce_only():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0)
    _run(stub, _bar(120.0, 130.0, 119.0, 125.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, snapshot=_snap(sell=True))
    _run(stub, _bar(100.0, 101.0, 99.0, 100.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _stub(long=True, open_positions=[], snapshot=_snap(buy=True))
    _run(stub, _bar(100.0, 101.0, 99.0, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _stub(pending=True, snapshot=_snap(buy=True))
    stub._exit_pending = True
    _run(stub, _bar(100.0, 101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _run(stub, _bar(100.0, 101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)
