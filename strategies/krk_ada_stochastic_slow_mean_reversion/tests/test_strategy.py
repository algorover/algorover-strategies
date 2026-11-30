from __future__ import annotations

import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.krk_ada_stochastic_slow_mean_reversion.strategy import (
    KrkAdaStochasticSlowMeanReversion,
)
from strategies.krk_ada_stochastic_slow_mean_reversion.strategy import (
    KrkAdaStochasticSlowMeanReversionConfig,
)


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = KrkAdaStochasticSlowMeanReversionConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = KrkAdaStochasticSlowMeanReversion(self.config)

    def test_source_defaults(self) -> None:
        self.assertEqual(self.config.stochastic_period, 26)
        self.assertEqual(self.config.overbought_level, 81.0)
        self.assertEqual(self.config.oversold_level, 20.0)
        self.assertEqual(self.config.smooth_k, 3)
        self.assertEqual(self.config.smooth_d, 3)
        self.assertEqual(self.config.min_k_value, 11.0)
        self.assertEqual(self.config.sma_period, 200)
        self.assertEqual(self.config.rsi_period, 14)
        self.assertEqual(self.config.stop_loss_pct, 10.0)

    def test_stochastic_cross_has_source_priority_and_no_stop(self) -> None:
        signal = self.strategy._entry_signal(
            previous_close=99.0,
            current_close=101.0,
            previous_sma=100.0,
            current_sma=100.0,
            previous_k=12.0,
            previous_d=13.0,
            current_k=15.0,
            current_d=14.0,
            rsi=60.0,
        )
        self.assertEqual(signal, (1, False))

    def test_supplemental_long_uses_sma_cross_and_dummy_ai(self) -> None:
        signal = self.strategy._entry_signal(
            previous_close=99.0,
            current_close=101.0,
            previous_sma=99.5,
            current_sma=100.5,
            previous_k=15.0,
            previous_d=14.0,
            current_k=16.0,
            current_d=14.0,
            rsi=50.1,
        )
        self.assertEqual(signal, (1, True))

    def test_supplemental_short_uses_sma_cross_and_dummy_ai(self) -> None:
        signal = self.strategy._entry_signal(
            previous_close=101.0,
            current_close=99.0,
            previous_sma=100.5,
            current_sma=99.5,
            previous_k=85.0,
            previous_d=86.0,
            current_k=84.0,
            current_d=86.0,
            rsi=49.9,
        )
        self.assertEqual(signal, (-1, True))

    def test_thresholds_are_strict(self) -> None:
        signal = self.strategy._entry_signal(
            previous_close=None,
            current_close=100.0,
            previous_sma=None,
            current_sma=None,
            previous_k=10.0,
            previous_d=12.0,
            current_k=20.0,
            current_d=14.0,
            rsi=None,
        )
        self.assertEqual(signal, (0, False))

    def test_sma_uses_the_latest_complete_window(self) -> None:
        self.strategy._closes.extend(float(value) for value in range(1, 201))
        self.assertEqual(self.strategy._current_sma(), 100.5)

        previous_sma = self.strategy._current_sma()
        self.strategy._update_indicators(high=201.0, low=201.0, close=201.0)
        self.assertEqual(previous_sma, 100.5)
        self.assertEqual(self.strategy._current_sma(), 101.5)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "krk_ada_stochastic_slow_mean_reversion",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, KrkAdaStochasticSlowMeanReversion)
        self.assertIs(descriptor.config_cls, KrkAdaStochasticSlowMeanReversionConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.krk_ada_stochastic_slow_mean_reversion import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.KrkAdaStochasticSlowMeanReversion
CONFIG_CLS = strategy_module.KrkAdaStochasticSlowMeanReversionConfig
SIZE_METHOD = "_quantity"
SLUG = "krk-ada-stochastic-slow-mean-reversion"
# Legacy fixed order cash 100 USDT / initial capital 100000.
LEGACY_NOTIONAL = 100.0 / 100000.0
INVALID = [{"order_fraction": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
           {"fill_stop_loss_pct": 0.05}, {"fill_stop_loss_pct": 100.0},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}]
STOP_PARAMS = ["stop_loss_pct", "fill_stop_loss_pct"]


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








# --- Reversal / loss-exit behaviour (stubbed engine) ---------------------------------
INSTRUMENT = "TEST-PERP.BINANCE"
BOUND = ["_apply_signal", "_enter", "_risk_exit", "_latch_exit", "_stop_triggered",
         "_fill_stop_hit", "_is_flat", "on_position_closed"]


def _kstub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0, fill_stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("enter", order["order_side"])),
        _quantity=lambda price: 1.0,
        _stop_price=None, _stop_direction=0, _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters_and_protected_path_sets_source_stop():
    stub, calls, _ = _kstub()
    stub._apply_signal(direction=1, protected=True, price=100.0)
    assert calls == [("enter", OrderSide.BUY)]
    assert stub._stop_direction == 1 and stub._stop_price == pytest.approx(90.0)
    stub, calls, _ = _kstub()
    stub._apply_signal(direction=-1, protected=False, price=100.0)
    assert calls == [("enter", OrderSide.SELL)] and stub._stop_price is None


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _kstub(long=True)
    stub._apply_signal(direction=-1, protected=False, price=100.0)
    assert calls == [("close", INSTRUMENT, True)]
    state["positions"], state["long"] = [], False
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL) and stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _kstub(long=True)
    stub._apply_signal(direction=-1, protected=False, price=100.0)
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub, calls, state = _kstub(long=True)
    stub._apply_signal(direction=-1, protected=False, price=100.0)
    state["positions"], state["long"], state["pending"] = [], False, True
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _kstub(long=True)
    stub._apply_signal(direction=1, protected=True, price=100.0)
    assert calls == []


def test_fill_stop_uses_actual_average_entry_and_latches():
    stub, calls, _ = _kstub(long=True, avg_px_open=100.0)
    assert stub._risk_exit(high=101.0, low=90.01) is False and calls == []
    assert stub._risk_exit(high=101.0, low=90.0) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    stub, calls, _ = _kstub(short=True, avg_px_open=100.0)
    assert stub._risk_exit(high=109.99, low=99.0) is False
    assert stub._risk_exit(high=110.0, low=99.0) is True
    assert ("close", INSTRUMENT, True) in calls


def test_source_stop_of_protected_entry_still_triggers():
    stub, calls, _ = _kstub(long=True, avg_px_open=100.0)
    stub._stop_price, stub._stop_direction = 95.0, 1
    assert stub._risk_exit(high=101.0, low=95.0) is True
    assert ("close", INSTRUMENT, True) in calls and stub._stop_price is None


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _kstub(long=True, open_positions=[])
    assert stub._risk_exit(high=101.0, low=99.5) is True
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _kstub(short=True, avg_px_open=0.0)
    assert stub._risk_exit(high=101.0, low=99.5) is True


def test_exit_latch_holds_until_flat_with_nothing_pending():
    stub, calls, state = _kstub(pending=True)
    stub._exit_pending = True
    assert stub._risk_exit(high=101.0, low=99.0) is True and ("cancel", INSTRUMENT) in calls
    state["pending"] = False
    assert stub._risk_exit(high=101.0, low=99.0) is False and stub._exit_pending is False
    assert not _entries(calls)


if __name__ == "__main__":
    unittest.main()
