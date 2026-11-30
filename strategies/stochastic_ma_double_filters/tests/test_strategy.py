import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.stochastic_ma_double_filters import (
    StochasticMaDoubleFilters,
    StochasticMaDoubleFiltersConfig,
)
from strategies.stochastic_ma_double_filters.strategy import _SignalState


def _state(**overrides: float | int) -> _SignalState:
    values: dict[str, float | int] = {
        "stoch_length": 2,
        "smooth_k": 1,
        "smooth_d": 2,
        "ema_period": 2,
        "lookback_bars": 1,
        "oversold_threshold": 60.0,
        "exit_k_threshold": 60.0,
        "stop_loss_percent": 13.0,
        "stop_loss_leverage": 1.0,
    }
    values.update(overrides)
    return _SignalState(**values)


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = StochasticMaDoubleFiltersConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            stoch_length=21,
            stop_loss_percent=13.0,
            stop_loss_leverage=1.0,
            lookback_bars=2,
            exit_k_threshold=65.0,
            oversold_threshold=25.0,
            smooth_k=6,
            smooth_d=4,
            ema_period=38,
        )
        strategy = StochasticMaDoubleFilters(config)
        self.assertEqual(strategy.config.stoch_length, 21)
        self.assertEqual(strategy.config.stop_loss_percent, 13.0)
        self.assertEqual(strategy.config.ema_period, 38)

    def test_entry_requires_k_above_d_oversold_and_lookback_filter(self) -> None:
        state = _state()
        self.assertEqual(state.update(high=10.0, low=0.0, close=5.0), (False, False, False))
        self.assertEqual(state.update(high=10.0, low=0.0, close=4.0), (False, False, False))
        self.assertEqual(state.update(high=10.0, low=0.0, close=5.0), (True, False, False))

    def test_ema_exit_requires_cross_under_and_high_k_filter(self) -> None:
        state = _state(exit_k_threshold=60.0)
        state.update(high=10.0, low=0.0, close=8.0)
        state.update(high=10.0, low=0.0, close=9.0)
        self.assertEqual(state.update(high=10.0, low=0.0, close=6.0)[1], True)

        filtered = _state(exit_k_threshold=90.0)
        filtered.update(high=10.0, low=0.0, close=8.0)
        filtered.update(high=10.0, low=0.0, close=9.0)
        self.assertEqual(filtered.update(high=10.0, low=0.0, close=6.0)[1], False)

    def test_stop_uses_average_price_percent_and_leverage(self) -> None:
        state = _state(stop_loss_percent=13.0, stop_loss_leverage=1.0)
        self.assertFalse(state.update(high=100.0, low=80.0, close=87.0, position_avg_price=100.0)[2])
        self.assertTrue(state.update(high=100.0, low=80.0, close=86.99, position_avg_price=100.0)[2])

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        config = StochasticMaDoubleFiltersConfig(
            instrument_id=InstrumentId.from_str(strategy_data.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_data.pop("bar_type")),
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        required_bars = config.stoch_length + config.smooth_k + config.smooth_d
        self.assertGreaterEqual(config.warmup_days * 24 * 60, required_bars)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.stochastic_ma_double_filters import strategy as _module
from strategies.stochastic_ma_double_filters.strategy import StochasticMaDoubleFilters as _Strategy
from strategies.stochastic_ma_double_filters.strategy import StochasticMaDoubleFiltersConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "stochastic-ma-double-filters"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 1.0, 'max_total_exposure_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_percent': 0.05},
    {'stop_loss_percent': 60.0, 'stop_loss_leverage': 2.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    assert definitions["stop_loss_leverage"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- long-only entry, source stop, restart and latch behaviour -----------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(close + 1), low=f(close - 1), close=f(close))


def _stub(*, long=False, avg=100.0, record=True, pending=False, cond=(False, False, False)):
    calls = []
    seen = []
    live = {"long": long, "pending": pending, "cond": cond,
            "positions": [_NS(avg_px_open=avg)] if long and record else []}

    def update(**kw):
        seen.append(kw["position_avg_price"])
        return live["cond"]

    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR),
        portfolio=_NS(is_net_long=lambda i: live["long"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _signals=_NS(update=update),
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_advance", "_latch_exit", "_position_avg_price"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live, seen


def test_flat_entry_signal_enters_long():
    stub, calls, _, _ = _stub(cond=(True, False, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY, 100.0)]


def test_long_does_not_add_and_ema_exit_closes_reduce_only():
    stub, calls, live, _ = _stub(long=True, cond=(True, False, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []
    live["cond"] = (False, True, False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and not stub._exit_pending


def test_source_stop_from_actual_fill_latches_until_flat():
    stub, calls, live, seen = _stub(long=True, avg=200.0, cond=(False, False, True))
    _Strategy.on_bar(stub, _mbar())
    assert seen == [200.0]
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True, cond=(True, False, False))
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _, seen = _stub(long=True, avg=321.0)
    _Strategy.on_bar(stub, _mbar())
    assert seen == [321.0] and calls == []


def test_restart_position_without_record_is_closed():
    stub, calls, _, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _, _ = _stub(pending=True, cond=(True, False, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
