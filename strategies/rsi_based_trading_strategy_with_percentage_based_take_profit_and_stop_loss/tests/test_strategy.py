from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.rsi_based_trading_strategy_with_percentage_based_take_profit_and_stop_loss.strategy import RsiPercentageTakeProfitStopLossConfig
from strategies.rsi_based_trading_strategy_with_percentage_based_take_profit_and_stop_loss.strategy import crossed_above
from strategies.rsi_based_trading_strategy_with_percentage_based_take_profit_and_stop_loss.strategy import crossed_below
from strategies.rsi_based_trading_strategy_with_percentage_based_take_profit_and_stop_loss.strategy import exit_reason
from strategies.rsi_based_trading_strategy_with_percentage_based_take_profit_and_stop_loss.strategy import percentage_exit_levels


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


PACKAGE_DIR = Path(__file__).resolve().parents[1]


class SourceSemanticsTest(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RsiPercentageTakeProfitStopLossConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.order_fraction, 0.01)
        self.assertEqual(config.rsi_period, 14)
        self.assertEqual(config.rsi_overbought, 70.0)
        self.assertEqual(config.rsi_oversold, 30.0)
        self.assertEqual(config.take_profit_percent, 20.0)
        self.assertEqual(config.stop_loss_percent, 5.0)

    def test_crosses_match_pine_strict_boundary_semantics(self) -> None:
        self.assertTrue(crossed_below(30.0, 29.9, 30.0))
        self.assertFalse(crossed_below(30.1, 30.0, 30.0))
        self.assertTrue(crossed_above(70.0, 70.1, 70.0))
        self.assertFalse(crossed_above(69.9, 70.0, 70.0))

    def test_percentage_levels_use_signal_close(self) -> None:
        self.assertEqual(percentage_exit_levels(100.0, 5.0, 20.0), (95.0, 120.0))

    def test_exit_priority_and_rsi_exit(self) -> None:
        self.assertEqual(
            exit_reason(
                close=95.0,
                stop_loss_level=95.0,
                take_profit_level=120.0,
                previous_rsi=60.0,
                rsi=61.0,
                overbought=70.0,
            ),
            "stop_loss",
        )
        self.assertEqual(
            exit_reason(
                close=100.0,
                stop_loss_level=95.0,
                take_profit_level=120.0,
                previous_rsi=70.0,
                rsi=70.1,
                overbought=70.0,
            ),
            "rsi_overbought",
        )


class PackageContractTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        config = RsiPercentageTakeProfitStopLossConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.rsi_overbought, config.rsi_oversold)
        self.assertGreaterEqual(config.warmup_days * 24, config.rsi_period)

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "rsi_based_trading_strategy_with_percentage_based_take_profit_and_stop_loss"
        )
        self.assertIsNotNone(resolved)

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        package = __import__(
            "strategies.rsi_based_trading_strategy_with_percentage_based_take_profit_and_stop_loss",
            fromlist=["__all__"],
        )
        self.assertEqual(
            package.__all__,
            [
                "RsiPercentageTakeProfitStopLossConfig",
                "RsiPercentageTakeProfitStopLossStrategy",
            ],
        )

    def test_python_sources_are_english_only(self) -> None:
        for source_path in PACKAGE_DIR.rglob("*.py"):
            source = source_path.read_text()
            self.assertNotRegex(source, r"[\u3400-\u9fff]", source_path.name)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_based_trading_strategy_with_percentage_based_take_profit_and_stop_loss import strategy as _module
from strategies.rsi_based_trading_strategy_with_percentage_based_take_profit_and_stop_loss.strategy import RsiPercentageTakeProfitStopLossStrategy as _Strategy
from strategies.rsi_based_trading_strategy_with_percentage_based_take_profit_and_stop_loss.strategy import RsiPercentageTakeProfitStopLossConfig as _Config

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
    assert event["strategy_slug"] == "rsi-based-trading-strategy-with-percentage-based-take-profit-and-stop-loss"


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
    {'order_fraction': 0.02},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_percent': 0.05},
    {'stop_loss_percent': 100.0},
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
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_percent"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- V3 order-path behaviour --------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, bind=(), **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
             if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT, "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=_NS(multiplier=1.0), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
                      is_flat=lambda i: not (state["long"] or state["short"])),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, price=None, *a: calls.append(("enter", side)) or True
    for name in bind:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0, ts=10):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts)


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


_BIND = ("_process_bar", "_latch_exit", "_average_entry", "_has_pending", "_clear_position_cycle",
         "_submit_entry")


def _rstub(prev=35.0, rsi=0.25, levels=(None, None), **kw):
    stub, calls, state = _stub(bind=_BIND, _previous_rsi=prev, _stop_loss_level=levels[0],
                               _take_profit_level=levels[1], _entry_order_id=None,
                               _position_seen=False, **kw)
    stub.rsi = _NS(update_raw=lambda c: None, initialized=True, value=rsi)
    stub._qty = lambda price: calls.append(("size", price)) or 1.0
    stub.order_factory = _NS(market=lambda **kw: _NS(client_order_id="O-1", **kw))
    stub.submit_order = lambda order: calls.append(("enter", order.order_side))
    return stub, calls, state


def test_rsi_crossunder_sizes_and_enters_with_signal_close_levels():
    stub, calls, _ = _rstub()
    stub._process_bar(_vbar(close=100.0), allow_orders=True)
    assert calls == [("size", 100.0), ("enter", _Side.BUY)]
    assert stub._stop_loss_level == pytest.approx(95.0) and stub._take_profit_level == pytest.approx(120.0)


def test_long_does_not_add_and_pending_blocks_entry():
    stub, calls, _ = _rstub(long=True, levels=(50.0, 500.0))
    stub._process_bar(_vbar(), allow_orders=True)
    assert calls == []
    stub, calls, _ = _rstub(pending=True)
    stub._process_bar(_vbar(), allow_orders=True)
    assert calls == []


def test_stop_loss_latches_reduce_only_close_until_flat():
    stub, calls, state = _rstub(long=True, prev=50.0, rsi=0.5, levels=(95.0, 120.0))
    stub._process_bar(_vbar(close=95.01), allow_orders=True)
    assert calls == []
    stub._process_bar(_vbar(close=95.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    stub._process_bar(_vbar(close=96.0), allow_orders=True)
    assert calls[-2:] == [("cancel",), ("close", True)]
    _flat(state)
    state["pending"] = True
    stub._previous_rsi = 35.0
    stub.rsi.value = 0.25
    stub._process_bar(_vbar(), allow_orders=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._previous_rsi = 35.0
    stub._process_bar(_vbar(), allow_orders=True)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_levels_from_avg_px_open():
    stub, calls, _ = _rstub(long=True, avg=200.0, prev=50.0, rsi=0.5)
    stub._process_bar(_vbar(close=191.0), allow_orders=True)
    assert calls == [] and stub._stop_loss_level == pytest.approx(190.0)
    stub._process_bar(_vbar(close=190.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _rstub(long=True, record=False, prev=50.0, rsi=0.5)
    stub._process_bar(_vbar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_order_fraction_maps_portfolio_percent_at_venue_leverage():
    cfg = _v3_preset()["strategy"]
    assert cfg["leverage"] * cfg["order_fraction"] == pytest.approx(0.1)
