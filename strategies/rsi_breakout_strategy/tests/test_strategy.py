from __future__ import annotations

from datetime import UTC
from datetime import datetime
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from nautilus_trader.model.enums import OrderSide

from strategies.rsi_breakout_strategy import RSIBreakoutStrategy
from strategies.rsi_breakout_strategy import RSIBreakoutStrategyConfig


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class RSIBreakoutStrategyTest(unittest.TestCase):
    def make_strategy(self) -> RSIBreakoutStrategy:
        return RSIBreakoutStrategy(
            RSIBreakoutStrategyConfig(
                instrument_id="BTCUSDT-PERP.BINANCE",
                bar_type="BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
                rsi_period=14,
                rsi_threshold=50.0,
                vwma_period=20,
                warmup_days=1,
            ),
        )

    def test_fmz_defaults_construct_explicitly(self) -> None:
        strategy = self.make_strategy()
        self.assertEqual(strategy.config.rsi_period, 14)
        self.assertEqual(strategy.config.rsi_threshold, 50.0)
        self.assertEqual(strategy.config.vwma_period, 20)

    def test_signal_direction_matches_source(self) -> None:
        strategy = self.make_strategy()
        strategy._daily_high = 110.0
        strategy._daily_low = 90.0
        self.assertEqual(
            strategy._entry_side(high=110.0, low=100.0, open_price=100.0, close=105.0, rsi_value=51.0),
            OrderSide.BUY,
        )
        self.assertEqual(
            strategy._entry_side(high=100.0, low=90.0, open_price=100.0, close=95.0, rsi_value=49.0),
            OrderSide.SELL,
        )
        self.assertIsNone(
            strategy._entry_side(high=110.0, low=100.0, open_price=105.0, close=100.0, rsi_value=60.0),
        )

    def test_session_boundaries(self) -> None:
        self.assertTrue(RSIBreakoutStrategy._entry_allowed(datetime(2026, 1, 1, 10, 15, tzinfo=UTC)))
        self.assertTrue(RSIBreakoutStrategy._entry_allowed(datetime(2026, 1, 1, 15, 10, tzinfo=UTC)))
        self.assertFalse(RSIBreakoutStrategy._entry_allowed(datetime(2026, 1, 1, 15, 11, tzinfo=UTC)))
        self.assertTrue(RSIBreakoutStrategy._exit_due(datetime(2026, 1, 1, 15, 11, tzinfo=UTC)))

    def test_vwma_uses_volume_weights(self) -> None:
        strategy = self.make_strategy()
        strategy._vwma_values.extend([(100.0, 1.0), (110.0, 3.0)])
        self.assertEqual(strategy._vwma(), 107.5)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        payload = json.loads((package_root / "configs" / "default.json").read_text(encoding="utf-8"))
        descriptor = resolve_strategy("rsi_breakout_strategy")
        config = instantiate_config_class(descriptor.config_cls, payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, max(config.rsi_period, config.vwma_period))

    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        descriptor = resolve_strategy("rsi_breakout_strategy")
        self.assertIs(descriptor.strategy_cls, RSIBreakoutStrategy)
        self.assertIs(descriptor.config_cls, RSIBreakoutStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_breakout_strategy import strategy as _module
from strategies.rsi_breakout_strategy.strategy import RSIBreakoutStrategy as _Strategy
from strategies.rsi_breakout_strategy.strategy import RSIBreakoutStrategyConfig as _Config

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
    assert event["strategy_slug"] == "rsi-breakout-strategy"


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
    {'order_fraction': 0.001},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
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
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and entry window --------------------------------------------------

from datetime import UTC as _UTC
from datetime import datetime as _datetime
from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"
_NOON = int(_datetime(2026, 1, 2, 12, 0, tzinfo=_UTC).timestamp() * 1_000_000_000)
_LATE = int(_datetime(2026, 1, 2, 16, 0, tzinfo=_UTC).timestamp() * 1_000_000_000)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, side=None, vwma=100.0):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__},
                "instrument_id": _INSTRUMENT, "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, rsi=_NS(initialized=True, value=0.3),
        _vwma_values=[(1.0, 1.0)] * cfg.vwma_period,
        _entry_allowed=_Strategy._entry_allowed, _exit_due=_Strategy._exit_due,
    )
    stub._update_state = lambda bar: None
    stub._vwma = lambda: vwma
    stub._entry_side = lambda **kw: state.get("side", side)
    stub._enter = lambda s, price: calls.append(("enter", s))
    for name in ("_risk_exit_hit", "_latch_exit", "_is_flat", "_has_pending", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=101.0, low=99.0, close=100.0, ts=_NOON):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=ts)


def test_flat_signal_inside_window_enters():
    stub, calls, _ = _stub(side=_Side.SELL)
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.SELL)]


def test_signal_outside_window_does_not_enter():
    stub, calls, _ = _stub(side=_Side.SELL)
    stub.on_bar(_vbar(ts=_LATE))
    assert calls == []


def test_vwma_exit_closes_reduce_only_without_latch():
    stub, calls, _ = _stub(short=True, vwma=99.0)
    stub.on_bar(_vbar())
    assert calls == [("close", True)] and not stub._exit_pending


def test_session_cutoff_closes_reduce_only():
    stub, calls, _ = _stub(short=True, vwma=101.0)
    stub.on_bar(_vbar(ts=_LATE))
    assert calls == [("close", True)]


def test_short_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _stub(short=True, avg=100.0, vwma=200.0)
    stub.on_bar(_vbar(high=104.99))
    assert calls == []
    stub.on_bar(_vbar(high=105.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(short=False, positions=[], pending=True, side=_Side.SELL)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.SELL)


def test_long_stop_loss():
    stub, calls, _ = _stub(long=True, avg=100.0, vwma=1.0)
    stub.on_bar(_vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(short=True, record=False, vwma=200.0)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(short=True, avg=200.0, vwma=300.0)
    stub.on_bar(_vbar(high=209.5, low=199.0, close=200.0))
    assert calls == []
    stub.on_bar(_vbar(high=210.0, low=199.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, side=_Side.SELL)
    stub.on_bar(_vbar())
    assert calls == []


def test_order_fraction_maps_fixed_one_unit_at_median_close():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(61.133, rel=1e-6)
