from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.price_action_pyramiding_5_profit_target_3_stop_loss import __all__
from strategies.price_action_pyramiding_5_profit_target_3_stop_loss.strategy import PriceActionPyramiding
from strategies.price_action_pyramiding_5_profit_target_3_stop_loss.strategy import PriceActionPyramidingConfig
from strategies.price_action_pyramiding_5_profit_target_3_stop_loss.strategy import next_attempt_state
from strategies.price_action_pyramiding_5_profit_target_3_stop_loss.strategy import price_drop_signal
from strategies.price_action_pyramiding_5_profit_target_3_stop_loss.strategy import take_profit_hit


class SignalTest(unittest.TestCase):
    def test_drop_signal_checks_each_of_five_previous_closes(self) -> None:
        history = (100.0, 99.0, 98.0, 97.0, 96.0)
        self.assertTrue(price_drop_signal(history, 94.0, 0.03))
        self.assertFalse(price_drop_signal(history, 97.0, 0.03))

    def test_drop_threshold_is_strict(self) -> None:
        self.assertFalse(price_drop_signal((100.0,), 97.0, 0.03))

    def test_entry_attempt_requires_five_completed_cooldown_bars(self) -> None:
        self.assertEqual(next_attempt_state(True, 4, 5), (False, 5))
        self.assertEqual(next_attempt_state(True, 5, 5), (True, 0))

    def test_take_profit_uses_signal_close_reference(self) -> None:
        self.assertFalse(take_profit_hit(104.99, 100.0, 0.05))
        self.assertTrue(take_profit_hit(105.0, 100.0, 0.05))


class PackageContractTest(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = PriceActionPyramidingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            loss_percentage=3.0,
            take_profit_percentage=5.0,
            lookback_bars=5,
            cooldown_bars=5,
            warmup_days=5,
            order_fraction=0.001,
        )
        self.assertEqual(config.order_fraction, 0.001)
        self.assertEqual(config.loss_percentage, 3.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = PriceActionPyramidingConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.lookback_bars)
        self.assertGreater(config.take_profit_percentage, 0.0)

    def test_exports_exactly_one_concrete_config_and_strategy(self) -> None:
        self.assertEqual(__all__, ["PriceActionPyramiding", "PriceActionPyramidingConfig"])
        self.assertTrue(issubclass(PriceActionPyramidingConfig, StrategyConfig))
        self.assertTrue(issubclass(PriceActionPyramiding, Strategy))



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.price_action_pyramiding_5_profit_target_3_stop_loss import strategy as _module

_Strategy = PriceActionPyramiding
_Config = PriceActionPyramidingConfig
_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "price-action-pyramiding-5-profit-target-3-stop-loss"


def _v3_preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text())


def _v3_config(**overrides):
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
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=10.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=20.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 10.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG
    # Legacy fixed 1000 USDT notional at the preset leverage.
    assert event["context"]["target_notional"] == pytest.approx(1000.0)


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
    {"order_fraction": 0.01},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"loss_percentage": 100.0},
    {"loss_percentage": 0.001},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    venues = list(preset["backtest"]["venues"].values()) + [
        v for variant in preset["backtest"]["venue_variants"].values() for v in variant["venues"].values()
    ]
    for venue in venues:
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["required_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1000 USDT notional.
    cfg = strategy.config
    assert cfg.initial_capital * cfg.leverage * cfg.order_fraction == pytest.approx(1000.0)
    assert cfg.order_fraction <= cfg.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct", "loss_percentage"):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and restart -------------------------------------------------------

_INSTRUMENT = "X.BINANCE"


def _gstub(*, long=False, avg=100.0, record=True, pending=False, reference=None):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if long and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT,
                 "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), entry_reference=reference, _exit_pending=False,
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    stub._advance_source_state = lambda close, allow_entry: calls.append(("advance", allow_entry))
    for name in ("on_bar", "_risk_exit_hit", "_latch_exit", "_has_pending_orders", "_open_position"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _vbar(high=100.5, low=99.5, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close))


def test_flat_bar_advances_source_state_with_entry_allowed():
    stub, calls, _ = _gstub()
    stub.on_bar(_vbar())
    assert calls == [("advance", True)]


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _gstub(long=True, avg=100.0, reference=100.0)
    stub.on_bar(_vbar(low=97.01))
    assert calls == [("advance", True)]
    calls.clear()
    stub.on_bar(_vbar(low=97.0))
    assert calls == [("cancel",), ("close", True), ("advance", False)] and stub._exit_pending
    calls.clear()
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("advance", False)] and stub._exit_pending
    calls.clear()
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls == [("cancel",), ("advance", True)]


def test_take_profit_kept_and_closes_reduce_only():
    stub, calls, _ = _gstub(long=True, avg=100.0, reference=100.0)
    stub.on_bar(_vbar(high=105.0))
    assert calls == [("close", True), ("advance", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _gstub(long=True, record=False)
    stub.on_bar(_vbar())
    assert calls[:2] == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _gstub(long=True, avg=200.0, reference=None)
    stub.on_bar(_vbar(low=194.5, high=200.5, close=200.0))
    assert calls == [("advance", True)]
    calls.clear()
    stub.on_bar(_vbar(low=194.0, high=200.5, close=200.0))
    assert calls[:2] == [("cancel",), ("close", True)]


def test_entry_blocked_while_invested_or_pending():
    stub, calls, state = _gstub()
    real = _NS(config=stub.config, previous_closes=__import__("collections").deque([100.0] * 5, maxlen=5),
               bars_since_attempt=5, entry_reference=None,
               _open_position=lambda: object(), _has_pending_orders=lambda: False,
               _submit_entry=lambda close: calls.append(("submit", close)) or True)
    _Strategy._advance_source_state(real, 90.0, allow_entry=True)
    assert ("submit", 90.0) not in calls and real.bars_since_attempt == 0
    real.bars_since_attempt = 5
    real._open_position = lambda: None
    real._has_pending_orders = lambda: True
    _Strategy._advance_source_state(real, 90.0, allow_entry=True)
    assert ("submit", 90.0) not in calls
    real.bars_since_attempt = 5
    real._has_pending_orders = lambda: False
    _Strategy._advance_source_state(real, 90.0, allow_entry=True)
    assert calls[-1] == ("submit", 90.0) and real.entry_reference == 90.0
