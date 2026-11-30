from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.three_ema_stochastic_rsi.strategy import ThreeEmaStochasticRsi
from strategies.three_ema_stochastic_rsi.strategy import ThreeEmaStochasticRsiConfig


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = ThreeEmaStochasticRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.strategy = ThreeEmaStochasticRsi(self.config)

    def test_explicit_source_defaults(self) -> None:
        self.assertEqual(self.config.ema_fast_period, 8)
        self.assertEqual(self.config.ema_middle_period, 14)
        self.assertEqual(self.config.ema_slow_period, 50)
        self.assertEqual(self.config.smooth_k, 3)
        self.assertEqual(self.config.smooth_d, 3)
        self.assertEqual(self.config.rsi_period, 14)
        self.assertEqual(self.config.stoch_period, 14)
        self.assertEqual(self.config.atr_period, 14)
        self.assertEqual(self.config.take_profit_multiplier, 2.0)
        self.assertEqual(self.config.stop_loss_multiplier, 3.0)

    def test_long_signal_preserves_source_direction_and_cross(self) -> None:
        self.strategy._ema_fast = 103.0
        self.strategy._ema_middle = 102.0
        self.strategy._ema_slow = 101.0
        self.assertTrue(self.strategy._long_signal(20.0, 21.0, 24.0, 22.0))
        self.assertFalse(self.strategy._long_signal(22.0, 21.0, 24.0, 22.0))

    def test_long_signal_requires_all_three_emas_in_bullish_order(self) -> None:
        self.strategy._ema_fast = 103.0
        self.strategy._ema_middle = 100.0
        self.strategy._ema_slow = 101.0
        self.assertFalse(self.strategy._long_signal(20.0, 21.0, 24.0, 22.0))

    def test_exit_levels_are_fixed_from_entry_and_prior_atr(self) -> None:
        levels = self.strategy._exit_levels(100.0, 4.0, 2.0, 3.0)
        self.assertEqual(levels, (88.0, 108.0))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        values = dict(document["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = ThreeEmaStochasticRsiConfig(**values)
        market = document["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, values["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.ema_slow_period)

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "three_ema_stochastic_rsi", strategies_root=Path(__file__).resolve().parents[2]
        )
        self.assertIs(descriptor.strategy_cls, ThreeEmaStochasticRsi)
        self.assertIs(descriptor.config_cls, ThreeEmaStochasticRsiConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.three_ema_stochastic_rsi import strategy as _module
from strategies.three_ema_stochastic_rsi.strategy import ThreeEmaStochasticRsi as _Strategy
from strategies.three_ema_stochastic_rsi.strategy import ThreeEmaStochasticRsiConfig as _Config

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
        result = _Strategy._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "three-ema-stochastic-rsi"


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_multiplier": 0.001},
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
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Source sizing mapping: allocation_pct 100% of balance -> order_fraction 1.0 at leverage 1 (ruling: envelope 1.0).
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == pytest.approx(95000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_multiplier"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- entry, protective stop, restart and latch behaviour ---------------------------

from nautilus_trader.model.enums import OrderType as _OrderType

_INSTR = "X-PERP.BINANCE"


def _mbar(close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(close + 1), low=f(close - 1), close=f(close), open=f(close))


def _stub(*, long=False, orders=(), inflight=(), signal=True):
    calls = []
    live = {"long": long, "orders": list(orders), "inflight": list(inflight)}
    stub = _NS(
        id="S-1", instrument=_NS(make_price=lambda v: v),
        config=_NS(instrument_id=_INSTR, bar_type="BT", take_profit_multiplier=2.0, stop_loss_multiplier=3.0),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: False),
        cache=_NS(orders_open=lambda **kw: live["orders"], orders_inflight=lambda **kw: live["inflight"]),
        _k_values=[1.0], _atr=2.0, _entry_atr=None, _exit_pending=False,
        _update_indicators=lambda h, l, c: None, _current_d=lambda: 1.0,
        _long_signal=lambda *a: signal,
        _quantity=lambda price: calls.append(("size", price)) or 1.5,
        order_factory=_NS(
            market=lambda **kw: ("market", kw["order_side"], kw["quantity"]),
            stop_market=lambda **kw: ("stop", kw["order_side"], kw["trigger_price"], kw["reduce_only"]),
            limit=lambda **kw: ("limit", kw["order_side"], kw["price"], kw["reduce_only"]),
        ),
        submit_order=lambda order, **kw: calls.append(order),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    for name in ("_has_exposure_or_orders", "_has_pending", "_has_stop_order", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    stub._exit_levels = _Strategy._exit_levels
    return stub, calls, live


_STOP = _NS(order_type=_OrderType.STOP_MARKET, is_reduce_only=True)


def test_flat_signal_enters_through_sizing():
    stub, calls, _ = _stub()
    _Strategy._process_bar(stub, _mbar(), trade=True)
    assert calls == [("size", 100.0), ("market", _Side.BUY, 1.5)]
    assert stub._entry_atr == 2.0


def test_fill_submits_reduce_only_stop_and_target_from_actual_entry():
    stub, calls, _ = _stub()
    stub._entry_atr = 2.0
    _Strategy.on_position_opened(stub, _NS(instrument_id=_INSTR, avg_px_open=100.0, quantity=1.5,
                                           position_id="P-1"))
    assert calls == [("stop", _Side.SELL, 94.0, True), ("limit", _Side.SELL, 104.0, True)]


def test_protected_position_is_held_and_not_added():
    stub, calls, _ = _stub(long=True, orders=[_STOP])
    _Strategy._process_bar(stub, _mbar(), trade=True)
    assert calls == []


def test_position_without_stop_order_after_restart_is_closed_and_latched():
    stub, calls, live = _stub(long=True, signal=True)
    _Strategy._process_bar(stub, _mbar(), trade=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live["long"] = False
    live["inflight"] = [object()]
    _Strategy._process_bar(stub, _mbar(), trade=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "market"]
    live["inflight"] = []
    stub._long_signal = lambda *a: False
    _Strategy._process_bar(stub, _mbar(), trade=True)
    assert not stub._exit_pending
    assert not [c for c in calls if c[0] == "market"]


def test_latched_exit_skips_bracket_submission():
    stub, calls, _ = _stub()
    stub._entry_atr = 2.0
    stub._exit_pending = True
    _Strategy.on_position_opened(stub, _NS(instrument_id=_INSTR, avg_px_open=100.0, quantity=1.5,
                                           position_id="P-1"))
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()
