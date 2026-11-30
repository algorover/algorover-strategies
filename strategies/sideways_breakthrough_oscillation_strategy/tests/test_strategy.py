from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.sideways_breakthrough_oscillation_strategy import __all__
from strategies.sideways_breakthrough_oscillation_strategy.strategy import KeltnerState
from strategies.sideways_breakthrough_oscillation_strategy.strategy import (
    SidewaysBreakthroughOscillationStrategy,
)
from strategies.sideways_breakthrough_oscillation_strategy.strategy import (
    SidewaysBreakthroughOscillationStrategyConfig,
)
from strategies.sideways_breakthrough_oscillation_strategy.strategy import channel_crosses


PACKAGE = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = SidewaysBreakthroughOscillationStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
            use_true_range=True,
            length=20,
            multiplier=4.0,
        )
        strategy = SidewaysBreakthroughOscillationStrategy(config)
        self.assertTrue(strategy.channel.use_true_range)
        self.assertEqual(strategy.channel.length, 20)
        self.assertEqual(strategy.channel.multiplier, 4.0)

    def test_keltner_state_uses_open_sma_and_true_range_sma(self):
        channel = KeltnerState(length=2, multiplier=2.0, use_true_range=True)
        channel.update(open_price=10.0, high=12.0, low=9.0, close=11.0)
        channel.update(open_price=14.0, high=15.0, low=13.0, close=14.0)
        self.assertTrue(channel.initialized)
        self.assertEqual(channel.source, 14.0)
        self.assertEqual(channel.upper, 19.0)
        self.assertEqual(channel.lower, 5.0)

    def test_high_low_range_mode_ignores_previous_close_gap(self):
        channel = KeltnerState(length=2, multiplier=1.0, use_true_range=False)
        channel.update(open_price=10.0, high=11.0, low=9.0, close=10.0)
        channel.update(open_price=20.0, high=21.0, low=19.0, close=20.0)
        self.assertEqual(channel.upper, 17.0)
        self.assertEqual(channel.lower, 13.0)

    def test_crosses_are_symmetric_for_each_band(self):
        lower_cross, upper_cross = channel_crosses(
            source=9.0,
            lower=10.0,
            upper=15.0,
            previous_source=11.0,
            previous_lower=10.0,
            previous_upper=15.0,
        )
        self.assertTrue(lower_cross)
        self.assertFalse(upper_cross)
        lower_cross, upper_cross = channel_crosses(
            source=16.0,
            lower=10.0,
            upper=15.0,
            previous_source=14.0,
            previous_lower=10.0,
            previous_upper=15.0,
        )
        self.assertFalse(lower_cross)
        self.assertTrue(upper_cross)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        document = json.loads((PACKAGE / "configs" / "default.json").read_text())
        values = dict(document["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = SidewaysBreakthroughOscillationStrategyConfig(**values)
        market = document["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_package_exports_exactly_one_config_and_strategy(self):
        self.assertEqual(
            set(__all__),
            {
                "SidewaysBreakthroughOscillationStrategy",
                "SidewaysBreakthroughOscillationStrategyConfig",
            },
        )

    def test_marketplace_version_is_assigned_version(self):
        manifest = json.loads((PACKAGE / "marketplace.json").read_text())
        self.assertRegex(manifest["version"], r"^\d+\.\d+\.\d+$")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.sideways_breakthrough_oscillation_strategy import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.SidewaysBreakthroughOscillationStrategy
_CFG = _module.SidewaysBreakthroughOscillationStrategyConfig
_SLUG = "sideways-breakthrough-oscillation-strategy"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.639246
_STOP_PARAMS = ["stop_loss_pct"]
_INVALID = [{"order_fraction": 0.8}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"leverage": 0.5}]


def _preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


_INSTRUMENT = _preset()["strategy"]["instrument_id"]


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(_CLS, _SIZER)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    capital = max(cfg["initial_capital"], 1000.0 / cfg["order_fraction"])
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0,
                             max_total_exposure_fraction=1.0), equity=capital)
    _event(capsys)
    expected = capital * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(_LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in _STOP_PARAMS:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


@_pytest.mark.parametrize("overrides", _INVALID)
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))


def _value(v):
    return _NS(as_double=lambda: v)


def _market_bar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts_event=0, bar_type=None):
    return _NS(bar_type=bar_type or _BarType.from_str(_preset()["strategy"]["bar_type"]),
               high=_value(high), low=_value(low), close=_value(close),
               open=_value(close if open_ is None else open_), volume=_value(volume),
               ts_event=ts_event)


def _orders(calls):
    return [c for c in calls if c[0] in ("enter", "close", "cancel")]
class _Channel:
    def __init__(self, state):
        self.state = state
        self.source, self.lower, self.upper = 100.0, 90.0, 110.0

    @property
    def initialized(self):
        return True

    def update(self, **kw):
        sig = self.state["sig"]
        # sig 1: the lower band crosses the open every bar; sig -1: the upper band does.
        self.source = 100.0
        self.lower = (199.0 - self.lower if self.lower > 98.0 else 101.0) if sig == 1 else 90.0
        self.upper = (199.0 - self.upper if self.upper < 102.0 else 99.0) if sig == -1 else 110.0


def _stub(*, side=0, pending=False, avg=100.0, sig=0):
    calls = []
    state = {"side": side, "pending": pending, "sig": sig}
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=object(), config=cfg, signal_bar_type=cfg.bar_type,
        portfolio=_NS(is_net_long=lambda i: state["side"] == 1, is_net_short=lambda i: state["side"] == -1),
        cache=_NS(orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg)]
                                               if state["side"] and avg is not None else [])),
        _exit_pending=False, _pending_reversal=0, _last_close=None,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_current_side", "_average_entry", "_stop_hit", "_latch_exit", "_reverse_to",
                 "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub.channel = _Channel(state); stub._update = lambda bar: stub.channel.update()
    stub._submit_entry = lambda target, price: calls.append(("enter", target, price))
    return stub, calls, state


_IID = _config().instrument_id


def test_v3_flat_signal_opens_through_sizing_path():
    stub, calls, _ = _stub(sig=1)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", 1, 100.0)]
    stub, calls, _ = _stub(sig=1, pending=True)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == []


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _stub(side=1, avg=100.0, sig=-1)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("close", _IID, True)] and stub._pending_reversal == -1
    _CLS.on_position_closed(stub, None)  # still long: nothing opens
    assert not [c for c in calls if c[0] == "enter"]
    state["side"], state["pending"] = 0, True
    _CLS.on_position_closed(stub, None)  # flat but an order is pending
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_position_closed(stub, None)
    assert _orders(calls)[-1] == ("enter", -1, 100.0) and stub._pending_reversal == 0


def test_v3_percent_stop_latches_reduce_only_close_without_entry():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(side=1, avg=100.0, sig=1)
    _CLS.on_bar(stub, _market_bar(low=100.0 - pct + 0.01, close=100.0 - pct + 1.0))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(low=100.0 - pct, close=100.0 - pct + 1.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True
    stub, calls, _ = _stub(side=-1, avg=100.0, sig=-1)
    _CLS.on_bar(stub, _market_bar(high=100.0 + pct, close=100.0 + pct - 1.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_restart_position_stop_rebuilt_from_average_fill():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(side=1, avg=100.0, sig=0)
    assert stub._exit_pending is False and stub._pending_reversal == 0
    _CLS.on_bar(stub, _market_bar(low=100.0 - pct - 1.0, close=100.0 - pct))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    stub, calls, _ = _stub(side=1, avg=None, sig=0)
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(side=0, pending=True, sig=1)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "enter"]
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls)[-1] == ("enter", 1, 100.0)

if __name__ == "__main__":
    unittest.main()
