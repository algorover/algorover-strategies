import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rsi_dynamic_position_averaging import (
    RsiDynamicPositionAveraging,
    RsiDynamicPositionAveragingConfig,
)
from strategies.rsi_dynamic_position_averaging.strategy import (
    entry_multipliers,
    take_profit_reached,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_construct(self):
        config = RsiDynamicPositionAveragingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            rsi_length=14,
            oversold_threshold=30.0,
            profit_target_pct=0.5,
            order_fraction=0.05,
        )
        strategy = RsiDynamicPositionAveraging(config)
        self.assertEqual(strategy.config.rsi_length, 14)
        self.assertEqual(strategy.config.order_fraction, 0.05)

    def test_entry_levels_are_distinct_and_ordered(self):
        self.assertEqual(entry_multipliers(100.0, None, 0), (1,))
        self.assertEqual(entry_multipliers(99.5, 100.0, 0), ())
        self.assertEqual(entry_multipliers(99.49, 100.0, 0), (2,))
        self.assertEqual(entry_multipliers(98.99, 100.0, 0), (2, 4))
        self.assertEqual(entry_multipliers(98.99, 100.0, 1), (4,))
        self.assertEqual(entry_multipliers(98.0, 100.0, 2), ())

    def test_profit_target_uses_average_entry_and_close(self):
        self.assertTrue(take_profit_reached(100.5, 100.0, 0.5))
        self.assertFalse(take_profit_reached(100.49, 100.0, 0.5))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = RsiDynamicPositionAveragingConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            rsi_length=strategy_values["rsi_length"],
            oversold_threshold=strategy_values["oversold_threshold"],
            profit_target_pct=strategy_values["profit_target_pct"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(
            payload["backtest"]["markets"][0]["bar_type"],
            str(config.bar_type),
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.rsi_dynamic_position_averaging import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.RsiDynamicPositionAveraging
_CFG = _module.RsiDynamicPositionAveragingConfig
_SLUG = "rsi-dynamic-position-averaging"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.05
_STOP_PARAMS = ["stop_loss_pct"]
_INVALID = [{'order_fraction': 0.07}, {'max_total_exposure_fraction': 1.5}, {'leverage': 0.5}, {'stop_loss_pct': 0.05}]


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
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.05)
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


def _leg(stub, multiplier, prior=(), *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._quantity(stub, 100.0, float(multiplier), tuple(prior))
    kwargs = {"exclude_order_ids": tuple(k for k, _ in prior)} if prior else {}
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0, **kwargs)
    return result


def test_v3_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    base = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    # 1x and 2x legs filled: the 4x leg is the last allowed one (7 x 0.05 = 0.35 <= 0.42).
    quantity = _leg(stub, 4, gross=3 * base)
    assert float(quantity) == _pytest.approx(4 * base / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    # A further 4x leg on top of the full cycle exceeds the envelope.
    assert _leg(stub, 4, gross=7 * base) is None
    event = _event(capsys)
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_v3_same_bar_legs_count_earlier_leg_as_reserved(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    base = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    cfg.max_equivalent_leverage = 0.30
    equity = cfg.initial_capital
    # Without the same-bar 2x leg the 4x leg would fit (0.05 + 0.20 <= 0.30).
    assert _leg(stub, 4, equity=equity, gross=base) is not None
    _event(capsys)
    # Counting the same-bar 2x leg (0.05 + 0.10 + 0.20 > 0.30) rejects it.
    assert _leg(stub, 4, [("O-2x", 2 * base)], equity=equity, gross=base) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _stub(*, long=False, pending=False, avg=100.0, rsi=0.2, initial=None, level=0, ready=True):
    calls = []
    state = {"long": long, "pending": pending}
    cfg = _config()
    stub = _NS(
        id="S-1", instrument=_NS(multiplier=1.0), config=cfg,
        portfolio=_NS(is_net_long=lambda i: state["long"]),
        cache=_NS(orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: [],
                  positions_open=lambda **kw: ([_NS(avg_px_open=avg, quantity=_value(1.0))]
                                               if state["long"] and avg is not None else [])),
        _rsi=_NS(update_raw=lambda v: None, initialized=ready, value=rsi),
        _exit_pending=False, _initial_entry_price=initial, _completed_level=level,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
    )
    for name in ("_latch_exit", "_has_pending", "_average_entry_price", "_reset_cycle"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    stub._submit_entry = lambda price, m, prior=None: calls.append(("enter", m, prior))
    return stub, calls, state


_IID = _config().instrument_id


def test_v3_same_bar_additions_share_one_prior_leg_list():
    stub, calls, _ = _stub(long=True, avg=100.0, initial=100.0)
    _CLS.on_bar(stub, _market_bar(close=98.9, low=98.8))
    enters = [c for c in calls if c[0] == "enter"]
    assert [c[1] for c in enters] == [2, 4] and enters[0][2] is enters[1][2]
    assert stub._completed_level == 2


def test_v3_flat_entry_and_no_additions_without_cycle_state():
    stub, calls, _ = _stub()
    _CLS.on_bar(stub, _market_bar())
    assert _orders(calls) == [("enter", 1, None)] and stub._initial_entry_price == 100.0
    stub, calls, _ = _stub(long=True, avg=100.0, initial=None)
    _CLS.on_bar(stub, _market_bar(close=98.0, low=97.9))
    assert _orders(calls) == []


def test_v3_percent_stop_latches_reduce_only_close():
    stub, calls, _ = _stub(long=True, avg=100.0, initial=100.0, level=2)
    _CLS.on_bar(stub, _market_bar(close=93.0, low=92.01))
    assert _orders(calls) == []
    _CLS.on_bar(stub, _market_bar(close=93.0, low=92.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]
    assert stub._exit_pending is True and stub._initial_entry_price is None


def test_v3_restart_position_stop_rebuilt_from_average_fill():
    stub, calls, _ = _stub(long=True, avg=100.0, initial=None, ready=False)
    _CLS.on_bar(stub, _market_bar(close=91.5, low=91.0))
    assert _orders(calls) == [("cancel", _IID), ("close", _IID, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS.on_bar(stub, _market_bar())
    assert stub._exit_pending is False
    assert _orders(calls)[-1] == ("enter", 1, None)

if __name__ == "__main__":
    unittest.main()
