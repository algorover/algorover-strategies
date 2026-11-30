from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.simple_1m_scalper_by_thimblemunch as package
from strategies.simple_1m_scalper_by_thimblemunch.strategy import (
    SimpleOneMinuteScalperStrategy,
)
from strategies.simple_1m_scalper_by_thimblemunch.strategy import (
    SimpleOneMinuteScalperStrategyConfig,
)
from strategies.simple_1m_scalper_by_thimblemunch.strategy import StcCalculator
from strategies.simple_1m_scalper_by_thimblemunch.strategy import signal_direction
from strategies.simple_1m_scalper_by_thimblemunch.strategy import update_trend_state


class SimpleOneMinuteScalperStrategyTests(unittest.TestCase):
    def test_explicit_config_uses_fmz_source_defaults(self):
        config = SimpleOneMinuteScalperStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"
            ),
        )

        self.assertEqual(config.stc_length, 12)
        self.assertEqual(config.fast_length, 26)
        self.assertEqual(config.slow_length, 50)
        self.assertEqual(config.trend_length, 21)
        self.assertEqual(config.trend_multiplier, 3.0)
        self.assertEqual(config.ema_period, 200)

    def test_default_preset_is_loadable_and_internally_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = SimpleOneMinuteScalperStrategyConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            **{
                key: value
                for key, value in values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.slow_length, config.fast_length)
        self.assertGreaterEqual(config.warmup_days * 1440, config.ema_period)
        self.assertFalse(payload["backtest"]["download"])

    def test_trend_state_preserves_source_branch_order(self):
        self.assertEqual(
            update_trend_state(
                close=105.0,
                high_limit=100.0,
                low_limit=90.0,
                previous_ret=95.0,
                previous_position=-1,
            ),
            (100.0, 1),
        )
        self.assertEqual(
            update_trend_state(
                close=85.0,
                high_limit=100.0,
                low_limit=90.0,
                previous_ret=95.0,
                previous_position=1,
            ),
            (90.0, -1),
        )

    def test_signal_direction_preserves_long_and_short_conditions(self):
        common = {
            "trend_ret": 100.0,
            "previous_close": 99.0,
            "previous_trend_ret": 100.0,
        }
        self.assertEqual(
            signal_direction(
                close=101.0,
                ema_value=100.0,
                trend_position=1,
                stc_value=60.0,
                previous_stc=55.0,
                **common,
            ),
            1,
        )
        self.assertEqual(
            signal_direction(
                close=99.0,
                ema_value=100.0,
                trend_position=-1,
                stc_value=40.0,
                previous_stc=45.0,
                trend_ret=100.0,
                previous_close=101.0,
                previous_trend_ret=100.0,
            ),
            -1,
        )
        self.assertEqual(
            signal_direction(
                close=101.0,
                ema_value=100.0,
                trend_position=-1,
                stc_value=60.0,
                previous_stc=55.0,
                **common,
            ),
            0,
        )

    def test_stc_calculator_emits_values_and_resets(self):
        calculator = StcCalculator(length=3, fast_length=2, slow_length=4)
        values = [calculator.update(float(value)) for value in range(1, 12)]
        self.assertIsNone(values[2])
        self.assertIsNotNone(values[-1])

        calculator.reset()
        self.assertIsNone(calculator.update(1.0))

    def test_package_exports_exactly_one_config_and_strategy(self):
        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]

        self.assertEqual(configs, [SimpleOneMinuteScalperStrategyConfig])
        self.assertEqual(strategies, [SimpleOneMinuteScalperStrategy])

    def test_strategy_is_discoverable(self):
        descriptor = resolve_strategy(
            "simple_1m_scalper_by_thimblemunch",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, SimpleOneMinuteScalperStrategy)
        self.assertIs(descriptor.config_cls, SimpleOneMinuteScalperStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.simple_1m_scalper_by_thimblemunch import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.SimpleOneMinuteScalperStrategy
_CFG = _module.SimpleOneMinuteScalperStrategyConfig
_SLUG = "simple-1m-scalper-by-thimblemunch"
_SIZER = "_quantity"
_LEGACY_NOTIONAL = 0.006113
_STOP_PARAMS = ["stop_loss_pct"]
_INVALID = [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"leverage": 0.5}]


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
    stub._update_state = lambda bar: state["sig"]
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
