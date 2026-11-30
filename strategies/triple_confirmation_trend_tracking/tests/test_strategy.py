import json
import unittest
from datetime import UTC, datetime
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.triple_confirmation_trend_tracking import (
    TripleConfirmationTrendTracking,
    TripleConfirmationTrendTrackingConfig,
)
from strategies.triple_confirmation_trend_tracking.strategy import _Ema, _Rsi


class StrategyTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = TripleConfirmationTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ma_period=52,
            ma_smoothing=10,
            atr_period=9,
            atr_multiplier=3.9,
            rsi_period=6,
            rsi_smoothing=5,
            qqe_factor=3.0,
            qqe_threshold=3.0,
            bb_length=50,
            bb_multiplier=0.35,
            rsi2_period=6,
            rsi2_smoothing=5,
            qqe2_factor=1.61,
            qqe2_threshold=3.0,
            reward_ratio=1.0,
        )
        strategy = TripleConfirmationTrendTracking(config)
        self.assertEqual(strategy.config.ma_period, 52)
        self.assertEqual(strategy.config.reward_ratio, 1.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = TripleConfirmationTrendTrackingConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_exactly_two_concrete_types(self) -> None:
        import strategies.triple_confirmation_trend_tracking as package

        self.assertEqual(
            package.__all__,
            ["TripleConfirmationTrendTracking", "TripleConfirmationTrendTrackingConfig"],
        )

    def test_ema_uses_complete_simple_average_seed(self) -> None:
        ema = _Ema(3)
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertEqual(ema.update(3.0), 2.0)
        self.assertEqual(ema.update(4.0), 3.0)

    def test_rsi_direction(self) -> None:
        rising = _Rsi(3)
        falling = _Rsi(3)
        rising_value = falling_value = None
        for value in (1.0, 2.0, 3.0, 4.0):
            rising_value = rising.update(value)
        for value in (4.0, 3.0, 2.0, 1.0):
            falling_value = falling.update(value)
        self.assertEqual(rising_value, 100.0)
        self.assertEqual(falling_value, 0.0)

    def test_source_session_uses_utc_bar_open(self) -> None:
        to_ns = lambda hour, minute: int(
            datetime(2026, 1, 1, hour, minute, tzinfo=UTC).timestamp() * 1_000_000_000
        )
        check = TripleConfirmationTrendTracking._in_source_session
        self.assertFalse(check(to_ns(9, 15)))
        self.assertTrue(check(to_ns(9, 16)))
        self.assertTrue(check(to_ns(11, 59)))
        self.assertFalse(check(to_ns(12, 0)))

    def test_exit_prices_preserve_source_reward_math(self) -> None:
        config = TripleConfirmationTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            reward_ratio=2.0,
        )
        strategy = TripleConfirmationTrendTracking(config)
        strategy._set_exit_prices(100.0, 90.0, OrderSide.BUY)
        self.assertEqual(strategy._target_price, 120.0)
        strategy._set_exit_prices(100.0, 110.0, OrderSide.SELL)
        self.assertEqual(strategy._target_price, 80.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.triple_confirmation_trend_tracking import strategy as _module
from strategies.triple_confirmation_trend_tracking.strategy import TripleConfirmationTrendTracking as _Strategy
from strategies.triple_confirmation_trend_tracking.strategy import TripleConfirmationTrendTrackingConfig as _Config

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
    assert event["strategy_slug"] == "triple-confirmation-trend-tracking"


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
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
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
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- reversal, stop, restart and latch behaviour -----------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=10**18)


def _sig(side=None, stop=95.0):
    return {"side": side, "stop": stop, "close": 100.0, "in_session": True}


def _stub(*, long=False, short=False, pending=False, stop=None, target=None, signal=None):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=100.0)] if (long or short) else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, reward_ratio=1.0),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None, _last_entry_side=None,
        _stop_price=stop, _target_price=target, signal=signal,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _qty=lambda price: 1.0,
        submit_order=lambda order: calls.append(("enter", order)),
        order_factory=_NS(market=lambda instrument_id, order_side, quantity: order_side),
    )
    stub._advance = lambda bar: stub.signal
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_stage", "_enter", "_set_exit_prices",
                 "_close_position", "on_position_closed"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters_and_records_source_stop():
    stub, calls, _ = _stub(signal=_sig(_Side.BUY, 95.0))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY)]
    assert stub._stop_price == 95.0 and stub._target_price == 105.0


def test_source_stop_latches_reduce_only_close_until_flat():
    stub, calls, live = _stub(long=True, stop=95.0, target=110.0, signal=_sig())
    _Strategy.on_bar(stub, _mbar(low=95.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.signal = _sig(_Side.BUY)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and _entries(calls) == [("enter", _Side.BUY)]


def test_short_stop_boundary():
    stub, calls, _ = _stub(short=True, stop=105.0, target=90.0, signal=_sig())
    _Strategy.on_bar(stub, _mbar(high=104.99))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_recorded_stop_is_closed():
    stub, calls, _ = _stub(long=True, signal=_sig())
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_target_closes_reduce_only():
    stub, calls, _ = _stub(long=True, stop=90.0, target=101.0, signal=_sig())
    _Strategy.on_bar(stub, _mbar(high=101.0))
    assert calls == [("close", True)] and stub._stop_price is None


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, stop=110.0, target=80.0, signal=_sig(_Side.BUY, 95.0))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0, 95.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still short -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0, 95.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0, 95.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert _entries(calls) == [("enter", _Side.BUY)] and stub._stop_price == 95.0


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True, stop=90.0, target=120.0, signal=_sig(_Side.BUY))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_sig(_Side.BUY))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
