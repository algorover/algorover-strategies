import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sma_macd_stoch_adx_stdev_bracket_flip import (
    SmaMacdStochAdxStdevBracketFlip,
    SmaMacdStochAdxStdevBracketFlipConfig,
)


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1200.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = SmaMacdStochAdxStdevBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            short_sma_length=3,
            long_sma_length=5,
            sma200_length=20,
            macd_fast=5,
            macd_slow=8,
            macd_signal=3,
            stoch_k_length=5,
            stoch_d_length=2,
            adx_length=5,
            adx_smooth=5,
            volatility_lookback=8,
            sma200_rising_bars=3,
        )
        self.strategy = SmaMacdStochAdxStdevBracketFlip(self.config)

    def test_config_defaults(self) -> None:
        self.assertEqual(self.config.adx_threshold, 25.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(260):
            drift = 80.0 if index % 3 else -40.0
            close += drift
            bar = _bar(
                self.bar_type,
                open_=close - 20.0,
                high=close + 120.0,
                low=close - 120.0,
                close=close,
                ts=(index + 1) * 3_600_000_000_000,
            )
            result = self.strategy._advance(bar, trade=False)
        self.assertIsNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType as _MethodType, SimpleNamespace as _NS  # noqa: E402
from unittest.mock import patch as _patch  # noqa: E402

import pytest as _pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide as _Side  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.sma_macd_stoch_adx_stdev_bracket_flip import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.SmaMacdStochAdxStdevBracketFlip
_CFG = _module.SmaMacdStochAdxStdevBracketFlipConfig
_SLUG = "sma-macd-stoch-adx-stdev-bracket-flip"
_SIZER = "_qty"
_LEGACY_NOTIONAL = 0.3
_STOP_PARAMS = []
_INVALID = [{'order_fraction': 0.5}, {'max_total_exposure_fraction': 1.5, 'order_fraction': 0.3}, {'leverage': 0.5}]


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


# --- V3 behaviour: bracket latch and restart -----------------------------------------


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None, closes=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        signal_bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _vol_stop=0.0, _vol_take=0.0,
        _closes=list(closes if closes is not None else [99.0, 101.0] * 10),
    )
    stub._enter = lambda side, price: calls.append(("enter", side))
    stub._signal = signal
    stub._advance = lambda bar, trade=True: stub._signal
    for name in ("on_bar", "_restore_bracket", "_arm_bracket", "_latch_exit", "_clear_bracket", "_has_pending"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


_LONG = {"long": True, "short": False, "stdev": 1.0}
_SHORT = {"long": False, "short": True, "stdev": 1.0}


def test_v3_flat_signal_enters_with_stdev_bracket():
    stub, calls, _ = _stub(signal=_LONG)
    stub.on_bar(_market_bar(high=101.0, low=99.0))
    assert calls == [("enter", _Side.BUY)]
    assert stub._vol_stop == _pytest.approx(99.0) and stub._vol_take == _pytest.approx(103.0)


def test_v3_no_entry_while_in_position():
    stub, calls, _ = _stub(short=True, signal=_LONG)
    stub._vol_stop, stub._vol_take = 110.0, 90.0
    stub.on_bar(_market_bar())
    assert calls == []


def test_v3_bracket_stop_latches_reduce_only_close():
    stub, calls, state = _stub(long=True)
    stub._vol_stop, stub._vol_take = 97.0, 105.0
    stub.on_bar(_market_bar(low=97.01, high=104.9))
    assert calls == []
    stub._signal = _LONG
    stub.on_bar(_market_bar(low=97.0, high=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_market_bar())
    assert stub._exit_pending and ("enter", _Side.BUY) not in calls
    state["pending"] = False
    stub.on_bar(_market_bar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_short_bracket_stop():
    stub, calls, _ = _stub(short=True)
    stub._vol_stop, stub._vol_take = 103.0, 95.0
    stub.on_bar(_market_bar(high=103.0, low=99.0))
    assert calls == [("cancel",), ("close", True)]


def test_v3_restart_rebuilds_bracket_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)  # stdev of the closes is 1.0
    stub.on_bar(_market_bar(low=198.5, high=201.0, close=199.0))
    assert calls == [] and stub._vol_stop == _pytest.approx(198.0)
    stub.on_bar(_market_bar(low=198.0, high=200.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


@_pytest.mark.parametrize("kwargs", [{"record": False}, {"closes": [100.0]}])
def test_v3_restart_without_rebuildable_bracket_is_closed(kwargs):
    stub, calls, _ = _stub(long=True, **kwargs)
    stub.on_bar(_market_bar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_SHORT)
    stub.on_bar(_market_bar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
