from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.sma_ichimoku_volume.strategy import _DisplacedValue
from strategies.sma_ichimoku_volume.strategy import SmaIchimokuVolumeStrategyConfig
from strategies.sma_ichimoku_volume.strategy import entry_signal


class SignalTests(unittest.TestCase):
    def test_long_requires_cross_price_filters_and_volume(self) -> None:
        self.assertEqual(
            entry_signal(
                previous_short_sma=99.0,
                previous_long_sma=100.0,
                short_sma=101.0,
                long_sma=100.0,
                close=110.0,
                displaced_senkou_a=105.0,
                displaced_senkou_b=104.0,
                volume=12.0,
                volume_sma=10.0,
            ),
            "LONG",
        )

    def test_short_requires_cross_price_filters_and_volume(self) -> None:
        self.assertEqual(
            entry_signal(
                previous_short_sma=101.0,
                previous_long_sma=100.0,
                short_sma=99.0,
                long_sma=100.0,
                close=90.0,
                displaced_senkou_a=95.0,
                displaced_senkou_b=96.0,
                volume=12.0,
                volume_sma=10.0,
            ),
            "SHORT",
        )

    def test_equal_volume_does_not_confirm_a_cross(self) -> None:
        self.assertIsNone(
            entry_signal(
                previous_short_sma=99.0,
                previous_long_sma=100.0,
                short_sma=101.0,
                long_sma=100.0,
                close=110.0,
                displaced_senkou_a=105.0,
                displaced_senkou_b=104.0,
                volume=10.0,
                volume_sma=10.0,
            )
        )


class DisplacementTests(unittest.TestCase):
    def test_returns_value_from_exact_history_offset(self) -> None:
        displaced = _DisplacedValue(displacement=2)
        self.assertIsNone(displaced.update(10.0))
        self.assertIsNone(displaced.update(20.0))
        self.assertEqual(displaced.update(30.0), 10.0)
        self.assertEqual(displaced.update(40.0), 20.0)


class ConfigurationTests(unittest.TestCase):
    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = SmaIchimokuVolumeStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"
            ),
            short_sma_period=14,
            long_sma_period=21,
            volume_sma_period=20,
            tenkan_period=9,
            kijun_period=26,
            senkou_b_period=52,
            displacement=26,
        )
        self.assertEqual(config.short_sma_period, 14)
        self.assertEqual(config.long_sma_period, 21)
        self.assertEqual(config.volume_sma_period, 20)
        self.assertEqual(config.tenkan_period, 9)
        self.assertEqual(config.kijun_period, 26)
        self.assertEqual(config.senkou_b_period, 52)
        self.assertEqual(config.displacement, 26)

    def test_recommended_preset_is_loadable_and_internally_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        config = SmaIchimokuVolumeStrategyConfig(**preset["strategy"])
        market = preset["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        required_hours = config.senkou_b_period + config.displacement
        self.assertGreaterEqual(config.warmup_days * 24, required_hours)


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

from strategies.sma_ichimoku_volume import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.SmaIchimokuVolumeStrategy
_CFG = _module.SmaIchimokuVolumeStrategyConfig
_SLUG = "sma-ichimoku-volume"
_SIZER = "_qty"
_LEGACY_NOTIONAL = 0.1860175
_STOP_PARAMS = ['stop_loss_pct']
_INVALID = [{'order_fraction': 0.3}, {'max_total_exposure_fraction': 1.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}]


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


# --- V3 behaviour: stop latch, close-first reversal, restart -------------------------


def _flip_stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__},
                 "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        signal_bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, price, *a, **k: calls.append(("enter", side))
    stub._signal = signal
    stub._advance = lambda bar, trade=True: stub._signal
    stub._update_signal = lambda bar: stub._signal
    for name in ('on_bar', '_flip_or_enter', 'on_position_closed', '_latch_exit', '_stop_hit', '_is_flat', '_has_pending'):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


_LONG = "LONG"
_SHORT = "SHORT"
_NONE = None


def test_v3_flat_signal_enters():
    stub, calls, _ = _flip_stub(signal=_LONG)
    stub.on_bar(_market_bar())
    assert calls == [("enter", _Side.BUY)]


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _flip_stub(short=True, signal=_LONG)
    stub.on_bar(_market_bar())
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)


def test_v3_stop_loss_from_actual_fill_latches_reduce_only_close():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, state = _flip_stub(long=True, avg=100.0, signal=_NONE)
    stub.on_bar(_market_bar(low=100.0 - pct + 0.01, high=101.0, close=100.0))
    assert calls == []
    stub._signal = _LONG
    stub.on_bar(_market_bar(low=100.0 - pct, high=101.0, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    stub.on_bar(_market_bar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_market_bar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_short_stop_loss():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _flip_stub(short=True, avg=100.0, signal=_NONE)
    stub.on_bar(_market_bar(high=100.0 + pct, low=99.0, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_v3_restart_position_without_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, record=False, signal=_NONE)
    stub.on_bar(_market_bar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_restart_position_rebuilds_stop_from_avg_px_open():
    pct = _preset()["strategy"]["stop_loss_pct"]
    level = 200.0 * (100.0 - pct) / 100.0
    stub, calls, _ = _flip_stub(long=True, avg=200.0, signal=_NONE)
    stub.on_bar(_market_bar(low=level + 0.5, high=201.0, close=199.0))
    assert calls == []
    stub.on_bar(_market_bar(low=level, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_v3_pending_order_blocks_entry():
    stub, calls, _ = _flip_stub(pending=True, signal=_LONG)
    stub.on_bar(_market_bar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
