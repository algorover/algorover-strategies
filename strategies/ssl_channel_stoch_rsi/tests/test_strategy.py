from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.ssl_channel_stoch_rsi as strategy_package
from strategies.ssl_channel_stoch_rsi.strategy import _ChannelSignal
from strategies.ssl_channel_stoch_rsi.strategy import _SignalValues
from strategies.ssl_channel_stoch_rsi.strategy import _SslChannelState
from strategies.ssl_channel_stoch_rsi.strategy import _StochRsiState
from strategies.ssl_channel_stoch_rsi.strategy import SslChannelStochRsi
from strategies.ssl_channel_stoch_rsi.strategy import SslChannelStochRsiConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class PackageContractTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        exported = [getattr(strategy_package, name) for name in strategy_package.__all__]
        configs = [
            value
            for value in exported
            if isinstance(value, type)
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in exported
            if isinstance(value, type)
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(len(configs), 1)
        self.assertEqual(len(strategies), 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        document = json.loads((PACKAGE_ROOT / "configs/default.json").read_text())
        strategy_values = document["strategy"]
        config = SslChannelStochRsiConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days * 24 * 12, config.channel1_length)
        self.assertEqual(document["backtest"]["markets"][0]["bar_type"], strategy_values["bar_type"])

    def test_metadata_preserves_version_and_source_timeframe(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())

        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(marketplace["markets"]["timeframes"], ["5-minute"])


class SourceBehaviorTests(unittest.TestCase):
    def test_source_defaults_construct(self) -> None:
        config = SslChannelStochRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-5-MINUTE-LAST-EXTERNAL"),
        )

        strategy = SslChannelStochRsi(config)

        self.assertEqual(config.channel1_length, 200)
        self.assertEqual(config.channel2_length, 20)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.stochastic_length, 14)
        self.assertEqual(config.k_smoothing, 3)
        self.assertEqual(config.d_smoothing, 3)
        self.assertEqual(config.order_fraction, 0.01223)
        self.assertEqual(config.take_profit_percent, 10000.0)
        self.assertEqual(config.stop_loss_percent, 10000.0)
        self.assertFalse(config.use_wicks)
        self.assertIsNotNone(strategy)

    def test_ssl_state_persists_between_threshold_crossings(self) -> None:
        state = _SslChannelState(2)

        self.assertEqual(state.update(11.0, 9.0, 10.0, False).state, None)
        self.assertEqual(state.update(12.0, 10.0, 13.0, False).state, 1)
        unchanged = state.update(12.0, 10.0, 11.0, False)
        self.assertEqual(unchanged.state, 1)
        self.assertEqual(unchanged.previous_state, 1)
        reversed_signal = state.update(11.0, 9.0, 8.0, False)
        self.assertEqual(reversed_signal, _ChannelSignal(-1, 1))

    def test_wicks_change_channel_comparison_source(self) -> None:
        close_state = _SslChannelState(2)
        wick_state = _SslChannelState(2)
        close_state.update(11.0, 9.0, 10.0, False)
        wick_state.update(11.0, 9.0, 10.0, True)

        self.assertIsNone(close_state.update(13.0, 9.0, 10.0, False).state)
        self.assertEqual(wick_state.update(13.0, 9.0, 10.0, True).state, 1)

    def test_stochastic_rsi_observes_source_warmup(self) -> None:
        state = _StochRsiState(2, 2, 2, 2)
        outputs = [state.update(value) for value in (10.0, 11.0, 10.0, 12.0, 11.0, 13.0)]

        self.assertEqual(outputs[:4], [(None, None)] * 4)
        self.assertIsNotNone(outputs[4][0])
        self.assertIsNone(outputs[4][1])
        self.assertIsNotNone(outputs[5][0])
        self.assertIsNotNone(outputs[5][1])

    def test_channel_one_bypasses_stochastic_filter(self) -> None:
        values = _SignalValues(
            _ChannelSignal(1, -1),
            _ChannelSignal(-1, -1),
            90.0,
            90.0,
        )

        self.assertEqual(SslChannelStochRsi._signal_side(values), OrderSide.BUY)

    def test_channel_two_requires_both_stochastic_lines(self) -> None:
        long_values = _SignalValues(
            _ChannelSignal(1, 1),
            _ChannelSignal(1, -1),
            19.0,
            18.0,
        )
        rejected = _SignalValues(
            _ChannelSignal(1, 1),
            _ChannelSignal(1, -1),
            19.0,
            20.0,
        )

        self.assertEqual(SslChannelStochRsi._signal_side(long_values), OrderSide.BUY)
        self.assertIsNone(SslChannelStochRsi._signal_side(rejected))

    def test_short_direction_and_strict_thresholds(self) -> None:
        short_values = _SignalValues(
            _ChannelSignal(1, 1),
            _ChannelSignal(-1, 1),
            81.0,
            82.0,
        )
        at_threshold = _SignalValues(
            _ChannelSignal(1, 1),
            _ChannelSignal(-1, 1),
            80.0,
            82.0,
        )

        self.assertEqual(SslChannelStochRsi._signal_side(short_values), OrderSide.SELL)
        self.assertIsNone(SslChannelStochRsi._signal_side(at_threshold))

    def test_percentage_exit_levels_preserve_default_disabled_behavior(self) -> None:
        long_levels = SslChannelStochRsi._exit_levels(OrderSide.BUY, 100.0, 10000.0, 10000.0)
        short_levels = SslChannelStochRsi._exit_levels(OrderSide.SELL, 100.0, 10000.0, 10000.0)

        self.assertEqual(long_levels, (-9900.0, 10100.0))
        self.assertEqual(short_levels, (10100.0, -9900.0))


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.ssl_channel_stoch_rsi import strategy as _module
from strategies.ssl_channel_stoch_rsi.strategy import SslChannelStochRsi as _Strategy
from strategies.ssl_channel_stoch_rsi.strategy import SslChannelStochRsiConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ssl-channel-stoch-rsi"


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType as _BarType
    from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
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
    assert event["strategy_slug"] == _SLUG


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


@pytest.mark.parametrize("overrides", [{'order_fraction': 0.02}, {'max_total_exposure_fraction': 1.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}, {'stop_loss_percent': 0.005}])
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.01223)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('stop_loss_pct', 'stop_loss_percent'):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and reversal ------------------------------------------------------

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(methods, *, long=False, short=False, avg=100.0, record=True, pending=False,
          qty=1.0, **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: qty))]
             if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
                      is_flat=lambda i: not (state["long"] or state["short"])),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None,
    )
    for key, value in attrs.items():
        setattr(stub, key, value)
    stub._enter = lambda side, price, *a, **k: calls.append(("enter", side))
    for name in methods:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


_METHODS = ("_risk_exit_hit", "_exit_touched", "_clear_exit_levels", "_apply_signal", "_flip",
            "on_position_closed", "_latch_exit", "_is_flat", "_has_pending", "on_bar")


def _mk(**kw):
    attrs = dict(_stop_price=None, _take_profit_price=None)
    attrs.update(kw)
    return _stub(_METHODS, **attrs)


def _run(stub, direction, bar=None):
    stub._update = lambda b: None
    stub._signal_side = lambda values: {1: _Side.BUY, -1: _Side.SELL}.get(direction)
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters():
    stub, calls, _ = _mk()
    _run(stub, -1)
    assert calls == [("enter", _Side.SELL)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _mk(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _mk(long=True, avg=100.0, _stop_price=-9900.0, _take_profit_price=10100.0)
    _run(stub, 0, _vbar(low=95.01))
    assert calls == []
    _run(stub, 1, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_loss():
    stub, calls, _ = _mk(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_source_percentage_exit_still_closes():
    stub, calls, _ = _mk(long=True, avg=100.0, _stop_price=99.5, _take_profit_price=110.0)
    _run(stub, 0, _vbar(low=99.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _mk(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_uses_avg_px_open():
    stub, calls, _ = _mk(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=190.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, 0, _vbar(low=190.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _mk(pending=True)
    _run(stub, 1)
    assert calls == []
