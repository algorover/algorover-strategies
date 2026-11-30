import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.sma_moving_average_crossover_strategy import (
    SmaMovingAverageCrossoverStrategy,
    SmaMovingAverageCrossoverStrategyConfig,
)
from strategies.sma_moving_average_crossover_strategy.strategy import _CrossoverSignals


class SmaMovingAverageCrossoverStrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_are_preserved_by_explicit_config(self):
        config = SmaMovingAverageCrossoverStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.fast_ma_length, 30)
        self.assertEqual(config.slow_ma_length, 100)

    def test_strict_crosses_match_pine_semantics(self):
        signals = _CrossoverSignals(fast_period=2, slow_period=3)
        outputs = [signals.update(close) for close in (3.0, 2.0, 1.0, 4.0, -4.0)]

        self.assertEqual(outputs[:3], [(False, False)] * 3)
        self.assertEqual(outputs[3], (True, False))
        self.assertEqual(outputs[4], (False, True))

    def test_equal_averages_do_not_emit_a_cross(self):
        signals = _CrossoverSignals(fast_period=1, slow_period=2)

        self.assertEqual(signals.update(1.0), (False, False))
        self.assertEqual(signals.update(1.0), (False, False))
        self.assertEqual(signals.update(1.0), (False, False))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_config = payload["strategy"]
        strategy_config = SmaMovingAverageCrossoverStrategyConfig(
            **{
                **raw_config,
                "instrument_id": InstrumentId.from_str(raw_config["instrument_id"]),
                "bar_type": BarType.from_str(raw_config["bar_type"]),
            },
        )
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(strategy_config.instrument_id), market["instrument_id"])
        self.assertEqual(str(strategy_config.bar_type), market["bar_type"])
        self.assertEqual(strategy_config.bar_type.instrument_id, strategy_config.instrument_id)
        self.assertGreaterEqual(
            strategy_config.warmup_days,
            strategy_config.slow_ma_length + 1,
        )

    def test_local_discovery_resolves_exact_package_exports(self):
        descriptor = resolve_strategy(
            "sma_moving_average_crossover_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(
            descriptor.config_cls,
            SmaMovingAverageCrossoverStrategyConfig,
        )
        self.assertIs(
            descriptor.strategy_cls,
            SmaMovingAverageCrossoverStrategy,
        )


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

from strategies.sma_moving_average_crossover_strategy import strategy as _module  # noqa: E402

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.SmaMovingAverageCrossoverStrategy
_CFG = _module.SmaMovingAverageCrossoverStrategyConfig
_SLUG = "sma-moving-average-crossover-strategy"
_SIZER = "_qty"
_LEGACY_NOTIONAL = 0.01860175
_STOP_PARAMS = ['stop_loss_pct']
_INVALID = [{'order_fraction': 0.05}, {'max_total_exposure_fraction': 1.5}, {'stop_loss_pct': 0.05}, {'stop_loss_pct': 100.0}]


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


# --- V3 behaviour: loss exit latch and restart ---------------------------------------


def _stub(*, long=False, avg=100.0, record=True, pending=False, signal=(False, False), **attrs):
    calls = []
    state = {"long": long, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if long and record else []}
    full = _config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(),
        signal_bar_type=_BarType.from_str(_preset()["strategy"]["bar_type"]),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, **attrs,
    )
    stub._enter = lambda side, price, *a, **k: calls.append(("enter", side))
    stub._signal = signal
    stub._update = lambda bar: stub._signal
    for name in ('on_bar', '_latch_exit', '_stop_hit', '_has_pending'):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


_LONG = (True, False)
_NONE = (False, False)


def test_v3_flat_signal_enters():
    stub, calls, _ = _stub(signal=_LONG)
    stub.on_bar(_market_bar())
    assert calls == [("enter", _Side.BUY)]


def test_v3_stop_loss_from_actual_fill_latches_reduce_only_close():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, state = _stub(long=True, avg=100.0)
    stub.on_bar(_market_bar(low=100.0 - pct + 0.01, high=101.0, close=100.0))
    assert not [c for c in calls if c[0] in ("cancel", "enter")]
    calls.clear()
    stub._signal = _LONG
    stub.on_bar(_market_bar(low=100.0 - pct, high=101.0, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_market_bar())
    assert stub._exit_pending and ("enter", _Side.BUY) not in calls
    state["pending"] = False
    stub.on_bar(_market_bar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    stub.on_bar(_market_bar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_v3_restart_position_rebuilds_stop_from_avg_px_open():
    pct = _preset()["strategy"]["stop_loss_pct"]
    level = 200.0 * (100.0 - pct) / 100.0
    stub, calls, _ = _stub(long=True, avg=200.0)
    stub.on_bar(_market_bar(low=level + 0.5, high=201.0, close=199.0))
    assert not [c for c in calls if c[0] == "cancel"]
    stub.on_bar(_market_bar(low=level, high=201.0, close=199.0))
    assert ("cancel",) in calls and calls[-1] == ("close", True)


def test_v3_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_LONG)
    stub.on_bar(_market_bar())
    assert calls == []


def test_v3_opposite_cross_closes_reduce_only():
    stub, calls, _ = _stub(long=True, avg=100.0, signal=(False, True))
    stub.on_bar(_market_bar())
    assert calls == [("cancel",), ("close", True)] and not stub._exit_pending


if __name__ == "__main__":
    unittest.main()
