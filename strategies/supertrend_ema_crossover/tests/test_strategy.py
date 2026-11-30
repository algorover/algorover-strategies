from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.supertrend_ema_crossover import SupertrendEmaCrossover
from strategies.supertrend_ema_crossover import SupertrendEmaCrossoverConfig
from strategies.supertrend_ema_crossover.strategy import EmaState
from strategies.supertrend_ema_crossover.strategy import SupertrendState
from strategies.supertrend_ema_crossover.strategy import crossover_signal
from strategies.supertrend_ema_crossover.strategy import protective_exit_hit


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


PACKAGE_DIR = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def make_config(**overrides) -> SupertrendEmaCrossoverConfig:
    values = {
        "instrument_id": INSTRUMENT,
        "bar_type": BAR_TYPE,
        "atr_period": 10,
        "factor": 3.0,
        "ema_period": 44,
        "target_fraction": 0.01,
        "stop_fraction": 0.01,
        "warmup_days": 44,
    }
    values.update(overrides)
    return SupertrendEmaCrossoverConfig(**values)


class SupertrendEmaCrossoverTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        strategy = SupertrendEmaCrossover(make_config())
        self.assertEqual(strategy.config.atr_period, 10)
        self.assertEqual(strategy.config.factor, 3.0)
        self.assertEqual(strategy.config.ema_period, 44)
        self.assertEqual(strategy.config.target_fraction, 0.01)
        self.assertEqual(strategy.config.stop_fraction, 0.01)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_DIR / "configs" / "default.json").read_text())
        config = SupertrendEmaCrossoverConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(
            config.warmup_days,
            max(config.atr_period, config.ema_period),
        )

    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        import strategies.supertrend_ema_crossover as package

        exported = [getattr(package, name) for name in package.__all__]
        configs = [item for item in exported if issubclass(item, StrategyConfig)]
        strategies = [item for item in exported if issubclass(item, Strategy)]
        self.assertEqual(configs, [SupertrendEmaCrossoverConfig])
        self.assertEqual(strategies, [SupertrendEmaCrossover])

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("supertrend_ema_crossover")
        self.assertIs(descriptor.strategy_cls, SupertrendEmaCrossover)
        self.assertIs(descriptor.config_cls, SupertrendEmaCrossoverConfig)

    def test_ema_uses_first_close_then_recursive_updates(self) -> None:
        ema = EmaState(3)
        self.assertEqual(ema.update(1.0), 1.0)
        self.assertEqual(ema.update(2.0), 1.5)
        self.assertEqual(ema.update(3.0), 2.25)

    def test_supertrend_preserves_source_direction_sign(self) -> None:
        state = SupertrendState(atr_period=2, factor=1.0)
        self.assertIsNone(state.update(10.0, 9.0, 9.5))
        self.assertEqual(state.update(10.5, 9.5, 10.0), 1)
        self.assertEqual(state.update(13.0, 12.0, 12.5), -1)

    def test_crossover_requires_matching_supertrend_direction(self) -> None:
        self.assertEqual(
            crossover_signal(
                previous_close=99.0,
                previous_ema=100.0,
                close=102.0,
                ema=101.0,
                supertrend_direction=1,
            ),
            "LONG",
        )
        self.assertEqual(
            crossover_signal(
                previous_close=101.0,
                previous_ema=100.0,
                close=98.0,
                ema=99.0,
                supertrend_direction=-1,
            ),
            "SHORT",
        )
        self.assertIsNone(
            crossover_signal(
                previous_close=99.0,
                previous_ema=100.0,
                close=102.0,
                ema=101.0,
                supertrend_direction=-1,
            ),
        )

    def test_protective_exits_cover_long_and_short_levels(self) -> None:
        self.assertTrue(
            protective_exit_hit(
                high=101.0,
                low=100.0,
                entry_reference=100.0,
                is_long=True,
                target_fraction=0.01,
                stop_fraction=0.01,
            ),
        )
        self.assertTrue(
            protective_exit_hit(
                high=101.0,
                low=99.5,
                entry_reference=100.0,
                is_long=False,
                target_fraction=0.01,
                stop_fraction=0.01,
            ),
        )
        self.assertFalse(
            protective_exit_hit(
                high=100.5,
                low=99.5,
                entry_reference=100.0,
                is_long=True,
                target_fraction=0.01,
                stop_fraction=0.01,
            ),
        )

    def test_invalid_warmup_and_exit_fraction_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SupertrendEmaCrossover(make_config(warmup_days=43))
        with self.assertRaises(ValueError):
            SupertrendEmaCrossover(make_config(target_fraction=1.0))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.supertrend_ema_crossover import strategy as _module
from strategies.supertrend_ema_crossover.strategy import SupertrendEmaCrossover as _Strategy
from strategies.supertrend_ema_crossover.strategy import SupertrendEmaCrossoverConfig as _Config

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
    assert event["strategy_slug"] == "supertrend-ema-crossover"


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
    {'stop_fraction': 5e-05},
    {'stop_fraction': 1.0},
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
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1.0 * 61.133 / 100000)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_fraction"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "on_position_closed",
                 *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_LONG_SIG = _NS(ema=100.0, supertrend_direction=1)
_SHORT_SIG = _NS(ema=100.0, supertrend_direction=-1)


def _s(signal=None, prev=(99.0, 99.5), ref=0.0, **kw):
    stub, calls, live = _stub(methods=("_has_pending_orders", "_fill_price"),
                              _entry_reference=ref, **kw)
    stub._previous_close, stub._previous_ema = prev
    stub.config.bar_type = "BT"
    stub.signal = signal or _NS(ema=None, supertrend_direction=None)
    stub._update_signal_state = lambda bar: stub.signal
    return stub, calls, live


def test_flat_crossover_enters():
    stub, calls, _ = _s(signal=_LONG_SIG)
    _Strategy.on_bar(stub, _mbar(close=100.5, high=100.6, low=100.4))
    assert calls == [("enter", _Side.BUY)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=_LONG_SIG, short=True, ref=100.4)
    _Strategy.on_bar(stub, _mbar(close=100.5, high=100.6, low=100.4))
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.5)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.5)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)


def test_source_stop_latches_reduce_only_close_until_flat():
    stub, calls, live = _s(long=True, ref=100.0)
    _Strategy.on_bar(stub, _mbar(high=100.5, low=99.01, close=100.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.5, low=99.0, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.signal = _LONG_SIG
    _Strategy.on_bar(stub, _mbar(close=100.5, high=100.6, low=100.4))
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar(close=100.5, high=100.6, low=100.4))
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_source_stop():
    stub, calls, _ = _s(short=True, ref=100.0)
    _Strategy.on_bar(stub, _mbar(high=101.0, low=99.5, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_reference_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.5, low=198.5, close=199.0))
    assert calls == [] and stub._entry_reference == 200.0
    _Strategy.on_bar(stub, _mbar(high=200.5, low=198.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_LONG_SIG, pending=True)
    _Strategy.on_bar(stub, _mbar(close=100.5, high=100.6, low=100.4))
    assert calls == []


if __name__ == "__main__":
    unittest.main()
