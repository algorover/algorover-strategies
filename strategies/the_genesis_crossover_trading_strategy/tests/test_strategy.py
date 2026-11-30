import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.the_genesis_crossover_trading_strategy import GenesisCrossover
from strategies.the_genesis_crossover_trading_strategy import GenesisCrossoverConfig


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class GenesisCrossoverTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self):
        config = GenesisCrossoverConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            fast_ema_length=20,
            slow_ema_length=50,
            profit_ticks=10,
            loss_ticks=2,
        )
        strategy = GenesisCrossover(config)
        self.assertEqual(strategy.config.fast_ema_length, 20)
        self.assertEqual(strategy.config.slow_ema_length, 50)
        self.assertEqual(strategy.config.profit_ticks, 10)
        self.assertEqual(strategy.config.loss_ticks, 2)

    def test_cross_signals_preserve_source_direction(self):
        self.assertEqual(
            GenesisCrossover._cross_signals(99.0, 100.0, 101.0, 100.0),
            (True, False),
        )
        self.assertEqual(
            GenesisCrossover._cross_signals(101.0, 100.0, 99.0, 100.0),
            (False, True),
        )
        self.assertEqual(
            GenesisCrossover._cross_signals(None, None, 101.0, 100.0),
            (False, False),
        )

    def test_short_exit_levels_use_source_tick_offsets(self):
        self.assertEqual(
            GenesisCrossover._short_exit_levels(100.0, 0.5, 10, 2),
            (95.0, 101.0),
        )

    def test_default_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = GenesisCrossoverConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            fast_ema_length=strategy_payload["fast_ema_length"],
            slow_ema_length=strategy_payload["slow_ema_length"],
            profit_ticks=strategy_payload["profit_ticks"],
            loss_ticks=strategy_payload["loss_ticks"],
            warmup_days=strategy_payload["warmup_days"],
        )
        self.assertLess(config.fast_ema_length, config.slow_ema_length)
        self.assertGreaterEqual(config.warmup_days, config.slow_ema_length)
        self.assertEqual(
            str(config.bar_type.instrument_id),
            str(config.instrument_id),
        )
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_package_exports_and_discovery(self):
        import strategies.the_genesis_crossover_trading_strategy as package

        self.assertEqual(
            package.__all__,
            ["GenesisCrossover", "GenesisCrossoverConfig"],
        )
        descriptor = resolve_strategy(
            "the_genesis_crossover_trading_strategy",
        )
        self.assertIs(descriptor.strategy_cls, GenesisCrossover)
        self.assertIs(descriptor.config_cls, GenesisCrossoverConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.the_genesis_crossover_trading_strategy import strategy as _module
from strategies.the_genesis_crossover_trading_strategy.strategy import GenesisCrossover as _Strategy
from strategies.the_genesis_crossover_trading_strategy.strategy import GenesisCrossoverConfig as _Config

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
    assert event["strategy_slug"] == "the-genesis-crossover-trading-strategy"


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
    {'order_fraction': 0.05},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(1 * 1860.175 / 100000)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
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


_LONG, _SHORT, _NONE = (True, False), (False, True), (False, False)


def _s(signal=_NONE, **kw):
    stub, calls, live = _stub(methods=("_stop_hit", "_capture_short_entry_price", "_short_exit_hit"),
                              _short_entry_price=None, **kw)
    stub.instrument = _NS(price_increment=_NS(as_double=lambda: 0.01))
    stub._short_exit_levels = _Strategy._short_exit_levels
    stub.signal = signal
    stub.advanced = 0

    def advance(close):
        stub.advanced += 1
        return stub.signal

    stub._advance = advance
    return stub, calls, live


def test_flat_signal_enters_both_sides():
    stub, calls, _ = _s(signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    stub2, calls2, _ = _s(signal=_SHORT)
    _Strategy.on_bar(stub2, _mbar())
    assert calls == [("enter", _Side.BUY)] and calls2 == [("enter", _Side.SELL)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(signal=_LONG, long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=_LONG, short=True)
    _Strategy.on_bar(stub, _mbar(high=100.01, low=99.95))
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())  # flat but an order is pending -> no entry
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)


def test_source_short_tick_stop_closes_reduce_only():
    stub, calls, _ = _s(signal=_LONG, short=True)
    _Strategy.on_bar(stub, _mbar(high=100.02, low=99.95))
    assert calls == [("close", True)] and stub._deferred_entry is None and stub.advanced == 0


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=100.5, low=90.01))
    assert calls == []
    stub.signal = _LONG
    _Strategy.on_bar(stub, _mbar(high=100.5, low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_percent_stop_at_exact_boundary():
    stub, calls, _ = _s(short=True, avg=100.0)
    assert _Strategy._stop_hit(stub, _mbar(high=109.99), is_long=False) is False
    assert _Strategy._stop_hit(stub, _mbar(high=110.0), is_long=False) is True


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.5, low=180.01, close=200.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.5, low=180.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_short_uses_actual_entry_for_tick_exits():
    stub, calls, _ = _s(short=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.01, low=199.95, close=200.0))
    assert calls == [] and stub._short_entry_price == 200.0
    _Strategy.on_bar(stub, _mbar(high=200.02, low=199.95, close=200.0))
    assert calls == [("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_LONG, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
