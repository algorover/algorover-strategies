import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.sma_ema_short_term import SmaEmaShortTerm
from strategies.sma_ema_short_term import SmaEmaShortTermConfig


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = SmaEmaShortTermConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.strategy = SmaEmaShortTerm(self.config)

    def test_source_defaults_construct_explicitly(self) -> None:
        self.assertEqual(self.config.sma_length, 20)
        self.assertEqual(self.config.ema_length, 21)
        self.assertEqual(self.config.stop_loss_pct, 1.0)
        self.assertEqual(self.config.take_profit_pct, 2.0)

    def test_crossovers_preserve_signal_direction(self) -> None:
        long_signal = short_signal = False
        for close in [100.0] * 25 + [102.0, 104.0, 106.0, 108.0]:
            long_signal, short_signal = self.strategy._advance_close(close)
            if long_signal:
                break
        self.assertTrue(long_signal)
        self.assertFalse(short_signal)

        for close in [90.0] * 30:
            long_signal, short_signal = self.strategy._advance_close(close)
            if short_signal:
                break
        self.assertFalse(long_signal)
        self.assertTrue(short_signal)

    def test_close_relative_brackets(self) -> None:
        self.strategy._set_brackets(reference_close=100.0, long=True)
        self.assertEqual(self.strategy._stop_price, 99.0)
        self.assertEqual(self.strategy._take_profit_price, 102.0)
        self.assertTrue(self.strategy._bracket_hit(long=True, high=102.0, low=100.0))

        self.strategy._set_brackets(reference_close=100.0, long=False)
        self.assertEqual(self.strategy._stop_price, 101.0)
        self.assertEqual(self.strategy._take_profit_price, 98.0)
        self.assertTrue(self.strategy._bracket_hit(long=False, high=100.0, low=98.0))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_config = payload["strategy"]
        loaded = SmaEmaShortTermConfig(
            instrument_id=InstrumentId.from_str(strategy_config["instrument_id"]),
            bar_type=BarType.from_str(strategy_config["bar_type"]),
            sma_length=strategy_config["sma_length"],
            ema_length=strategy_config["ema_length"],
            stop_loss_pct=strategy_config["stop_loss_pct"],
            take_profit_pct=strategy_config["take_profit_pct"],
            warmup_days=strategy_config["warmup_days"],
        )
        self.assertEqual(loaded.instrument_id, loaded.bar_type.instrument_id)
        self.assertGreaterEqual(loaded.warmup_days, max(loaded.sma_length, loaded.ema_length))

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy("sma_ema_short_term")
        self.assertIs(descriptor.strategy_cls, SmaEmaShortTerm)
        self.assertIs(descriptor.config_cls, SmaEmaShortTermConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.sma_ema_short_term import strategy as _module
from strategies.sma_ema_short_term.strategy import SmaEmaShortTerm as _Strategy
from strategies.sma_ema_short_term.strategy import SmaEmaShortTermConfig as _Config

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
        result = _Strategy._quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "sma-ema-short-term"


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
    {'entry_stop_loss_pct': 0.05},
    {'entry_stop_loss_pct': 100.0},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["entry_stop_loss_pct"]["constraints"]["minimum"] > 0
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


def _s(signal=(False, False), **kw):
    stub, calls, live = _stub(methods=("_stop_hit", "_bracket_hit", "_set_brackets", "_clear_brackets"),
                              _stop_price=0.0, _take_profit_price=0.0, **kw)
    stub._advance_close = lambda close: stub.signal
    stub.signal = signal
    return stub, calls, live


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=(False, True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.SELL)]


def test_same_side_signal_does_not_add_and_rebrackets_from_close():
    stub, calls, _ = _s(signal=(True, False), long=True)
    _Strategy.on_bar(stub, _mbar(close=100.0))
    assert calls == [] and stub._stop_price == pytest.approx(99.0)


def test_close_relative_bracket_still_exits():
    stub, calls, _ = _s(long=True)
    stub._set_brackets(reference_close=100.0, long=True)
    _Strategy.on_bar(stub, _mbar(high=100.5, low=99.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_entry_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True, avg=100.0)
    _Strategy.on_bar(stub, _mbar(high=91.0, low=90.01, close=90.5))
    assert calls == []
    stub._clear_brackets()
    _Strategy.on_bar(stub, _mbar(high=91.0, low=90.0, close=90.5))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.signal = (True, False)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_entry_stop_at_exact_boundary():
    stub, calls, _ = _s(short=True, avg=100.0)
    _Strategy.on_bar(stub, _mbar(high=109.99, low=109.0, close=109.5))
    assert calls == []
    stub._clear_brackets()
    _Strategy.on_bar(stub, _mbar(high=110.0, low=109.0, close=109.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=181.0, low=180.01, close=180.5))
    assert calls == []
    stub._clear_brackets()
    _Strategy.on_bar(stub, _mbar(high=181.0, low=180.0, close=180.5))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=(True, False), short=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(live)
    live["pending"] = True
    _Strategy.on_position_closed(stub, _closed())
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", _Side.BUY)


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=(True, False), pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
