import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.two_close_ema_breakout import (
    TwoCloseEmaBreakout,
    TwoCloseEmaBreakoutConfig,
)


def _bar(bar_type: BarType, close: float, high: float, index: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{close - 1.00:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=(index + 1) * 86_400_000_000_000,
        ts_init=(index + 1) * 86_400_000_000_000,
    )


class TwoCloseEmaBreakoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str(
            "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )

    def test_fmz_defaults_are_representable_by_explicit_config(self) -> None:
        config = TwoCloseEmaBreakoutConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            ema_period=9,
            near_high_ratio=0.99,
            warmup_days=9,
        )
        self.assertEqual(config.ema_period, 9)
        self.assertEqual(config.near_high_ratio, 0.99)

    def test_two_consecutive_strong_closes_trigger_long_entry(self) -> None:
        config = TwoCloseEmaBreakoutConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            ema_period=2,
        )
        strategy = TwoCloseEmaBreakout(config)
        first = strategy._advance_signal(_bar(self.bar_type, 100.0, 100.5, 0))
        second = strategy._advance_signal(_bar(self.bar_type, 102.0, 102.5, 1))
        third = strategy._advance_signal(_bar(self.bar_type, 104.0, 104.5, 2))
        self.assertIsNone(first)
        self.assertIsNotNone(second)
        self.assertFalse(bool(second["enter_long"]))
        self.assertTrue(bool(third["enter_long"]))

    def test_weak_close_breaks_consecutive_entry_sequence(self) -> None:
        config = TwoCloseEmaBreakoutConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            ema_period=2,
        )
        strategy = TwoCloseEmaBreakout(config)
        bars = [
            _bar(self.bar_type, 100.0, 100.5, 0),
            _bar(self.bar_type, 102.0, 102.5, 1),
            _bar(self.bar_type, 103.0, 105.0, 2),
            _bar(self.bar_type, 104.0, 104.5, 3),
        ]
        signals = [strategy._advance_signal(bar) for bar in bars]
        self.assertFalse(bool(signals[-1]["enter_long"]))

    def test_close_below_ema_triggers_exit(self) -> None:
        config = TwoCloseEmaBreakoutConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            ema_period=2,
        )
        strategy = TwoCloseEmaBreakout(config)
        strategy._advance_signal(_bar(self.bar_type, 100.0, 100.5, 0))
        strategy._advance_signal(_bar(self.bar_type, 110.0, 110.5, 1))
        signal = strategy._advance_signal(_bar(self.bar_type, 90.0, 100.0, 2))
        self.assertTrue(bool(signal["exit_long"]))
        self.assertFalse(bool(signal["enter_long"]))

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = TwoCloseEmaBreakoutConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertEqual(config.bar_type.instrument_id, instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(bar_type))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.two_close_ema_breakout import strategy as _module
from strategies.two_close_ema_breakout.strategy import TwoCloseEmaBreakout as _Strategy
from strategies.two_close_ema_breakout.strategy import TwoCloseEmaBreakoutConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "two-close-ema-breakout"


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Source sizing mapping: fixed_notional 1000 on the 100000 venue balance at leverage 1
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(1000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "stop_orders": [],
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: ([1] if live["pending"] else []) + live["stop_orders"],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, *a, **k: calls.append(("enter", side)),
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_entry_price", "on_position_closed",
                 "_stop_hit", *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_NO = {"enter_long": False, "exit_long": False, "ema": 100.0}


def _s(signal=None, **kw):
    stub, calls, live = _stub(**kw)
    stub.config.bar_type = "BT"
    stub.signal = dict(_NO) if signal is None else signal
    stub._advance_signal = lambda bar: stub.signal
    stub._enter_long = lambda price: calls.append(("enter", _Side.BUY))
    return stub, calls, live


def test_two_close_signal_enters_long_when_flat():
    stub, calls, _ = _s(signal={**_NO, "enter_long": True})
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY)]


def test_close_below_ema_closes_long_reduce_only():
    stub, calls, _ = _s(signal={**_NO, "exit_long": True, "enter_long": True}, long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal={**_NO, "enter_long": True}, pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    pct = _v3_config().stop_loss_pct
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=101.0, low=100.0 - pct + 0.01))
    assert calls == []
    stub.signal = {**_NO, "enter_long": True}
    _Strategy.on_bar(stub, _mbar(high=101.0, low=100.0 - pct))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_stop_from_avg_px_open():
    pct = _v3_config().stop_loss_pct
    stub, calls, _ = _s(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.5, low=200.0 - 2 * pct + 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.5, low=200.0 - 2 * pct))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


if __name__ == "__main__":
    unittest.main()
