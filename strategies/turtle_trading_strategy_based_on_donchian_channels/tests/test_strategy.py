import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from strategies.turtle_trading_strategy_based_on_donchian_channels import (
    DonchianTurtleConfig,
)
from strategies.turtle_trading_strategy_based_on_donchian_channels.strategy import (
    breakout_direction,
    donchian_levels,
)


PACKAGE_DIR = Path(__file__).parents[1]


class DonchianTurtleTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self) -> None:
        config = DonchianTurtleConfig(
            instrument_id="BTCUSDT-PERP.BINANCE",
            bar_type="BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            need_long=True,
            need_short=True,
            long_size_pct=100.0,
            short_size_pct=100.0,
            fast_period=20,
            slow_period=50,
            warmup_days=13,
        )
        self.assertEqual(config.fast_period, 20)
        self.assertEqual(config.slow_period, 50)
        self.assertEqual(config.long_size_pct, 100.0)
        self.assertEqual(config.short_size_pct, 100.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_DIR / "configs/default.json").read_text())
        config = DonchianTurtleConfig(**payload["strategy"])
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.slow_period * 4)

    def test_channel_levels_use_highs_and_lows(self) -> None:
        center, slow_high, slow_low = donchian_levels(
            [1.0, 4.0, 3.0, 8.0],
            [0.0, 2.0, 1.0, 5.0],
            fast_period=2,
            slow_period=4,
        )
        self.assertEqual(center, 4.5)
        self.assertEqual(slow_high, 8.0)
        self.assertEqual(slow_low, 0.0)

    def test_breakout_direction_preserves_long_and_short_signals(self) -> None:
        self.assertEqual(breakout_direction(5.0, 10.0, 4.0, 10.0, 1.0, True, True), 1)
        self.assertEqual(breakout_direction(5.0, 6.0, 1.0, 10.0, 1.0, True, True), -1)
        self.assertEqual(breakout_direction(5.0, 10.0, 1.0, 10.0, 1.0, True, True), 1)
        self.assertEqual(breakout_direction(5.0, 10.0, 1.0, 10.0, 1.0, False, False), 0)

    def test_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "turtle_trading_strategy_based_on_donchian_channels",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(resolved.config_cls, DonchianTurtleConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.turtle_trading_strategy_based_on_donchian_channels import strategy as _module
from strategies.turtle_trading_strategy_based_on_donchian_channels.strategy import DonchianTurtleStrategy as _Strategy
from strategies.turtle_trading_strategy_based_on_donchian_channels.strategy import DonchianTurtleConfig as _Config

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
    assert event["strategy_slug"] == "turtle-trading-strategy-based-on-donchian-channels"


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
    {"long_size_pct": 150.0},
    {"short_size_pct": 101.0},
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
    assert profile["shorting_required"] is True
    # Source sizing mapping: account-balance long/short_size_pct 100 at venue leverage 1
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == pytest.approx(95000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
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


from collections import deque as _deque


def _s(history=50, **kw):
    stub, calls, live = _stub(_bars=_deque([_mbar() for _ in range(history)], maxlen=51), **kw)
    stub.config.bar_type = "BT"
    stub._enter = lambda side, price, size_pct: calls.append(("enter", side, size_pct))
    return stub, calls, live


def test_breakout_long_enters_with_long_size_pct():
    stub, calls, _ = _s()
    _Strategy.on_bar(stub, _mbar(high=101.5, low=99.5, close=101.0))
    assert calls == [("enter", _Side.BUY, 100.0)]


def test_breakout_short_enters_with_short_size_pct():
    stub, calls, _ = _s()
    _Strategy.on_bar(stub, _mbar(high=100.5, low=98.5, close=99.0))
    assert calls == [("enter", _Side.SELL, 100.0)]


def test_open_position_is_closed_reduce_only_on_next_bar_without_entry():
    # One-bar lifecycle is the loss bound; it also covers a position found after a restart.
    stub, calls, live = _s(long=True, record=False)
    _Strategy.on_bar(stub, _mbar(high=101.5, low=99.5, close=101.0))
    assert calls == [("close", True)]
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar(high=101.5, low=99.5, close=101.0))
    assert calls == [("close", True)]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar(high=101.5, low=99.5, close=101.0))
    assert calls[-1] == ("enter", _Side.BUY, 100.0)


def test_side_size_pct_is_bounded_multiplier(capsys):
    stub = _sizing_stub()
    snapshot = _NS(current_equity=stub.config.initial_capital, current_gross_exposure=0.0,
                   reserved_open_order_exposure=0.0)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot):
        half = _Strategy._qty(stub, 100.0, 0.5)
    assert float(half) == pytest.approx(stub.config.initial_capital * stub.config.order_fraction * 0.5 / 200.0,
                                        abs=0.01)


if __name__ == "__main__":
    unittest.main()
