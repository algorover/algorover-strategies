from __future__ import annotations

import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.ssl_channel_green_volume_strategy import __all__
from strategies.ssl_channel_green_volume_strategy.strategy import ExitLevels
from strategies.ssl_channel_green_volume_strategy.strategy import SslChannelGreenVolumeConfig
from strategies.ssl_channel_green_volume_strategy.strategy import WilderAtr
from strategies.ssl_channel_green_volume_strategy.strategy import exit_levels
from strategies.ssl_channel_green_volume_strategy.strategy import exit_triggered
from strategies.ssl_channel_green_volume_strategy.strategy import signal_side


class SourceBehaviorTest(unittest.TestCase):
    def test_explicit_config_uses_fmz_numeric_defaults(self) -> None:
        config = SslChannelGreenVolumeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.length, 14)
        self.assertEqual(config.multiplier, 1.5)
        self.assertEqual(config.target_percent, 1.0)
        self.assertEqual(config.stop_loss_percent, 0.5)
        self.assertEqual(config.leverage, 10.0)

    def test_signal_requires_green_bar_for_both_directions(self) -> None:
        self.assertEqual(
            signal_side(open_price=100.0, close=121.0, average=100.0, atr=10.0, multiplier=2.0),
            1,
        )
        self.assertEqual(
            signal_side(open_price=70.0, close=79.0, average=100.0, atr=10.0, multiplier=2.0),
            -1,
        )
        self.assertEqual(
            signal_side(open_price=122.0, close=121.0, average=100.0, atr=10.0, multiplier=2.0),
            0,
        )

    def test_signal_uses_strict_channel_boundaries(self) -> None:
        self.assertEqual(
            signal_side(open_price=90.0, close=120.0, average=100.0, atr=10.0, multiplier=2.0),
            0,
        )

    def test_atr_matches_pine_wilder_seed_and_update(self) -> None:
        indicator = WilderAtr(period=3)
        indicator.update(11.0, 9.0, 10.0)
        indicator.update(13.0, 10.0, 12.0)
        indicator.update(14.0, 11.0, 13.0)
        self.assertAlmostEqual(indicator.value or 0.0, 8.0 / 3.0)
        indicator.update(15.0, 13.0, 14.0)
        self.assertAlmostEqual(indicator.value or 0.0, 22.0 / 9.0)

    def test_exit_arguments_are_preserved_as_tick_distances(self) -> None:
        long_levels = exit_levels(
            side=1,
            entry_price=100.0,
            source_close=100.0,
            price_increment=0.1,
            target_percent=1.0,
            stop_loss_percent=0.5,
        )
        self.assertEqual(long_levels, ExitLevels(stop=90.05, target=110.1))
        short_levels = exit_levels(
            side=-1,
            entry_price=100.0,
            source_close=100.0,
            price_increment=0.1,
            target_percent=1.0,
            stop_loss_percent=0.5,
        )
        self.assertEqual(short_levels, ExitLevels(stop=110.05, target=90.1))
        self.assertTrue(exit_triggered(side=1, high=110.1, low=95.0, levels=long_levels))
        self.assertTrue(exit_triggered(side=-1, high=105.0, low=90.1, levels=short_levels))


class PackageTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            ["SslChannelGreenVolumeConfig", "SslChannelGreenVolumeStrategy"],
        )

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "ssl_channel_green_volume_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(resolved.strategy_cls.__name__, "SslChannelGreenVolumeStrategy")
        self.assertEqual(resolved.config_cls.__name__, "SslChannelGreenVolumeConfig")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        instrument = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        config = SslChannelGreenVolumeConfig(
            instrument_id=instrument,
            bar_type=bar_type,
            length=strategy["length"],
            multiplier=strategy["multiplier"],
            target_percent=strategy["target_percent"],
            stop_loss_percent=strategy["stop_loss_percent"],
            initial_capital=strategy["initial_capital"],
            leverage=strategy["leverage"],
            order_fraction=strategy["order_fraction"],
            max_equivalent_leverage=strategy["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
            trade_start_ns=strategy["trade_start_ns"],
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days, config.length)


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

from strategies.ssl_channel_green_volume_strategy import strategy as _module
from strategies.ssl_channel_green_volume_strategy.strategy import SslChannelGreenVolumeStrategy as _Strategy
from strategies.ssl_channel_green_volume_strategy.strategy import SslChannelGreenVolumeConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "ssl-channel-green-volume-strategy"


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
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


@pytest.mark.parametrize("overrides", [{'stop_loss_percent': 0.005}, {'stop_loss_percent': 100.0}, {'order_fraction': 0.003}, {'max_total_exposure_fraction': 1.5}])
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0186)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ('stop_loss_percent',):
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


_METHODS = ("_restore_entry", "_flip", "on_position_closed", "_latch_exit", "_is_flat",
            "_has_pending", "_current_side", "_process_bar", "_levels")
from strategies.ssl_channel_green_volume_strategy.strategy import ExitLevels


def _mk(**kw):
    attrs = dict(_entry_price=None, _exit_levels=None)
    attrs.update(kw)
    stub, calls, state = _stub(_METHODS, **attrs)
    stub.atr = _NS(update=lambda *a: None, value=2.0)
    stub.average = _NS(update=lambda *a: None, value=100.0)
    stub.instrument = _NS(price_increment=_NS(as_double=lambda: 0.01))
    return stub, calls, state


def _green(close=110.0):
    return _vbar(high=close + 1, low=close - 5, close=close, open_=close - 1)


def test_flat_signal_enters():
    stub, calls, _ = _mk()
    stub._process_bar(_green(), allow_orders=True)
    assert calls == [("enter", 1)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _mk(short=True, _entry_price=100.0)
    stub._process_bar(_green(), allow_orders=True)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == 1
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", 1) not in calls
    stub._deferred_entry = (1, 110.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", 1)


def test_source_stop_latches_reduce_only_close():
    stub, calls, state = _mk(long=True, _entry_price=100.0,
                             _exit_levels=ExitLevels(stop=99.0, target=101.0))
    stub._process_bar(_vbar(high=100.5, low=99.01, close=100.0), allow_orders=True)
    assert calls == []
    stub._exit_levels = ExitLevels(stop=99.0, target=101.0)
    stub._process_bar(_vbar(high=100.5, low=99.0, close=100.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    stub._process_bar(_green(), allow_orders=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._process_bar(_green(), allow_orders=True)
    assert not stub._exit_pending and calls[-1] == ("enter", 1)


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _mk(long=True, record=False)
    stub._process_bar(_vbar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_anchors_levels_at_avg_px_open():
    stub, calls, _ = _mk(long=True, avg=200.0)
    stub._process_bar(_vbar(high=201.0, low=199.0, close=200.0), allow_orders=True)
    assert calls == [] and stub._entry_price == 200.0
    assert stub._exit_levels.stop == pytest.approx(200.0 - 200.0 * 0.995 * 0.01)
    stub._process_bar(_vbar(high=201.0, low=198.0, close=199.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _mk(pending=True)
    stub._process_bar(_green(), allow_orders=True)
    assert calls == []


def test_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _mk(long=True)
    stub.unsubscribe_bars = lambda bt: None
    stub.config.bar_type = "BT"
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True)]
