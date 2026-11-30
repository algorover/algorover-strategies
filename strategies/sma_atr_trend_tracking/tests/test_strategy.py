import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.sma_atr_trend_tracking as package
from strategies.sma_atr_trend_tracking import SmaAtrTrendTracking
from strategies.sma_atr_trend_tracking import SmaAtrTrendTrackingConfig
from strategies.sma_atr_trend_tracking.strategy import _PineAtr
from strategies.sma_atr_trend_tracking.strategy import evaluate_entry
from strategies.sma_atr_trend_tracking.strategy import update_trailing_stop


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = SmaAtrTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL",
            ),
        )

        self.assertEqual(config.sma_period, 100)
        self.assertEqual(config.atr_period, 10)
        self.assertEqual(config.stop_offset_multiple, 4.0)
        self.assertAlmostEqual(config.leverage * config.order_fraction * 100000.0, 75.065)
        self.assertEqual(config.warmup_days, 1)

    def test_source_entry_direction_is_preserved(self):
        self.assertEqual(
            evaluate_entry(
                current_close=105.0,
                previous_close_1=106.0,
                previous_close_2=107.0,
                previous_close_3=108.0,
                sma_value=100.0,
            ),
            (True, False),
        )
        self.assertEqual(
            evaluate_entry(
                current_close=95.0,
                previous_close_1=94.0,
                previous_close_2=93.0,
                previous_close_3=92.0,
                sma_value=100.0,
            ),
            (False, True),
        )

    def test_pine_atr_uses_true_range_and_wilder_smoothing(self):
        atr = _PineAtr(3)
        atr.update(high=11.0, low=9.0, close=10.0)
        atr.update(high=12.0, low=9.0, close=11.0)
        atr.update(high=13.0, low=10.0, close=12.0)
        self.assertAlmostEqual(atr.value, 8.0 / 3.0)
        atr.update(high=14.0, low=12.0, close=13.0)
        self.assertAlmostEqual(atr.value, 22.0 / 9.0)

    def test_trailing_stops_only_tighten(self):
        self.assertEqual(
            update_trailing_stop(
                long=True,
                close=100.0,
                atr_value=2.0,
                stop_offset_multiple=4.0,
                previous_stop=None,
                initialize=True,
            ),
            92.0,
        )
        self.assertEqual(
            update_trailing_stop(
                long=True,
                close=98.0,
                atr_value=2.0,
                stop_offset_multiple=4.0,
                previous_stop=92.0,
                initialize=False,
            ),
            92.0,
        )
        self.assertEqual(
            update_trailing_stop(
                long=False,
                close=102.0,
                atr_value=2.0,
                stop_offset_multiple=4.0,
                previous_stop=108.0,
                initialize=False,
            ),
            108.0,
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_data = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_data["instrument_id"])
        bar_type = BarType.from_str(strategy_data["bar_type"])
        config = SmaAtrTrendTrackingConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            sma_period=strategy_data["sma_period"],
            atr_period=strategy_data["atr_period"],
            stop_offset_multiple=strategy_data["stop_offset_multiple"],
            order_fraction=strategy_data["order_fraction"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertIsInstance(SmaAtrTrendTracking(config), SmaAtrTrendTracking)
        self.assertTrue(str(bar_type).startswith(f"{instrument_id}-"))
        self.assertGreater(config.sma_period, config.atr_period)
        self.assertGreater(config.warmup_days * 24 * 60, config.sma_period)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_data["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_data["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_exact_strategy_pair(self):
        self.assertEqual(
            package.__all__,
            ["SmaAtrTrendTracking", "SmaAtrTrendTrackingConfig"],
        )
        self.assertTrue(issubclass(SmaAtrTrendTrackingConfig, StrategyConfig))
        self.assertTrue(issubclass(SmaAtrTrendTracking, Strategy))

    def test_marketplace_version_and_identity(self):
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertEqual(manifest["slug"], "sma-atr-trend-tracking")
        self.assertIsInstance(manifest["version"], str)
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.sma_atr_trend_tracking import strategy as _module
from strategies.sma_atr_trend_tracking.strategy import SmaAtrTrendTracking as _Strategy
from strategies.sma_atr_trend_tracking.strategy import SmaAtrTrendTrackingConfig as _Config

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
    assert event["strategy_slug"] == "sma-atr-trend-tracking"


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
    {'order_fraction': 0.01},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.00075065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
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



def _s(signal=(False, False), long_stop=None, short_stop=None, **kw):
    stub, calls, live = _stub(methods=("_stop_hit",), **kw)
    stub._signals = lambda bar: {"long": stub.signal[0], "short": stub.signal[1],
                                 "exit_long": False, "exit_short": False}
    stub.signal = signal
    stub._long_stop = long_stop
    stub._short_stop = short_stop
    return stub, calls, live


def test_flat_signal_enters():
    stub, calls, _ = _s(signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _s(signal=(True, False), long=True, long_stop=90.0)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_long_stop_latches_reduce_only_close():
    stub, calls, live = _s(long=True, long_stop=95.0)
    _Strategy.on_bar(stub, _mbar(high=100.5, low=95.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.5, low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    stub.signal = (True, False)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_boundary():
    stub, calls, _ = _s(short=True, short_stop=105.0)
    _Strategy.on_bar(stub, _mbar(high=104.99, low=99.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=105.0, low=99.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_stop_state_is_closed():
    stub, calls, _ = _s(long=True, short_stop=110.0)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_stop_is_checked_before_the_bar_updates_it():
    stub, calls, _ = _s(long=True, long_stop=95.0)

    def advance(bar):
        stub._long_stop = 80.0  # this bar's trailing update must not rescue the old stop
        return {"long": False, "short": False, "exit_long": False, "exit_short": False}

    stub._signals = advance
    _Strategy.on_bar(stub, _mbar(high=100.0, low=94.0))
    assert calls == [("cancel",), ("close", True)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=(True, False), short=True, short_stop=110.0)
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
    stub, calls, _ = _s(signal=(False, True), pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()
