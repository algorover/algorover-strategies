from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.triple_bb_vortex_rsi.strategy import TripleBbVortexRsi
from strategies.triple_bb_vortex_rsi.strategy import TripleBbVortexRsiConfig
from strategies.triple_bb_vortex_rsi.strategy import _PineRsi
from strategies.triple_bb_vortex_rsi.strategy import _Vortex


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class TripleBbVortexRsiTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "triple_bb_vortex_rsi", strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(descriptor.strategy_cls, TripleBbVortexRsi)
        self.assertIs(descriptor.config_cls, TripleBbVortexRsiConfig)

    def test_explicit_config_preserves_fmz_defaults(self) -> None:
        config = TripleBbVortexRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            bb_length=20,
            bb_stddev=2.0,
            vortex_period=14,
            rsi_length=14,
            overbought_level=70.0,
            oversold_level=30.0,
        )

        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.bb_stddev, 2.0)
        self.assertEqual(config.vortex_period, 14)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.overbought_level, 70.0)
        self.assertEqual(config.oversold_level, 30.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(TripleBbVortexRsiConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.warmup_days, 0)

    def test_three_breakouts_preserve_contrarian_directions(self) -> None:
        above = ((111.0, 110.0, 90.0), (112.0, 110.5, 90.5), (113.0, 111.0, 91.0))
        below = ((89.0, 110.0, 90.0), (88.0, 109.5, 89.5), (87.0, 109.0, 89.0))

        short = TripleBbVortexRsi._entry_side(
            completed_bands=above,
            vortex_positive=1.26,
            vortex_negative=0.69,
            rsi_value=70.1,
            overbought_level=70.0,
            oversold_level=30.0,
        )
        long = TripleBbVortexRsi._entry_side(
            completed_bands=below,
            vortex_positive=0.69,
            vortex_negative=1.26,
            rsi_value=29.9,
            overbought_level=70.0,
            oversold_level=30.0,
        )

        self.assertEqual(short, OrderSide.SELL)
        self.assertEqual(long, OrderSide.BUY)

    def test_entry_thresholds_are_strict_and_require_three_bars(self) -> None:
        above = ((111.0, 110.0, 90.0), (112.0, 110.5, 90.5), (113.0, 111.0, 91.0))
        common = {
            "completed_bands": above,
            "vortex_negative": 0.69,
            "rsi_value": 70.1,
            "overbought_level": 70.0,
            "oversold_level": 30.0,
        }

        self.assertIsNone(TripleBbVortexRsi._entry_side(vortex_positive=1.25, **common))
        self.assertIsNone(
            TripleBbVortexRsi._entry_side(
                completed_bands=above[:2],
                vortex_positive=1.26,
                vortex_negative=0.69,
                rsi_value=70.1,
                overbought_level=70.0,
                oversold_level=30.0,
            ),
        )

    def test_rsi_uses_wilder_seed_and_updates(self) -> None:
        rsi = _PineRsi(3)
        for close in (10.0, 11.0, 10.0, 12.0):
            rsi.update(close)

        self.assertTrue(rsi.initialized)
        self.assertAlmostEqual(rsi.value or 0.0, 75.0)
        rsi.update(11.0)
        self.assertAlmostEqual(rsi.value or 0.0, 54.54545454545455)

    def test_vortex_matches_rolling_fmz_sums(self) -> None:
        vortex = _Vortex(2)
        vortex.update(10.0, 8.0, 9.0)
        vortex.update(12.0, 9.0, 11.0)
        vortex.update(13.0, 10.0, 12.0)

        self.assertTrue(vortex.initialized)
        self.assertAlmostEqual(vortex.positive_value or 0.0, 4.0 / 3.0)
        self.assertAlmostEqual(vortex.negative_value or 0.0, 0.5)

    def test_marketplace_keeps_assigned_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertTrue(marketplace["version"])

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            source_text = source.read_text(encoding="utf-8")
            self.assertTrue(source_text.isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.triple_bb_vortex_rsi import strategy as _module
from strategies.triple_bb_vortex_rsi.strategy import TripleBbVortexRsi as _Strategy
from strategies.triple_bb_vortex_rsi.strategy import TripleBbVortexRsiConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "triple-bb-vortex-rsi"


def _v3_preset() -> dict:
    return _json.loads((_PACKAGE / "configs/default.json").read_text())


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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.05}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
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
    c = strategy.config
    assert c.order_fraction == pytest.approx(1.0 * 1860.175 / (c.initial_capital * c.leverage))
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ["stop_loss_pct"]:
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type=_v3_config().bar_type, high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), cfg=None,
          **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    ns = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    ns.instrument_id = _INSTR
    for key, value in (cfg or {}).items():
        setattr(ns, key, value)
    stub = _NS(
        id="S-1", signal_bar_type=full.bar_type, instrument=object(), config=ns,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"],
                      is_flat=lambda i: not (live["long"] or live["short"])),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *a, **k: (calls.append(("enter", next((x for x in a if isinstance(x, _Side)), _Side.BUY))), True)[1],
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_fill_price", "_loss_hit", "_stage",
                 "on_position_closed", *methods):
        if hasattr(_Strategy, name):
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _s(entry=None, *, ready=True, upper=1000.0, lower=0.0, **kw):
    stub, calls, live = _stub(bollinger=_NS(upper=upper, lower=lower), **kw)
    stub.entry = entry
    stub._update_indicators = lambda bar: stub.entry
    stub._indicators_ready = lambda: ready
    return stub, calls, live


def _sbar():
    return _mbar(high=100.1, low=99.9, close=100.0)


def test_flat_signal_enters_both_sides():
    stub, calls, _ = _s(_Side.SELL)
    _Strategy.on_bar(stub, _sbar())
    stub.entry = _Side.BUY
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("enter", _Side.SELL), ("enter", _Side.BUY)]


def test_no_entry_while_positioned_or_pending():
    stub, calls, _ = _s(_Side.SELL, long=True)
    _Strategy.on_bar(stub, _sbar())
    stub, calls2, _ = _s(_Side.SELL, pending=True)
    _Strategy.on_bar(stub, _sbar())
    assert not _entries(calls) and not _entries(calls2)


def test_opposite_band_exit_closes_reduce_only():
    stub, calls, _ = _s(long=True, upper=99.0)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("close", True)]


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _mbar(high=100.1, low=95.01, close=100.0))
    assert calls == []
    stub.entry = _Side.BUY
    _Strategy.on_bar(stub, _mbar(high=100.1, low=95.0, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _sbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _sbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary():
    stub, calls, _ = _s(short=True)
    _Strategy.on_bar(stub, _mbar(high=104.99, low=99.9, close=100.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=105.0, low=99.9, close=100.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open_before_warmup():
    stub, calls, _ = _s(long=True, avg=200.0, ready=False)
    _Strategy.on_bar(stub, _mbar(high=200.1, low=190.01, close=200.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.1, low=190.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False, ready=False)
    _Strategy.on_bar(stub, _sbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending

if __name__ == "__main__":
    unittest.main()
