import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
import strategies.yinyang_rsi_volume_trend as package
from strategies.yinyang_rsi_volume_trend import (
    YinYangRsiVolumeTrend,
    YinYangRsiVolumeTrendConfig,
)
from strategies.yinyang_rsi_volume_trend.strategy import (
    _PineRsi,
    _RollingVwma,
    crossover,
    crossunder,
)


class StrategyTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            package.__all__,
            ["YinYangRsiVolumeTrend", "YinYangRsiVolumeTrendConfig"],
        )
        self.assertIsNotNone(resolve_strategy("yinyang_rsi_volume_trend", strategies_root=Path(__file__).resolve().parents[2]))

    def test_source_defaults_construct_explicitly(self) -> None:
        config = YinYangRsiVolumeTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            trend_length=80,
            purchase_source="close",
            exit_source="close",
            use_take_profit=True,
            use_stop_loss=True,
            stop_loss_multiplier_pct=0.1,
            reset_condition="Entry",
            order_fraction=1.0,
            warmup_days=11,
        )
        strategy = YinYangRsiVolumeTrend(config)
        self.assertEqual(int(strategy.config.trend_length), 80)
        self.assertEqual(float(strategy.config.stop_loss_multiplier_pct), 0.1)
        self.assertEqual(strategy.config.reset_condition, "Entry")

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = dict(payload["strategy"])
        instrument_id = InstrumentId.from_str(values.pop("instrument_id"))
        bar_type = BarType.from_str(values.pop("bar_type"))
        config = YinYangRsiVolumeTrendConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **values,
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.trend_length, 0)
        self.assertGreaterEqual(config.warmup_days * 24, config.trend_length * 3)
        self.assertIn(config.purchase_source, YinYangRsiVolumeTrend._SOURCES)

    def test_cross_helpers_use_previous_dynamic_boundary(self) -> None:
        self.assertTrue(crossover(8.0, 10.0, 12.0, 11.0))
        self.assertTrue(crossunder(12.0, 10.0, 8.0, 9.0))
        self.assertFalse(crossover(8.0, 10.0, 11.0, 11.0))
        self.assertFalse(crossunder(12.0, 10.0, 9.0, 9.0))

    def test_vwma_uses_volume_as_weight(self) -> None:
        indicator = _RollingVwma(3)
        self.assertIsNone(indicator.update(10.0, 1.0))
        self.assertIsNone(indicator.update(20.0, 2.0))
        self.assertEqual(indicator.update(30.0, 3.0), 140.0 / 6.0)
        self.assertEqual(indicator.update(40.0, 4.0), 290.0 / 9.0)

    def test_rsi_uses_wilder_seed_and_extremes(self) -> None:
        rising = _PineRsi(3)
        self.assertEqual(
            [rising.update(value) for value in (1.0, 2.0, 3.0, 4.0)],
            [None, None, None, 100.0],
        )
        falling = _PineRsi(3)
        self.assertEqual(
            [falling.update(value) for value in (4.0, 3.0, 2.0, 1.0)],
            [None, None, None, 0.0],
        )

    def test_invalid_source_and_reset_condition_are_rejected(self) -> None:
        base = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        }
        with self.assertRaisesRegex(ValueError, "price sources"):
            YinYangRsiVolumeTrend(YinYangRsiVolumeTrendConfig(**base, purchase_source="median"))
        with self.assertRaisesRegex(ValueError, "reset_condition"):
            YinYangRsiVolumeTrend(YinYangRsiVolumeTrendConfig(**base, reset_condition="Exit"))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.yinyang_rsi_volume_trend import strategy as _module
from strategies.yinyang_rsi_volume_trend.strategy import YinYangRsiVolumeTrend as _Strategy
from strategies.yinyang_rsi_volume_trend.strategy import YinYangRsiVolumeTrendConfig as _Config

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
    assert event["strategy_slug"] == "yinyang-rsi-volume-trend"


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
    {"stop_loss_multiplier_pct": 0.001},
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
    # Source sizing mapping: full-equity notional_fraction 1.0 at venue leverage 1 (envelope 1.0 ruling)
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == pytest.approx(95000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["stop_loss_multiplier_pct"]["constraints"]["minimum"] > 0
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


from strategies.yinyang_rsi_volume_trend.strategy import _Signals


def _sig(**kw):
    base = dict(long_start=False, short_start=False, long_end=False, short_end=False, long_stop=False,
                short_stop=False, long_take_profit=False, short_take_profit=False)
    base.update(kw)
    return _Signals(**base)


def _s(signal=None, **kw):
    stub, calls, live = _stub(methods=("_long_exit_enabled", "_short_exit_enabled"), **kw)
    stub.signal = signal
    stub._advance = lambda *a, **k: stub.signal
    return stub, calls, live


def test_start_signals_enter_when_flat():
    stub, calls, _ = _s(signal=_sig(long_start=True))
    _Strategy.on_bar(stub, _mbar())
    stub.signal = _sig(short_start=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY), ("enter", _Side.SELL)]


def test_same_side_start_while_long_takes_source_exit_only():
    stub, calls, _ = _s(signal=_sig(long_start=True, long_end=True), long=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry is None


def test_zone_exits_close_reduce_only():
    for sig in (_sig(long_end=True), _sig(long_stop=True), _sig(long_take_profit=True)):
        stub, calls, _ = _s(signal=sig, long=True)
        _Strategy.on_bar(stub, _mbar())
        assert calls == [("close", True)]
    stub, calls, _ = _s(signal=_sig(short_end=True), short=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=_sig(long_start=True), pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    pct = _v3_config().stop_loss_pct
    stub, calls, live = _s(signal=_sig(), long=True)
    _Strategy.on_bar(stub, _mbar(high=101.0, low=100.0 - pct + 0.01, close=100.0))
    assert calls == []
    stub.signal = _sig(long_start=True)
    _Strategy.on_bar(stub, _mbar(high=101.0, low=100.0 - pct, close=100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_stop_at_exact_boundary():
    pct = _v3_config().stop_loss_pct
    stub, calls, _ = _s(signal=_sig(), short=True)
    _Strategy.on_bar(stub, _mbar(high=100.0 + pct - 0.01, low=99.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0 + pct, low=99.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    pct = _v3_config().stop_loss_pct
    stub, calls, _ = _s(signal=None, long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=200.5, low=200.0 - 2 * pct + 0.01, close=200.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=200.5, low=200.0 - 2 * pct, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(signal=None, long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _s(signal=_sig(long_start=True), short=True)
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


if __name__ == "__main__":
    unittest.main()
