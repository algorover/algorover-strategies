import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.vegas_trend_wave_strategy import VegasTrendWaveStrategy
from strategies.vegas_trend_wave_strategy import VegasTrendWaveStrategyConfig


class VegasTrendWaveStrategyTests(unittest.TestCase):
    def test_package_exports_exact_concrete_types(self):
        import strategies.vegas_trend_wave_strategy as package

        self.assertEqual(
            package.__all__,
            ["VegasTrendWaveStrategy", "VegasTrendWaveStrategyConfig"],
        )
        self.assertTrue(issubclass(VegasTrendWaveStrategyConfig, StrategyConfig))
        self.assertTrue(issubclass(VegasTrendWaveStrategy, Strategy))

    def test_explicit_config_uses_fmz_source_defaults(self):
        config = VegasTrendWaveStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )

        self.assertEqual(config.upd144, 0.1)
        self.assertEqual(config.upd169, 0.1)
        self.assertEqual(config.upd_current, 0.1)

    def test_long_signal_uses_strict_source_percentage_conditions(self):
        signal = VegasTrendWaveStrategy._signal_for_values(
            close=102.0,
            ema144=101.0,
            ema169=100.8,
            ema233=100.0,
            upd144=0.1,
            upd169=0.1,
            upd_current=0.1,
            position_side=0,
        )
        at_threshold = VegasTrendWaveStrategy._signal_for_values(
            close=100.0,
            ema144=100.0,
            ema169=100.0,
            ema233=99.9,
            upd144=0.1,
            upd169=0.1,
            upd_current=0.1,
            position_side=0,
        )

        self.assertEqual(signal, 1)
        self.assertIsNone(at_threshold)

    def test_short_signal_requires_an_existing_long(self):
        values = {
            "close": 97.0,
            "ema144": 98.0,
            "ema169": 99.0,
            "ema233": 100.0,
            "upd144": 0.1,
            "upd169": 0.1,
            "upd_current": 0.1,
        }

        self.assertEqual(
            VegasTrendWaveStrategy._signal_for_values(**values, position_side=1),
            -1,
        )
        self.assertIsNone(
            VegasTrendWaveStrategy._signal_for_values(**values, position_side=0),
        )
        self.assertIsNone(
            VegasTrendWaveStrategy._signal_for_values(**values, position_side=-1),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        document = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_values = document["strategy"]
        instrument_id = InstrumentId.from_str(strategy_values["instrument_id"])
        bar_type = BarType.from_str(strategy_values["bar_type"])

        config = VegasTrendWaveStrategyConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            upd144=strategy_values["upd144"],
            upd169=strategy_values["upd169"],
            upd_current=strategy_values["upd_current"],
            warmup_days=strategy_values["warmup_days"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            initial_capital=strategy_values["initial_capital"],
            leverage=strategy_values["leverage"],
            order_fraction=strategy_values["order_fraction"],
            max_equivalent_leverage=strategy_values["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_values["max_total_exposure_fraction"],
        )
        market = document["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24 * 60, 233)
        self.assertFalse(document["backtest"]["download"])


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.vegas_trend_wave_strategy import strategy as _module
from strategies.vegas_trend_wave_strategy.strategy import VegasTrendWaveStrategy as _Strategy
from strategies.vegas_trend_wave_strategy.strategy import VegasTrendWaveStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "vegas-trend-wave-strategy"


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _module.STRATEGY_SLUG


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
    assert event["strategy_slug"] == _SLUG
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
    assert manifest["slug"] == _SLUG
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    for legacy in ("notional_fraction", "quantity", "trade_size"):
        assert legacy not in preset["strategy"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage * strategy.config.order_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop in ("stop_loss_pct",):
        assert definitions[stop]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

_INSTR = "X-PERP.BINANCE"
_LONG, _SHORT, _NONE = 1, None, None
_STOP = 5.0


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=_NONE):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, **dict(stop_loss_pct=5.0, upd144=0.2, upd169=0.1, upd_current=0.1)),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    stub._unused = lambda *a, **kw: live["signal"]
    stub._has_pending_orders = stub._has_pending
    stub._update_indicators = lambda close: None
    stub._indicators_initialized = lambda: True
    stub._ema144 = stub._ema169 = stub._ema233 = _NS(value=1.0)

    def _signal(**kw):
        sig = live["signal"]
        if sig == 1 and kw["position_side"] > 0 or sig == -1 and kw["position_side"] <= 0:
            return None
        return sig

    stub._signal_for_values = _signal
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters():
    stub, calls, _ = _stub(signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert _entries(calls) == [("enter", _Side.BUY, 100.0)]
    if _SHORT is not None:
        stub, calls, _ = _stub(signal=_SHORT)
        _Strategy.on_bar(stub, _mbar())
        assert _entries(calls) == [("enter", _Side.SELL, 100.0)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True, signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert not _entries(calls)


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())  # still short in cache -> no entry
    assert not _entries(calls)
    _flat(live)
    live["pending"] = True
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())  # flat but an order is pending -> no entry
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _closed())
    assert _entries(calls) == [("enter", _Side.BUY, 100.0)]


def test_short_stop_at_exact_boundary():
    stub, calls, _ = _stub(short=True)
    _Strategy.on_bar(stub, _mbar(high=100.0 + _STOP - 0.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=100.0 + _STOP))
    assert calls == [("cancel",), ("close", True)]


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True, signal=_NONE)
    _Strategy.on_bar(stub, _mbar(low=100.0 - _STOP + 0.01))
    assert calls == []
    live["signal"] = _LONG
    _Strategy.on_bar(stub, _mbar(low=100.0 - _STOP))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    live["signal"] = _NONE
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and not _entries(calls)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _STOP + 0.5, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _STOP, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=_LONG)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls[:2] == [("cancel",), ("close", True)]


def test_short_signal_is_reversal_from_long_only():
    stub, calls, _ = _stub(signal=-1)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []
    stub, calls, _ = _stub(long=True, signal=-1)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry == (_Side.SELL, 100.0)


if __name__ == "__main__":
    unittest.main()
