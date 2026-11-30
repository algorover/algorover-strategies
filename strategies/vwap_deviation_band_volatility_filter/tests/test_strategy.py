from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.vwap_deviation_band_volatility_filter.strategy import SessionVwapAtr
from strategies.vwap_deviation_band_volatility_filter.strategy import SignalState
from strategies.vwap_deviation_band_volatility_filter.strategy import VwapDeviationBandVolatilityFilterConfig
from strategies.vwap_deviation_band_volatility_filter.strategy import VwapDeviationBandVolatilityFilterStrategy
from strategies.vwap_deviation_band_volatility_filter.strategy import entry_direction
from strategies.vwap_deviation_band_volatility_filter.strategy import exit_reason


INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def source_default_config() -> VwapDeviationBandVolatilityFilterConfig:
    """Construct the representable FMZ defaults independently of the preset."""
    return VwapDeviationBandVolatilityFilterConfig(
        instrument_id=INSTRUMENT,
        bar_type=BAR_TYPE,
        atr_period=14,
        stop_points=20.0,
        exit_mode_long="VWAP",
        exit_mode_short="VWAP",
        target_long_deviation=2.0,
        target_short_deviation=2.0,
        enable_safety_exit=True,
        num_opposing_bars=3,
        allow_longs=True,
        allow_shorts=True,
        min_strength=0.7,
        warmup_days=1,
    )


def signal_state() -> SignalState:
    """Return a compact state fixture for pure signal tests."""
    return SignalState(
        vwap=100.0,
        stdev=5.0,
        atr=2.0,
        entry_upper=110.0,
        entry_lower=90.0,
        target_upper_long=110.0,
        target_lower_short=90.0,
        bull_strength=0.8,
        bear_strength=0.8,
    )


class VwapDeviationBandVolatilityFilterTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self) -> None:
        strategy = VwapDeviationBandVolatilityFilterStrategy(source_default_config())
        self.assertEqual(strategy.config.atr_period, 14)
        self.assertEqual(strategy.config.stop_points, 20.0)
        self.assertEqual(strategy.config.num_opposing_bars, 3)
        self.assertEqual(strategy.config.min_strength, 0.7)
        self.assertEqual(strategy.config.order_fraction, 0.0375325)

    def test_session_vwap_resets_at_utc_day_boundary(self) -> None:
        calculator = SessionVwapAtr(atr_period=2)
        first = calculator.update(
            ts_event=1,
            high=12.0,
            low=8.0,
            close=10.0,
            volume=2.0,
            target_long_deviation=2.0,
            target_short_deviation=2.0,
        )
        second = calculator.update(
            ts_event=86_400_000_000_000,
            high=22.0,
            low=18.0,
            close=20.0,
            volume=3.0,
            target_long_deviation=2.0,
            target_short_deviation=2.0,
        )
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        assert second is not None
        self.assertAlmostEqual(second.vwap, 20.0)
        self.assertAlmostEqual(second.stdev, 0.0)
        self.assertAlmostEqual(second.atr or 0.0, 8.0)

    def test_entry_preserves_band_rejection_direction_and_strength(self) -> None:
        state = signal_state()
        self.assertEqual(
            entry_direction(
                open_price=89.0,
                close=91.0,
                state=state,
                min_strength=0.7,
                allow_longs=True,
                allow_shorts=True,
            ),
            "long",
        )
        self.assertEqual(
            entry_direction(
                open_price=111.0,
                close=109.0,
                state=state,
                min_strength=0.7,
                allow_longs=True,
                allow_shorts=True,
            ),
            "short",
        )

    def test_low_volatility_filter_blocks_entries(self) -> None:
        state = SignalState(**{**signal_state().__dict__, "atr": 8.0})
        self.assertIsNone(
            entry_direction(
                open_price=89.0,
                close=91.0,
                state=state,
                min_strength=0.7,
                allow_longs=True,
                allow_shorts=True,
            ),
        )

    def test_stop_target_and_safety_exit_paths(self) -> None:
        state = signal_state()
        self.assertEqual(
            exit_reason(
                is_long=True,
                high=99.0,
                low=79.0,
                state=state,
                stop_price=80.0,
                exit_mode="VWAP",
                safety_exit=False,
            ),
            "stop",
        )
        self.assertEqual(
            exit_reason(
                is_long=False,
                high=109.0,
                low=99.0,
                state=state,
                stop_price=120.0,
                exit_mode="VWAP",
                safety_exit=False,
            ),
            "target",
        )
        self.assertEqual(
            exit_reason(
                is_long=True,
                high=99.0,
                low=91.0,
                state=state,
                stop_price=80.0,
                exit_mode="None",
                safety_exit=True,
            ),
            "safety",
        )

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        values = payload["strategy"]
        config = VwapDeviationBandVolatilityFilterConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        strategy = VwapDeviationBandVolatilityFilterStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertGreater(config.atr_period, 0)
        self.assertGreater(config.num_opposing_bars, 0)
        self.assertGreater(config.order_fraction, 0.0)
        self.assertIn(config.exit_mode_long, {"VWAP", "Deviation Band", "None"})
        self.assertIn(config.exit_mode_short, {"VWAP", "Deviation Band", "None"})
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertIs(strategy.config, config)

    def test_discovery_resolves_exact_exported_classes(self) -> None:
        descriptor = resolve_strategy("vwap_deviation_band_volatility_filter", strategies_root=Path(__file__).resolve().parents[2])
        self.assertIs(descriptor.config_cls, VwapDeviationBandVolatilityFilterConfig)
        self.assertIs(descriptor.strategy_cls, VwapDeviationBandVolatilityFilterStrategy)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.vwap_deviation_band_volatility_filter import strategy as _module
from strategies.vwap_deviation_band_volatility_filter.strategy import VwapDeviationBandVolatilityFilterStrategy as _Strategy
from strategies.vwap_deviation_band_volatility_filter.strategy import VwapDeviationBandVolatilityFilterConfig as _Config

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
    assert event["strategy_slug"] == "vwap-deviation-band-volatility-filter"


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
    {"stop_points": 0.0},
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
    # Source sizing mapping: fixed 1.0 SOL at the 75.065 median close
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(75.065)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["stop_points"]["constraints"]["minimum"] > 0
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
from strategies.vwap_deviation_band_volatility_filter.strategy import SignalState as _State

_STATE = _State(vwap=100.0, stdev=5.0, atr=2.0, entry_upper=110.0, entry_lower=90.0,
                target_upper_long=110.0, target_lower_short=90.0, bull_strength=0.8, bear_strength=0.8)


def _d(**kw):
    stub, calls, live = _stub(methods=("_restore_stop", "_stop_breached"), **kw)
    stub._calculator = _NS(update=lambda **k: _STATE)
    stub._recent_bullish = _deque(maxlen=3)
    stub._recent_bearish = _deque(maxlen=3)
    stub._long_stop = None
    stub._short_stop = None
    return stub, calls, live


def _run(stub, **bar):
    _Strategy._process_bar(stub, _mbar(**bar), submit_orders=True)


def test_band_rejection_enters_long_with_source_stop():
    stub, calls, _ = _d()
    _run(stub, open_=89.0, high=92.0, low=88.0, close=91.5)
    assert calls == [("enter", _Side.BUY)]
    assert stub._long_stop == 88.0 - _v3_config().stop_points


def test_pending_order_blocks_entry():
    stub, calls, _ = _d(pending=True)
    _run(stub, open_=89.0, high=92.0, low=88.0, close=91.5)
    assert calls == []


def test_vwap_target_closes_reduce_only_without_latch():
    stub, calls, _ = _d(long=True)
    stub._long_stop = 50.0
    _run(stub, open_=99.5, high=100.5, low=99.0, close=100.2)
    assert calls == [("close", True)] and not stub._exit_pending


def test_points_stop_latches_until_flat():
    stub, calls, live = _d(long=True, avg=100.0)
    stub._long_stop = 96.0
    _run(stub, open_=97.0, high=97.5, low=96.01, close=97.0)
    assert calls == []
    _run(stub, open_=97.0, high=97.5, low=96.0, close=97.0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _run(stub, open_=89.0, high=92.0, low=88.0, close=91.5)
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _run(stub, open_=89.0, high=92.0, low=88.0, close=91.5)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_percent_stop_from_actual_fill():
    pct = _v3_config().stop_loss_pct
    stub, calls, _ = _d(short=True, avg=100.0)
    stub._short_stop = 150.0
    _run(stub, open_=101.0, high=100.0 + pct - 0.01, low=101.0, close=101.0)
    assert calls == []
    _run(stub, open_=101.0, high=100.0 + pct, low=101.0, close=101.0)
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_points_stop_from_avg_px_open():
    points = _v3_config().stop_points
    stub, calls, _ = _d(long=True, avg=200.0)
    _run(stub, open_=199.0, high=199.5, low=199.0, close=199.2)
    assert stub._long_stop == 200.0 - points and ("cancel",) not in calls and not stub._exit_pending


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _d(long=True, record=False)
    _run(stub, open_=99.5, high=99.8, low=99.0, close=99.6)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_fixed_quantity_mapping_uses_real_median_price():
    cfg = _v3_preset()["strategy"]
    assert cfg["order_fraction"] == pytest.approx(1.0 * 75.065 / (2000.0 * 1.0))
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] >= 5.0  # SOL min notional


if __name__ == "__main__":
    unittest.main()
