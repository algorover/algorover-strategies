"""Focused tests for the RSI Bollinger Bands strategy."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rsi_bollinger_bands.strategy import _PineRsi
from strategies.rsi_bollinger_bands.strategy import _RollingBollinger
from strategies.rsi_bollinger_bands.strategy import RsiBollingerBands
from strategies.rsi_bollinger_bands.strategy import RsiBollingerBandsConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class RsiBollingerBandsTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy("rsi_bollinger_bands")

        self.assertIs(descriptor.strategy_cls, RsiBollingerBands)
        self.assertIs(descriptor.config_cls, RsiBollingerBandsConfig)

    def test_explicit_config_preserves_fmz_numeric_defaults(self) -> None:
        config = RsiBollingerBandsConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_length=9,
            rsi_oversold=30.0,
            rsi_overbought=69.0,
            bb_length=60,
            bb_multiplier=2.0,
            warmup_days=4,
        )

        self.assertEqual(config.rsi_length, 9)
        self.assertEqual(config.rsi_oversold, 30.0)
        self.assertEqual(config.rsi_overbought, 69.0)
        self.assertEqual(config.bb_length, 60)
        self.assertEqual(config.bb_multiplier, 2.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(RsiBollingerBandsConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertGreater(config.warmup_days * 24, config.bb_length)

    def test_signal_requires_synchronized_long_crosses(self) -> None:
        side = RsiBollingerBands._signal(
            previous_close=89.0,
            current_close=92.0,
            previous_rsi=29.0,
            current_rsi=31.0,
            previous_upper=110.0,
            current_upper=111.0,
            previous_lower=90.0,
            current_lower=91.0,
            oversold=30.0,
            overbought=69.0,
        )

        self.assertEqual(side, OrderSide.BUY)

    def test_signal_preserves_short_direction(self) -> None:
        side = RsiBollingerBands._signal(
            previous_close=111.0,
            current_close=108.0,
            previous_rsi=70.0,
            current_rsi=68.0,
            previous_upper=110.0,
            current_upper=109.0,
            previous_lower=90.0,
            current_lower=89.0,
            oversold=30.0,
            overbought=69.0,
        )

        self.assertEqual(side, OrderSide.SELL)

    def test_signal_rejects_crosses_from_different_bars(self) -> None:
        side = RsiBollingerBands._signal(
            previous_close=91.0,
            current_close=92.0,
            previous_rsi=29.0,
            current_rsi=31.0,
            previous_upper=110.0,
            current_upper=111.0,
            previous_lower=90.0,
            current_lower=91.0,
            oversold=30.0,
            overbought=69.0,
        )

        self.assertIsNone(side)

    def test_rsi_uses_wilder_smoothing_after_seed(self) -> None:
        rsi = _PineRsi(3)
        for value in (1.0, 2.0, 3.0, 2.0):
            rsi.update(value)
        self.assertAlmostEqual(rsi.value, 100.0 * 2.0 / 3.0)

        rsi.update(3.0)

        self.assertAlmostEqual(rsi.value, 100.0 * (7.0 / 9.0))

    def test_bollinger_uses_population_deviation(self) -> None:
        bands = _RollingBollinger(3, 2.0)
        for value in (1.0, 2.0, 3.0):
            bands.update(value)

        self.assertAlmostEqual(bands.middle, 2.0)
        self.assertAlmostEqual(bands.upper, 2.0 + 2.0 * (2.0 / 3.0) ** 0.5)
        self.assertAlmostEqual(bands.lower, 2.0 - 2.0 * (2.0 / 3.0) ** 0.5)

    def test_marketplace_declares_a_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_bollinger_bands import strategy as _module
from strategies.rsi_bollinger_bands.strategy import RsiBollingerBands as _Strategy
from strategies.rsi_bollinger_bands.strategy import RsiBollingerBandsConfig as _Config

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
    assert event["strategy_slug"] == "rsi-bollinger-bands"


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
    {'order_fraction': 0.9},
    {'max_total_exposure_fraction': 1.5},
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


# --- exits, latch and close-first reversal -------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _pr_stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT})
    stub = _NS(
        id="S-1", config=cfg, instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _pending_reversal=None, _latest_price=100.0,
    )
    stub._enter = lambda side, *a: calls.append(("enter", side))
    for name in ("_risk_exit_hit", "on_position_closed", "_latch_exit", "_is_flat",
                 "_has_pending", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)


def _run(stub, direction, bar=None):
    stub.config.bar_type = "BT"
    stub._update_and_signal = lambda b: {1: _Side.BUY, -1: _Side.SELL}.get(direction)
    stub.on_bar(bar or _vbar())


def test_flat_signal_enters():
    stub, calls, _ = _pr_stub()
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _pr_stub(short=True)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert not [c for c in calls if c[0] == "enter"]
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))  # still short in cache -> no entry
    assert not [c for c in calls if c[0] == "enter"]
    _flat(state)
    stub._pending_reversal = _Side.BUY  # dropped by the early close event; re-signal
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _Side.BUY)
    assert stub._pending_reversal is None


def test_stop_loss_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _pr_stub(long=True, avg=100.0)
    _run(stub, 0, _vbar(low=90.01))
    assert calls == []
    _run(stub, 1, _vbar(low=90.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_stop_loss_cancels_pending_reversal():
    stub, calls, state = _pr_stub(short=True, avg=100.0)
    _run(stub, 1)
    assert stub._pending_reversal is not None
    _run(stub, 0, _vbar(high=110.0))
    assert stub._pending_reversal is None and stub._exit_pending
    _flat(state)
    stub.on_position_closed(_NS(instrument_id=_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_short_stop_loss():
    stub, calls, _ = _pr_stub(short=True, avg=100.0)
    _run(stub, 0, _vbar(high=110.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _pr_stub(long=True, record=False)
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_with_record_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _pr_stub(long=True, avg=200.0)
    _run(stub, 0, _vbar(low=180.5, high=201.0, close=199.0))
    assert calls == []
    _run(stub, 0, _vbar(low=180.0, high=201.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _pr_stub(pending=True)
    _run(stub, 1)
    assert calls == []


def test_order_fraction_maps_fixed_one_unit_at_median_close():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(63924.6, rel=1e-3)
