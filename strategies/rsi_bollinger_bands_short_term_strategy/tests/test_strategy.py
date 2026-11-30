from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.rsi_bollinger_bands_short_term_strategy as package
from strategies.rsi_bollinger_bands_short_term_strategy.strategy import RsiBollingerBandsShortTermStrategy
from strategies.rsi_bollinger_bands_short_term_strategy.strategy import RsiBollingerBandsShortTermStrategyConfig
from strategies.rsi_bollinger_bands_short_term_strategy.strategy import RsiVwmaBands
from strategies.rsi_bollinger_bands_short_term_strategy.strategy import evaluate_signal


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class RsiBollingerBandsShortTermStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_concrete_pair(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.rsi_bollinger_bands_short_term_strategy")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.rsi_bollinger_bands_short_term_strategy")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]
        self.assertEqual(configs, [RsiBollingerBandsShortTermStrategyConfig])
        self.assertEqual(strategies, [RsiBollingerBandsShortTermStrategy])

    def test_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("rsi_bollinger_bands_short_term_strategy")
        self.assertIs(descriptor.config_cls, RsiBollingerBandsShortTermStrategyConfig)
        self.assertIs(descriptor.strategy_cls, RsiBollingerBandsShortTermStrategy)

    def test_source_defaults_construct_explicitly(self) -> None:
        config = RsiBollingerBandsShortTermStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            rsi_length=14,
            bb_length=25,
            band_multiplier=2.0,
            stop_loss_factor=0.94,
            center_ratio=0.6,
            warmup_days=40,
            trade_start_ns=1,
        )
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.bb_length, 25)
        self.assertEqual(config.band_multiplier, 2.0)
        self.assertEqual(config.stop_loss_factor, 0.94)

    def test_default_config_is_a_valid_recommended_preset(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        instantiate_config_class(RsiBollingerBandsShortTermStrategyConfig, payload["strategy"])
        self.assertEqual(
            payload["strategy"]["instrument_id"],
            payload["backtest"]["markets"][0]["instrument_id"],
        )
        self.assertEqual(
            payload["strategy"]["bar_type"],
            payload["backtest"]["markets"][0]["bar_type"],
        )
        self.assertEqual(payload["backtest"]["days"], 90)

    def test_bands_use_volume_weighted_center_and_population_deviation(self) -> None:
        bands = RsiVwmaBands(3, 2.0, 0.6)
        for rsi, volume in ((40.0, 1.0), (50.0, 2.0), (60.0, 3.0)):
            bands.update(rsi, volume)
        weighted_ema = 0.25 * 40.0 + 0.25 * 100.0 + 0.5 * 180.0
        volume_ema = 0.25 * 1.0 + 0.25 * 2.0 + 0.5 * 3.0
        center = (weighted_ema / volume_ema) * 0.6 + 50.0 * 0.4
        deviation = (200.0 / 3.0) ** 0.5
        self.assertAlmostEqual(bands.lower or 0.0, center - 2.0 * deviation)
        self.assertAlmostEqual(bands.upper or 0.0, center + 2.0 * deviation)

    def test_crosses_reverse_in_source_direction(self) -> None:
        long_result = evaluate_signal(
            previous_rsi=35.0,
            rsi=42.0,
            previous_lower=36.0,
            lower=40.0,
            previous_upper=64.0,
            upper=62.0,
            source_direction=-1,
            long_entry_price=None,
            close=100.0,
            stop_loss_factor=0.94,
        )
        self.assertEqual(long_result, (1, 1, 100.0))
        short_result = evaluate_signal(
            previous_rsi=65.0,
            rsi=58.0,
            previous_lower=38.0,
            lower=40.0,
            previous_upper=64.0,
            upper=60.0,
            source_direction=1,
            long_entry_price=100.0,
            close=101.0,
            stop_loss_factor=0.94,
        )
        self.assertEqual(short_result, (-1, -1, 100.0))

    def test_stop_loss_applies_only_to_long_source_state(self) -> None:
        common = {
            "previous_rsi": 50.0,
            "rsi": 50.0,
            "previous_lower": 35.0,
            "lower": 35.0,
            "previous_upper": 65.0,
            "upper": 65.0,
            "long_entry_price": 100.0,
            "close": 93.99,
            "stop_loss_factor": 0.94,
        }
        self.assertEqual(evaluate_signal(**common, source_direction=1), (-1, -1, 100.0))
        self.assertEqual(evaluate_signal(**common, source_direction=-1), (0, -1, 100.0))

    def test_stop_loss_uses_strict_price_comparison(self) -> None:
        result = evaluate_signal(
            previous_rsi=50.0,
            rsi=50.0,
            previous_lower=35.0,
            lower=35.0,
            previous_upper=65.0,
            upper=65.0,
            source_direction=1,
            long_entry_price=100.0,
            close=94.0,
            stop_loss_factor=0.94,
        )
        self.assertEqual(result, (0, 1, 100.0))

    def test_marketplace_keeps_assigned_version(self) -> None:
        metadata = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))
        self.assertRegex(metadata["version"], r"^\d+\.\d+\.\d+$")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_bollinger_bands_short_term_strategy import strategy as _module
from strategies.rsi_bollinger_bands_short_term_strategy.strategy import RsiBollingerBandsShortTermStrategy as _Strategy
from strategies.rsi_bollinger_bands_short_term_strategy.strategy import RsiBollingerBandsShortTermStrategyConfig as _Config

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
    assert event["strategy_slug"] == "rsi-bollinger-bands-short-term-strategy"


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
    {'short_stop_loss_pct': 0.05},
    {'short_stop_loss_pct': 100.0},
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
    assert definitions["short_stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- V3 order-path behaviour --------------------------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, bind=(), **attrs):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
             if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, "instrument_id": _INSTRUMENT, "bar_type": "BT"})
    stub = _NS(
        id="S-1", config=cfg, instrument=_NS(multiplier=1.0), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"],
                      is_flat=lambda i: not (state["long"] or state["short"])),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _exit_pending=False, _deferred_entry=None, **attrs,
    )
    stub._enter = lambda side, price=None, *a: calls.append(("enter", side)) or True
    for name in bind:
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, state


def _flat(state):
    state.update(long=False, short=False, positions=[])


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0, ts=10):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=ts)


def _closed_event():
    return _NS(instrument_id=_INSTRUMENT)


_BIND = ("_process_bar", "_latch_exit", "_average_entry", "_has_pending", "_flip",
         "on_position_closed", "_is_flat", "_submit_target", "_current_direction",
         "_risk_exit_in_progress", "_previous_values")


def _sstub(direction=0, entry_price=None, **kw):
    stub, calls, state = _stub(bind=_BIND, _previous_rsi=50.0, _previous_lower=35.0,
                               _previous_upper=65.0, _source_direction=direction,
                               _long_entry_price=entry_price, **kw)
    stub.rsi = _NS(update_raw=lambda c: None, initialized=True, value=0.5)
    stub.bands = _NS(update=lambda r, v: None, initialized=True, lower=35.0, upper=65.0)
    return stub, calls, state


def _run(stub, result=None, bar=None):
    if result is None:
        result = (0, stub._source_direction, stub._long_entry_price)
    with _patch.object(_module, "evaluate_signal", return_value=result):
        stub._process_bar(bar or _vbar(), allow_orders=True)


def test_flat_signal_enters_and_same_side_does_not_add():
    stub, calls, _ = _sstub()
    _run(stub, (1, 1, 100.0))
    assert calls == [("enter", _Side.BUY)]
    stub, calls, _ = _sstub(direction=1, entry_price=100.0, long=True)
    _run(stub, (1, 1, 100.0))
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _sstub(direction=1, entry_price=100.0, long=True)
    _run(stub, (-1, -1, 100.0))
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.SELL
    stub.on_position_closed(_closed_event())  # still long in cache -> no entry
    assert ("enter", _Side.SELL) not in calls
    stub._deferred_entry = (_Side.SELL, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.SELL)


def test_short_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, state = _sstub(direction=-1, short=True, avg=100.0)
    _run(stub, bar=_vbar(high=105.99))
    assert calls == []
    _run(stub, (1, 1, 100.0), bar=_vbar(high=106.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    assert stub._source_direction == 0
    _flat(state)
    state["pending"] = True
    _run(stub, (1, 1, 100.0))
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, (1, 1, 100.0))
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_long_source_state_from_avg_px_open():
    stub, calls, _ = _sstub(direction=0, long=True, avg=200.0)
    stub._process_bar(_vbar(close=199.0), allow_orders=True)  # real evaluate_signal
    assert calls == [] and stub._source_direction == 1 and stub._long_entry_price == 200.0


def test_restart_rebuilt_long_stop_triggers_source_reversal():
    stub, calls, _ = _sstub(direction=0, long=True, avg=100.0)
    stub._process_bar(_vbar(close=93.0), allow_orders=True)  # real evaluate_signal
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.SELL


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _sstub(direction=1, entry_price=100.0, long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _sstub(pending=True)
    _run(stub, (1, 1, 100.0))
    assert calls == []


def test_order_fraction_maps_fixed_one_btc_at_median_close():
    cfg = _v3_preset()["strategy"]
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == pytest.approx(63924.6, rel=1e-5)
