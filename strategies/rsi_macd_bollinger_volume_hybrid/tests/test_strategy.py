import json
import unittest
from collections import deque
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

import strategies.rsi_macd_bollinger_volume_hybrid as strategy_package
from strategies.rsi_macd_bollinger_volume_hybrid import RsiMacdBollingerVolumeHybridConfig
from strategies.rsi_macd_bollinger_volume_hybrid import RsiMacdBollingerVolumeHybridStrategy
from strategies.rsi_macd_bollinger_volume_hybrid.strategy import population_standard_deviation
from strategies.rsi_macd_bollinger_volume_hybrid.strategy import signal_flags


class StrategyTests(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self):
        self.assertEqual(
            strategy_package.__all__,
            ["RsiMacdBollingerVolumeHybridConfig", "RsiMacdBollingerVolumeHybridStrategy"],
        )

    def test_source_defaults_construct_explicitly(self):
        config = RsiMacdBollingerVolumeHybridConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            rsi_period=14,
            macd_short_period=12,
            macd_long_period=26,
            macd_signal_period=9,
            sma_period=20,
            bollinger_multiplier=2.0,
            volume_spike_multiplier=1.5,
            short_term_ma_period=50,
            long_term_ma_period=200,
            liquidity_zone_period=50,
            order_fraction=0.10,
            warmup_days=10,
        )
        strategy = RsiMacdBollingerVolumeHybridStrategy(config)
        self.assertEqual(strategy.config.long_term_ma_period, 200)
        self.assertEqual(strategy.config.order_fraction, 0.10)

    def test_each_buy_branch_preserves_long_direction(self):
        shared = {
            "rsi": 50.0,
            "macd_histogram": 0.0,
            "close": 100.0,
            "upper_band": 110.0,
            "lower_band": 90.0,
            "volume_spike": False,
            "trend_up": False,
            "trend_down": False,
            "previous_highest": 105.0,
            "previous_lowest": 95.0,
            "liquidity_high": 120.0,
            "liquidity_low": 80.0,
        }

        rsi_branch = dict(shared, rsi=29.0, close=89.0)
        macd_branch = dict(shared, macd_histogram=1.0, trend_up=True, close=106.0)
        volume_branch = dict(shared, volume_spike=True, close=111.0)
        for values in (rsi_branch, macd_branch, volume_branch):
            buy_signal, sell_signal = signal_flags(**values)
            self.assertTrue(buy_signal)
            self.assertFalse(sell_signal)

    def test_sell_signal_is_an_exit_condition_not_a_short_entry(self):
        buy_signal, sell_signal = signal_flags(
            rsi=71.0,
            macd_histogram=1.0,
            close=111.0,
            upper_band=110.0,
            lower_band=90.0,
            volume_spike=False,
            trend_up=False,
            trend_down=False,
            previous_highest=105.0,
            previous_lowest=95.0,
            liquidity_high=120.0,
            liquidity_low=80.0,
        )
        self.assertFalse(buy_signal)
        self.assertTrue(sell_signal)

    def test_population_deviation_matches_source_band_calculation(self):
        self.assertAlmostEqual(population_standard_deviation(deque([1.0, 2.0, 3.0])), (2.0 / 3.0) ** 0.5)

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = dict(preset["strategy"])
        config = RsiMacdBollingerVolumeHybridConfig(
            instrument_id=InstrumentId.from_str(strategy_values.pop("instrument_id")),
            bar_type=BarType.from_str(strategy_values.pop("bar_type")),
            **strategy_values,
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id.venue.value, market["venue"])
        self.assertGreaterEqual(config.warmup_days * 24, config.long_term_ma_period)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.rsi_macd_bollinger_volume_hybrid import strategy as _module
from strategies.rsi_macd_bollinger_volume_hybrid.strategy import RsiMacdBollingerVolumeHybridStrategy as _Strategy
from strategies.rsi_macd_bollinger_volume_hybrid.strategy import RsiMacdBollingerVolumeHybridConfig as _Config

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
        result = _Strategy._quantity(stub, 100.0)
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
    assert event["strategy_slug"] == "rsi-macd-bollinger-volume-hybrid"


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
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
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
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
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


# --- V3 behaviour: risk exit, latch, restart -----------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=100.2, low=99.8, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=0):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg, quantity=_NS(as_double=lambda: 1.0))]
            if (long or short) and record else []}
    cfg = {**_v3_preset()["strategy"], "instrument_id": _INSTR, "bar_type": "BT",}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=_NS(**cfg),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar: (lambda s: (s == 1, s == -1))(live["signal"]),
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side)),
    )
    for name in ('_stop_hit', '_entry_price', '_latch_exit', '_is_flat',):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _run(stub, bar=None):
    bar = bar or _mbar()
    _Strategy.on_bar(stub, bar)


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters():
    stub, calls, _ = _stub(signal=1)
    _run(stub)
    assert calls == [("enter", _Side.BUY)]


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(long=True, signal=1)
    _run(stub)
    assert _entries(calls) == [] and ("close", True) not in calls


def test_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True)
    _run(stub, _mbar(low=95.01))
    assert calls == []
    live["signal"] = 1
    _run(stub, _mbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _run(stub)
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _run(stub)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _run(stub, _mbar(high=201.0, low=190.5, close=200.0))
    assert calls == []
    _run(stub, _mbar(high=201.0, low=190.0, close=200.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _run(stub)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _ = _stub(pending=True, signal=1)
    _run(stub)
    assert calls == []


def test_sell_signal_closes_long_reduce_only_and_never_shorts():
    stub, calls, _ = _stub(long=True, signal=-1)
    _run(stub)
    assert calls == [("close", True)]
    flat, flat_calls, _ = _stub(signal=-1)
    _run(flat)
    assert flat_calls == []


if __name__ == "__main__":
    unittest.main()
