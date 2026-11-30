import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.nadaraya_watson_roc_trend import NadarayaWatsonRocTrend
from strategies.nadaraya_watson_roc_trend import NadarayaWatsonRocTrendConfig
from strategies.nadaraya_watson_roc_trend.strategy import calculate_entry_signals
from strategies.nadaraya_watson_roc_trend.strategy import calculate_exit_prices


class StrategyTests(unittest.TestCase):
    def test_fmz_source_defaults_construct_explicitly(self):
        config = NadarayaWatsonRocTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            nw_window_size=500.0,
            nw_bandwidth=8.0,
            nw_multiplier=3.0,
            roc_window_size=9,
            pip_multiplier=0.0001,
            stop_loss_pips=4.0,
            take_profit_multiplier=2.1,
        )
        strategy = NadarayaWatsonRocTrend(config)
        self.assertEqual(strategy.config.order_fraction, 0.01860175)

    def test_literal_long_signal(self):
        closes = [10.0] * 9 + [10.5, 11.0]
        self.assertEqual(
            calculate_entry_signals(closes, roc_window_size=9, nw_multiplier=3.0),
            (True, False),
        )

    def test_literal_short_threshold_and_roc(self):
        closes = [8.0] * 9 + [7.5, 7.0]
        self.assertEqual(
            calculate_entry_signals(closes, roc_window_size=9, nw_multiplier=3.0),
            (False, True),
        )
        high_prices = [100.0] * 9 + [99.0, 98.0]
        self.assertEqual(
            calculate_entry_signals(high_prices, roc_window_size=9, nw_multiplier=3.0),
            (False, False),
        )

    def test_exit_arguments_remain_tick_distances(self):
        stop, take_profit = calculate_exit_prices(
            entry_price=100.0,
            close=110.0,
            tick_size=0.01,
            pip_multiplier=0.0001,
            stop_loss_pips=4.0,
            take_profit_multiplier=2.1,
            is_long=True,
        )
        self.assertAlmostEqual(stop, 98.900004)
        self.assertAlmostEqual(take_profit, 101.1000084)

    def test_window_and_bandwidth_are_literal_no_ops(self):
        closes = [10.0] * 9 + [10.5, 11.0]
        first = calculate_entry_signals(closes, roc_window_size=9, nw_multiplier=3.0)
        config = NadarayaWatsonRocTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            nw_window_size=1.0,
            nw_bandwidth=100.0,
        )
        self.assertEqual(first, (True, False))
        self.assertEqual(config.nw_window_size, 1.0)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = NadarayaWatsonRocTrendConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            }
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(config.warmup_days, config.roc_window_size + 1)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.nadaraya_watson_roc_trend import strategy as _module
from strategies.nadaraya_watson_roc_trend.strategy import NadarayaWatsonRocTrend as _Strategy
from strategies.nadaraya_watson_roc_trend.strategy import NadarayaWatsonRocTrendConfig as _Config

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
    assert event["strategy_slug"] == "nadaraya-watson-roc-trend"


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
    {'stop_loss_pips': 1e-05},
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
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.01860175)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pips"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch and reversal (flip helpers) ---------------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTRUMENT = "X.BINANCE"


def _flip_stub(*, long=False, short=False, avg=100.0, record=True, pending=False):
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
        _exit_pending=False, _deferred_entry=None,
    )
    stub._enter = lambda side, price, *a: calls.append(("enter", side))
    for name in ("_risk_exit_hit", "_flip", "on_position_closed", "_latch_exit", "_is_flat",
                 "_has_pending", "on_bar"):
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


def _run(stub, direction, bar=None):
    stub.instrument = _NS(price_increment=_NS(as_double=lambda: 0.01))
    for name in ("_bracket_hit", "_refresh_brackets", "_clear_brackets", "_avg_entry"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    stub._advance = lambda bar, trade: {1: (True, False), -1: (False, True), 0: (False, False)}[direction]
    stub.on_bar(bar or _vbar())


def _arm(stub, *, long):
    stub._stop_price, stub._take_profit_price = (95.0, 110.0) if long else (105.0, 90.0)


def test_flat_signal_enters():
    stub, calls, _ = _flip_stub()
    stub._stop_price = stub._take_profit_price = 0.0
    _run(stub, 1)
    assert calls == [("enter", _Side.BUY)]


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, state = _flip_stub(short=True)
    _arm(stub, long=False)
    _run(stub, 1)
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == _Side.BUY
    stub.on_position_closed(_closed_event())  # still short in cache -> no entry
    assert ("enter", _Side.BUY) not in calls
    stub._deferred_entry = (_Side.BUY, 100.0)
    _flat(state)
    stub.on_position_closed(_closed_event())
    assert calls[-1] == ("enter", _Side.BUY)


def test_bracket_stop_latches_reduce_only_close():
    stub, calls, state = _flip_stub(long=True, avg=100.0)
    _arm(stub, long=True)
    _run(stub, 0, _vbar(low=95.01))
    assert calls == []
    _arm(stub, long=True)
    _run(stub, 1, _vbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(state)
    state["pending"] = True
    _run(stub, 1)
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _run(stub, 1)
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_bracket_stop():
    stub, calls, _ = _flip_stub(short=True, avg=100.0)
    _arm(stub, long=False)
    _run(stub, 0, _vbar(high=105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _flip_stub(long=True, record=False)
    stub._stop_price = stub._take_profit_price = 0.0
    _run(stub, 0)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_restart_position_rebuilds_bracket_from_avg_px_open():
    from strategies.nadaraya_watson_roc_trend.strategy import calculate_exit_prices

    stub, calls, _ = _flip_stub(long=True, avg=200.0)
    stub._stop_price = stub._take_profit_price = 0.0
    _run(stub, 0, _vbar(high=200.5, low=199.5, close=200.0))
    assert calls == []
    stop, target = calculate_exit_prices(
        entry_price=200.0, close=200.0, tick_size=0.01, pip_multiplier=0.0001,
        stop_loss_pips=4.0, take_profit_multiplier=2.1, is_long=True,
    )
    assert stub._stop_price == pytest.approx(stop) and stub._take_profit_price == pytest.approx(target)
    _run(stub, 0, _vbar(high=200.5, low=stop, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_pending_order_blocks_entry():
    stub, calls, _ = _flip_stub(pending=True)
    stub._stop_price = stub._take_profit_price = 0.0
    _run(stub, 1)
    assert calls == []
