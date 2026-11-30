import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mtf_macd_heatmap_align_bracket_flip import (
    MtfMacdHeatmapAlignBracketFlip,
    MtfMacdHeatmapAlignBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MtfMacdHeatmapAlignBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL"),
        )
        strategy = MtfMacdHeatmapAlignBracketFlip(config)
        self.assertEqual(strategy.config.macd_fast, 9)

    def test_macd_tracker_synthetic(self):
        config = MtfMacdHeatmapAlignBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-6-HOUR-LAST-EXTERNAL"),
            macd_fast=3,
            macd_slow=5,
            macd_signal=3,
        )
        strategy = MtfMacdHeatmapAlignBracketFlip(config)
        tracker = strategy._macd_trackers[0]
        for i in range(40):
            tracker.update(100.0 + i * 0.3)
        self.assertTrue(tracker.initialized)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.mtf_macd_heatmap_align_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.MtfMacdHeatmapAlignBracketFlip
CONFIG_CLS = strategy_module.MtfMacdHeatmapAlignBracketFlipConfig
SIZE_METHOD = "_qty"
SLUG = "mtf-macd-heatmap-align-bracket-flip"
SIZE_METHOD = "_qty"
LEGACY_NOTIONAL = 0.3
INVALID = [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
           {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 1.0}]
STOP_PARAMS = []
SIGNAL_ATTR = "_signal"
LONG_SIG = 1
SHORT_SIG = -1
NONE_SIG = 0
STOP_CFG = {"stop_loss_pct": 0.2, "take_profit_1_pct": 0.2, "take_profit_2_pct": 0.3,
            "tp1_fraction": 0.5}
STOP_PCT = None
REBUILT_LONG_STOP_200 = 160.0
REBUILT_SHORT_STOP_200 = 240.0
EXTRA_BOUND = ["_arm_bracket", "_reset_position_state", "_on_signal_bar"]
EXTRA_STUB = {"_macd_trackers": [], "_tf_index": lambda bar_type: None, "_stop_price": 0.0,
              "_tp1_price": 0.0, "_tp2_price": 0.0, "_tp1_taken": False, "_entry_price": 0.0,
              "_is_long_pos": False}


def _entry_stub(qty=3.0, **state):
    orders = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", **STOP_CFG),
        **{"order_factory": SimpleNamespace(market=lambda **kw: kw),
           "submit_order": orders.append, "_qty": lambda price: qty,
           "instrument": SimpleNamespace(multiplier=1.0), **EXTRA_STUB, **state},
    )
    for name in EXTRA_BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, orders


def test_restart_bracket_rebuilt_from_average_entry_then_hit_latches():
    stub, calls, _ = _bar_stub(long=True, signal=NONE_SIG, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(201.0, REBUILT_LONG_STOP_200 + 1.0, 200.0))
    assert not calls
    Strategy.on_bar(stub, _market_bar(201.0, REBUILT_LONG_STOP_200 - 0.1, 200.0))
    assert calls[:2] == [("cancel",), ("close", True)] and stub._exit_pending is True
    assert not _entries(calls)
    stub, calls, _ = _bar_stub(short=True, signal=NONE_SIG, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(REBUILT_SHORT_STOP_200 + 0.1, 199.0, 200.0))
    assert calls[:2] == [("cancel",), ("close", True)] and not _entries(calls)


def test_bracket_armed_only_for_approved_entry():
    stub, orders = _entry_stub()
    Strategy._enter(stub, OrderSide.SELL, 100.0)
    assert len(orders) == 1 and stub._stop_price == pytest.approx(120.0)
    assert stub._tp1_price == pytest.approx(80.0) and stub._tp2_price == pytest.approx(70.0)
    stub, orders = _entry_stub(qty=None)
    Strategy._enter(stub, OrderSide.BUY, 100.0)
    assert not orders and stub._stop_price == 0.0


def test_tp1_partial_is_reduce_only_path_and_tp2_latches():
    stub, calls, _ = _bar_stub(long=True, signal=NONE_SIG, avg_px_open=100.0)
    stub._close_fraction = lambda fraction: calls.append(("partial", fraction))
    Strategy.on_bar(stub, _market_bar(121.0, 99.0, 120.0))
    assert calls == [("partial", 0.5)] and stub._tp1_taken is True and not stub._exit_pending
    Strategy.on_bar(stub, _market_bar(131.0, 125.0, 130.0))
    assert calls[1:3] == [("cancel",), ("close", True)] and stub._stop_price == 0.0


def test_preset_duplicate_tf_leaves_a_tracker_unfed_flagged():
    strategy = Strategy(_config())
    assert strategy._tf_bar_types[2] == strategy._tf_bar_types[3]
    assert strategy._tf_index(strategy._tf_bar_types[3]) == 2


def test_close_fraction_submits_reduce_only_market_order():
    orders = []
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE"), _is_long_pos=True,
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(quantity=3.0)]),
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: raw),
        order_factory=SimpleNamespace(market=lambda **kw: kw), submit_order=orders.append,
    )
    Strategy._close_fraction(stub, 0.5)
    assert orders == [{"instrument_id": "TEST-PERP.BINANCE", "order_side": OrderSide.SELL,
                       "quantity": 1.5, "reduce_only": True}]

# Requires module globals: PACKAGE, Strategy, CONFIG_CLS, strategy_module, SIZE_METHOD,
# SLUG, LEGACY_NOTIONAL (leverage x order_fraction of the legacy preset), INVALID
# (list of invalid config overrides) and STOP_PARAMS (loss/stop parameter names).


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(Strategy, SIZE_METHOD)(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CONFIG_CLS(**cfg)


def test_invalid_config_rejected():
    for overrides in INVALID:
        with pytest.raises(ValueError):
            Strategy(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Strategy(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(LEGACY_NOTIONAL)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop_param in STOP_PARAMS:
        assert definitions[stop_param]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds





# --- Reversal / loss-exit behaviour (stubbed engine) ---------------------------------
# Requires LONG_SIG / SHORT_SIG / NONE_SIG (values returned by the stubbed signal method
# SIGNAL_ATTR), STOP_CFG (config attributes used by the risk exit) and STOP_PCT.

BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
BOUND = [name for name in ("_stop_hit", "_latch_exit", "_is_flat", "_avg_entry", "_stage")
         if hasattr(Strategy, name)] + EXTRA_BOUND


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=BAR, ts_event=10**19,
                           open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           volume=SimpleNamespace(as_double=lambda: 1.0))


def _bar_stub(*, long=False, short=False, pending=False, signal=NONE_SIG, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    st = {"positions": positions if open_positions is None else open_positions,
          "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=BAR,
        config=SimpleNamespace(instrument_id="TEST-PERP.BINANCE", bar_type=BAR, **STOP_CFG),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"],
                                  is_net_short=lambda i: st["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    setattr(stub, SIGNAL_ATTR, lambda *a, **k: signal)
    for key, value in EXTRA_STUB.items():
        setattr(stub, key, value)
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    hook = globals().get("STUB_HOOK")
    if hook is not None:
        hook(stub, st)
    return stub, calls, st


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _closed(stub):
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))


def test_flat_signal_enters_directly():
    stub, calls, _ = _bar_stub(signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    if SHORT_SIG is not None:
        stub, calls, _ = _bar_stub(signal=SHORT_SIG)
        Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
        assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    if SHORT_SIG is None:
        pytest.skip("long-only source has no reversal")
    stub, calls, st = _bar_stub(short=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("close", True)] and stub._deferred_entry == (OrderSide.BUY, 100.0)
    st["positions"], st["short"] = [], False
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    if SHORT_SIG is None:
        pytest.skip("long-only source has no reversal")
    stub, calls, _ = _bar_stub(long=True, signal=SHORT_SIG)
    Strategy.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    _closed(stub)
    assert not _entries(calls)
    stub2, calls2, st2 = _bar_stub(long=True, signal=SHORT_SIG)
    Strategy.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    st2["positions"], st2["long"] = [], False
    stub2._has_pending = lambda: True
    _closed(stub2)
    assert not _entries(calls2)


def test_percent_stop_uses_actual_average_entry_and_latches_without_entry():
    if STOP_PCT is None:
        pytest.skip("bracket stop covered by package-specific tests")
    lower = 100.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, lower + 0.01, lower + 1.0))
    assert ("cancel",) not in calls and ("close", True) not in calls
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=100.0)
    Strategy.on_bar(stub, _market_bar(100.0, lower, lower + 1.0))  # exact boundary
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True
    if SHORT_SIG is not None:
        upper = 100.0 * (100.0 + STOP_PCT) / 100.0
        stub, calls, _ = _bar_stub(short=True, signal=SHORT_SIG, avg_px_open=100.0)
        Strategy.on_bar(stub, _market_bar(upper, 100.0, upper - 1.0))
        assert calls == [("cancel",), ("close", True)] and not _entries(calls)


def test_restart_stop_rebuilt_from_average_entry_without_strategy_state():
    if STOP_PCT is None:
        pytest.skip("bracket stop rebuild covered by package-specific tests")
    lower = 200.0 * (100.0 - STOP_PCT) / 100.0
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, avg_px_open=200.0)
    Strategy.on_bar(stub, _market_bar(201.0, lower + 0.5, 200.0))
    assert not calls
    Strategy.on_bar(stub, _market_bar(201.0, lower, 200.0))
    assert calls[:2] == [("cancel",), ("close", True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG, open_positions=[])
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert ("close", True) in calls and stub._exit_pending is True and not _entries(calls)


def test_exit_latch_holds_until_flat_then_signal_may_reenter():
    stub, calls, _ = _bar_stub(pending=True, signal=LONG_SIG)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert stub._exit_pending is False and _entries(calls)[-1][1] == OrderSide.BUY


def test_same_side_signal_does_not_add_exposure_and_pending_blocks_entry():
    stub, calls, _ = _bar_stub(long=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
    stub, calls, _ = _bar_stub(pending=True, signal=LONG_SIG)
    Strategy.on_bar(stub, _market_bar(101.0, 99.5, 100.0))
    assert not calls
