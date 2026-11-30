import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.keltner_pivot_sr_mtf_flip import KeltnerPivotSrMtfFlip, KeltnerPivotSrMtfFlipConfig


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 1:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = KeltnerPivotSrMtfFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
        )
        KeltnerPivotSrMtfFlip(config)

    def test_advance_numeric_path(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = KeltnerPivotSrMtfFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            kc_length=5,
            pivot_left=3,
            pivot_right=2,
            sr_pivot_period=3,
            ma_short_length=3,
            ma_long_length=5,
            htf_ma_length=3,
        )
        strategy = KeltnerPivotSrMtfFlip(config)
        strategy._htf_ready = True
        strategy._htf_ma = 100.0
        strategy._recent_resistance = 50.0
        strategy._recent_support = 40.0
        price = 100.0
        for index in range(80):
            strategy._advance(_bar(bar_type, price, index), trade=False)
            price += 0.5
        self.assertTrue(strategy._kc_ema.initialized)


import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402,F811
from nautilus_trader.model.enums import OrderSide  # noqa: E402,F811
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402,F811

from strategies.keltner_pivot_sr_mtf_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
Strategy = strategy_module.KeltnerPivotSrMtfFlip
CONFIG_CLS = strategy_module.KeltnerPivotSrMtfFlipConfig
SIZE_METHOD = "_qty"
SLUG = "keltner-pivot-sr-mtf-flip"
LEGACY_NOTIONAL = 0.3
INVALID = [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5},
           {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}]
STOP_PARAMS = ["stop_loss_pct"]

# --- Strategy Refactor V3 contract -------------------------------------------------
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


# --- Stop / latch / reversal behaviour (stubbed engine) -------------------------------

INSTRUMENT = "TEST-PERP.BINANCE"
BAR = BarType.from_str(_preset()["strategy"]["bar_type"])
HTF = BarType.from_str(_preset()["strategy"]["instrument_id"] + "-" + _preset()["strategy"]["htf_bar_spec"])
BOUND = ["_stop_hit", "_latch_exit", "_is_flat", "_stage", "_trade"]
STOP = _preset()["strategy"]["stop_loss_pct"]
BASE = {"close": 100.0, "entry_long": False, "exit_long": False, "entry_short": False,
        "exit_short": False, "ma_short": 10.0, "ma_long": 5.0, "atr_exit": 1.0}
SIG_LONG = {**BASE, "entry_long": True}
SIG_SHORT = {**BASE, "entry_short": True}


def _market_bar(high, low, close=100.0):
    return SimpleNamespace(bar_type=BAR,
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, htf_bar_type=HTF, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=BAR, stop_loss_pct=STOP,
                               allow_long=True, allow_short=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _entry_price=0.0, _recent_support1=99.5,
        _advance=lambda bar, trade: calls.append(("advance", trade)) or (
            (BASE if signals is None else signals) if trade else None),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(Strategy, name), stub))
    return stub, calls, state


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def _orders(calls):
    return [c for c in calls if c[0] != "advance"]


def test_flat_signal_enters_directly():
    stub, calls, _ = _bar_stub(signals=SIG_SHORT)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert _orders(calls) == [("enter", OrderSide.SELL, 100.0)]


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(long=True, signals=SIG_SHORT)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    state["positions"], state["long"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_same_bar_long_exit_and_reentry_is_deferred_with_single_close():
    signals = {**SIG_LONG, "exit_long": True, "ma_short": 10.0, "ma_long": 5.0, "atr_exit": 2.0}
    # exit_long gate: ma_short < ma_long + 3*atr_exit (10 < 11) -> close; entry needs ma_short > ma_long.
    stub, calls, state = _bar_stub(long=True, signals=signals)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"], state["long"] = [], False
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=SIG_LONG)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0))
    Strategy.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, state2 = _bar_stub(short=True, signals=SIG_LONG)
    Strategy.on_bar(stub2, _market_bar(100.0, 100.0))
    state2["positions"], state2["short"] = [], False
    stub2._has_pending = lambda: True
    Strategy.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not _entries(calls2)


def test_long_stop_from_actual_average_entry_latches_without_entry():
    level = 100.0 * (100.0 - STOP) / 100.0
    stub, calls, _ = _bar_stub(long=True)
    Strategy.on_bar(stub, _market_bar(100.0, level + 0.01))
    assert not _orders(calls)
    stub, calls, _ = _bar_stub(long=True, signals=SIG_SHORT)
    Strategy.on_bar(stub, _market_bar(100.0, level))
    assert _orders(calls)[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not _entries(calls) and stub._exit_pending is True
    assert ("advance", False) in calls  # indicators stay in step on the stop bar


def test_short_stop_from_actual_average_entry():
    level = 100.0 * (100.0 + STOP) / 100.0
    stub, calls, _ = _bar_stub(short=True)
    Strategy.on_bar(stub, _market_bar(level - 0.01, 100.0))
    assert not _orders(calls)
    Strategy.on_bar(stub, _market_bar(level, 100.0))
    assert _orders(calls)[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed_via_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _bar_stub(short=True, avg_px_open=0.0)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=SIG_LONG)
    stub._exit_pending = True
    Strategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    stub._has_pending = lambda: False
    Strategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert stub._exit_pending is False


def test_same_side_signal_does_not_add_exposure():
    stub, calls, _ = _bar_stub(short=True, signals=SIG_SHORT)
    Strategy.on_bar(stub, _market_bar(100.0, 100.0))
    assert not _orders(calls)


if __name__ == "__main__":
    unittest.main()
