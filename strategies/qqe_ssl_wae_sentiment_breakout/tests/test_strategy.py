import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.qqe_ssl_wae_sentiment_breakout import (
    QqeSslWaeSentimentBreakout,
    QqeSslWaeSentimentBreakoutConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 10:.2f}"),
        low=Price.from_str(f"{close - 10:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("12.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = QqeSslWaeSentimentBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = QqeSslWaeSentimentBreakout(config)
        self.assertEqual(strategy.config.ssl_baseline_length, 60)

    def test_advance_numeric_path(self):
        strategy = QqeSslWaeSentimentBreakout(
            QqeSslWaeSentimentBreakoutConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
            ),
        )
        for i in range(80):
            result = strategy._advance(_make_bar(70000.0 + i * 5.0, index=i), trade=False)
            if i < 79:
                self.assertIsNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.qqe_ssl_wae_sentiment_breakout import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.QqeSslWaeSentimentBreakout
SLUG = "qqe-ssl-wae-sentiment-breakout"
V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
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
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return strategy_module.QqeSslWaeSentimentBreakoutConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




OTHER_BAR = BarType.from_str(V3_INSTRUMENT + "-12-HOUR-LAST-EXTERNAL")
BOUND = ("_stop_hit", "_latch_exit", "_is_flat", "_strategy_entry", "_bracket_hit", "_restore_brackets", "_restore_bracket", "_restore_take_profit", "_restore_stops", "_bracket_levels",
         "_manage_brackets", "_manage_exits", "_arm_brackets", "_arm_bracket", "_arm_entry", "_clear_brackets",
         "_clear_bracket", "_reset_position_state", "_open", "_risk_exit", "_partial_close")


def _v3stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None, **attrs):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, quantity=10.0, is_long=long)]
                 if (long or short) else [])
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    cfg = {**_preset()["strategy"], "instrument_id": V3_INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR,
        instrument=SimpleNamespace(make_qty=lambda raw, round_down=True: raw),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
    )
    stub._enter = lambda side, price: calls.append(("enter", side, price))
    for name in BOUND:
        if hasattr(CLS, name):
            setattr(stub, name, MethodType(getattr(CLS, name), stub))
    for key, value in attrs.items():
        setattr(stub, key, value)
    return stub, calls, state


def _mbar(high, low, close, bar_type=None):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=bar_type or V3_BAR, high=value(high), low=value(low),
                           close=value(close), open=value(close), volume=value(1.0), ts_event=0)


def _closed():
    return SimpleNamespace(instrument_id=V3_INSTRUMENT)


LATCHED = [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


NO_SIG = {"long_entry": False, "short_entry": False, "exit_long": False, "exit_short": False}
BUY_SIG = {**NO_SIG, "long_entry": True}
SELL_SIG = {**NO_SIG, "short_entry": True}
from collections import deque  # noqa: E402


def _fstub(signals, stop=0.0, pnl=False, **kw):
    stub, calls, state = _v3stub(_advance=lambda bar, trade: signals, _stop_price=stop,
                                 _lows=deque([97.0] * 10), _highs=deque([104.0] * 10),
                                 _open_pnl_positive=lambda close: pnl, **kw)
    stub._enter = lambda side, price: calls.append(("enter", side, price, stub._stop_price))
    return stub, calls, state


def test_flat_entries_arm_swing_stop():
    stub, calls, _ = _fstub(BUY_SIG)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0, 97.0)]
    stub, calls, _ = _fstub(SELL_SIG)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0, 104.0)]


def test_no_entry_while_in_position_or_pending():
    stub, calls, _ = _fstub(SELL_SIG, long=True, stop=90.0)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == []
    stub, calls, _ = _fstub(BUY_SIG, pending=True)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == []


def test_swing_stop_latches_reduce_only_close():
    stub, calls, _ = _fstub(NO_SIG, long=True, stop=95.0)
    CLS.on_bar(stub, _mbar(101.0, 95.01, 96.0))
    assert calls == []
    CLS.on_bar(stub, _mbar(101.0, 95.0, 96.0))
    assert calls == LATCHED and stub._exit_pending is True
    stub, calls, _ = _fstub(NO_SIG, short=True, stop=105.0)
    CLS.on_bar(stub, _mbar(105.0, 99.0, 104.0))
    assert calls == LATCHED


def test_profit_only_ssl_exit():
    stub, calls, _ = _fstub({**NO_SIG, "exit_long": True}, long=True, stop=90.0, pnl=False)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == []
    stub, calls, _ = _fstub({**NO_SIG, "exit_long": True}, long=True, stop=90.0, pnl=True)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]


def test_restart_position_without_recorded_stop_is_latched_closed():
    stub, calls, _ = _fstub(NO_SIG, long=True)
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == LATCHED and stub._exit_pending is True


def test_restart_position_without_strategy_record_is_latched_closed():
    stub, calls, _ = _fstub(NO_SIG, short=True, stop=150.0, open_positions=[])
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert calls == LATCHED


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _fstub(BUY_SIG, pending=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _mbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1][:3] == ("enter", OrderSide.BUY, 100.0)


if __name__ == "__main__":
    unittest.main()
