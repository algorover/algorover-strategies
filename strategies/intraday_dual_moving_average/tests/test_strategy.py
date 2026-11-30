import ast
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.intraday_dual_moving_average import (
    IntradayDualMovingAverage,
    IntradayDualMovingAverageConfig,
)
from strategies.intraday_dual_moving_average import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
C = IntradayDualMovingAverage


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class IntradayDualMovingAverageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = IntradayDualMovingAverageConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL",
            ),
            short_period=10,
            long_period=40,
            market_session="0915-1455",
            warmup_days=1,
        )
        IntradayDualMovingAverage(config)

    def test_cross_signal_preserves_direction(self):
        signal = IntradayDualMovingAverage._cross_signal
        self.assertEqual(signal(99.0, 100.0, 101.0, 100.0), (True, False))
        self.assertEqual(signal(101.0, 100.0, 99.0, 100.0), (False, True))
        self.assertEqual(signal(99.0, 100.0, 99.5, 100.0), (False, False))

    def test_session_boundaries_and_forced_flattening_window(self):
        start, end = IntradayDualMovingAverage._parse_session("0915-1455")
        in_session = IntradayDualMovingAverage._in_session
        self.assertFalse(in_session(9 * 60 + 14, start, end))
        self.assertTrue(in_session(9 * 60 + 15, start, end))
        self.assertTrue(in_session(14 * 60 + 54, start, end))
        self.assertFalse(in_session(14 * 60 + 55, start, end))

    def test_invalid_session_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "valid HHMM-HHMM"):
            IntradayDualMovingAverage._parse_session("2500-1455")

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy["instrument_id"])
        bar_type = BarType.from_str(strategy["bar_type"])
        config = IntradayDualMovingAverageConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            short_period=strategy["short_period"],
            long_period=strategy["long_period"],
            market_session=strategy["market_session"],
            stop_loss_pct=strategy["stop_loss_pct"],
            order_fraction=strategy["order_fraction"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )
        IntradayDualMovingAverage(config)
        self.assertEqual(str(bar_type.instrument_id), str(instrument_id))
        self.assertLess(config.short_period, config.long_period)
        self.assertGreater(config.order_fraction, 0)
        self.assertGreaterEqual(config.warmup_days * 24 * 60, config.long_period)

    def test_marketplace_manifest_version(self):
        payload = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertEqual(payload["manifest_version"], 2)


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = IntradayDualMovingAverage._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == json.loads((PACKAGE / "marketplace.json").read_text())["slug"]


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


BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")
IN_SESSION = int(datetime(2026, 7, 1, 10, 0, tzinfo=timezone.utc).timestamp() * 1e9)
OUT_SESSION = int(datetime(2026, 7, 1, 16, 0, tzinfo=timezone.utc).timestamp() * 1e9)


def _market_bar(high, low, close, ts=IN_SESSION):
    return SimpleNamespace(bar_type=BAR, ts_event=ts, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    start, end = C._parse_session("0915-1455")
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _pending_entry=None, _session_start=start, _session_end=end,
        _in_session=C._in_session,
        _advance=lambda bar, emit_signal: signals,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(C, name), stub))
    return stub, calls, state


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False))
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._pending_entry == (OrderSide.BUY, 100.5)
    state["positions"] = []
    C.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    C.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=(False, True))
    C.on_bar(stub2, _market_bar(101.0, 99.0, 100.5))
    state2["positions"] = []
    stub2._has_pending_orders = lambda: True
    C.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_out_of_session_flattens_and_does_not_enter():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True))
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.0, ts=OUT_SESSION))
    assert calls == [("close", INSTRUMENT, True)]


def test_long_stop_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    C.on_bar(stub, _market_bar(101.0, 97.1, 98.0))
    assert calls == []
    stub._advance = lambda bar, emit_signal: (False, True)
    C.on_bar(stub, _market_bar(101.0, 97.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._pending_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    C.on_bar(stub, _market_bar(102.9, 99.0, 100.0))
    assert calls == []
    C.on_bar(stub, _market_bar(103.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    C.on_bar(stub, _market_bar(201.0, 194.1, 195.0))
    assert calls == []
    C.on_bar(stub, _market_bar(201.0, 194.0, 195.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False))
    stub._exit_pending = True
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending_orders = lambda: False
    C.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return IntradayDualMovingAverageConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"order_fraction": 1.2, "max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        C(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = C(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Legacy fixed 1 SOL at the median SOLUSDT daily close 75.065 (2026-05-22..2026-08-20).
    assert strategy.config.initial_capital * strategy.config.order_fraction == pytest.approx(75.065, rel=0.01)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
