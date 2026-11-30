import unittest
from datetime import datetime
from datetime import timezone

from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.heikin_sma_smooth_long_bracket import (
    HeikinSmaSmoothLongBracket,
    HeikinSmaSmoothLongBracketConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(
    *,
    index: int,
    open_: float,
    high: float,
    low: float,
    close: float,
) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = HeikinSmaSmoothLongBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HeikinSmaSmoothLongBracket(config)
        self.assertEqual(strategy.config.stop_loss_pct, 0.02)

    def test_advance_warmup_path(self):
        config = HeikinSmaSmoothLongBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = HeikinSmaSmoothLongBracket(config)
        for index in range(1, 6):
            close = 100.0 + index
            strategy._advance(
                _make_bar(index=index, open_=close - 1, high=close + 1, low=close - 2, close=close),
                trade=False,
            )
        result = strategy._advance(
            _make_bar(index=6, open_=105.0, high=107.0, low=104.0, close=106.0),
            trade=True,
        )
        self.assertIsNotNone(result)
        self.assertIn("bullish", result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.heikin_sma_smooth_long_bracket import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
BULL = {"bullish": True, "bearish": False}
BEAR = {"bullish": False, "bearish": True}
FLAT = {"bullish": False, "bearish": False}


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
        result = HeikinSmaSmoothLongBracket._qty(stub, 100.0)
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
    assert float(one) == pytest.approx(100000.0 * 0.3 / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * 100000.0 * 0.3 / 200.0, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "heikin-sma-smooth-long-bracket"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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


def _bar_stub(*, long=False, pending=False, state=FLAT, avg_px_open=100.0, open_positions=None,
              stop=0.0, take=0.0, enter_ok=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    holder = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=0.02, take_profit_pct=0.04),
        portfolio=SimpleNamespace(is_net_long=lambda i: long),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _exit_pending=False, _stop_price=stop, _take_profit_price=take,
        _advance=lambda bar, trade: state,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)) or enter_ok,
    )
    for name in ("_rebuild_brackets", "_latch_exit", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(HeikinSmaSmoothLongBracket, name), stub))
    return stub, calls, holder


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_bullish_entry_sets_brackets_from_signal_close():
    stub, calls, _ = _bar_stub(state=BULL)
    HeikinSmaSmoothLongBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    assert stub._stop_price == pytest.approx(98.0)
    assert stub._take_profit_price == pytest.approx(104.0)


def test_rejected_sizing_leaves_no_brackets():
    stub, calls, _ = _bar_stub(state=BULL, enter_ok=False)
    HeikinSmaSmoothLongBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._stop_price == 0.0 and stub._take_profit_price == 0.0


def test_stop_bracket_latches_reduce_only_without_reentry():
    stub, calls, _ = _bar_stub(long=True, state=BULL, stop=98.0, take=104.0)
    HeikinSmaSmoothLongBracket.on_bar(stub, _market_bar(101.0, 97.9, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0


def test_take_profit_bracket_latches_reduce_only():
    stub, calls, _ = _bar_stub(long=True, state=FLAT, stop=98.0, take=104.0)
    HeikinSmaSmoothLongBracket.on_bar(stub, _market_bar(104.0, 101.0, 103.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_rebuilds_brackets_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, state=FLAT, avg_px_open=200.0)
    HeikinSmaSmoothLongBracket.on_bar(stub, _market_bar(205.0, 197.0, 200.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(196.0)
    assert stub._take_profit_price == pytest.approx(208.0)
    HeikinSmaSmoothLongBracket.on_bar(stub, _market_bar(201.0, 195.0, 196.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_with_already_crossed_stop_exits_immediately():
    stub, calls, _ = _bar_stub(long=True, state=BULL, avg_px_open=200.0)
    HeikinSmaSmoothLongBracket.on_bar(stub, _market_bar(199.0, 190.0, 191.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_long_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, state=FLAT, open_positions=[])
    HeikinSmaSmoothLongBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, state=BULL)
    stub._exit_pending = True
    HeikinSmaSmoothLongBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    HeikinSmaSmoothLongBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_bearish_color_closes_reduce_only_and_pending_blocks_entry():
    stub, calls, _ = _bar_stub(long=True, state=BEAR, stop=98.0, take=104.0)
    HeikinSmaSmoothLongBracket.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(pending=True, state=BULL)
    HeikinSmaSmoothLongBracket.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == []


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return HeikinSmaSmoothLongBracketConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.0005},
    {"stop_loss_pct": 1.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        HeikinSmaSmoothLongBracket(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = HeikinSmaSmoothLongBracket(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    venues = [preset["backtest"]["venues"]["BINANCE"]] + [
        venue for variant in preset["backtest"].get("venue_variants", {}).values()
        for venue in variant["venues"].values()
    ]
    for venue in venues:
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"]
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
