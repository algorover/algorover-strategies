import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mfi_stochrsi_macd_quad_confirm_bracket_long import (
    MfiStochRsiMacdQuadConfirmBracketLong,
    MfiStochRsiMacdQuadConfirmBracketLongConfig,
)
from strategies.mfi_stochrsi_macd_quad_confirm_bracket_long import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
STRATEGY_CLS = MfiStochRsiMacdQuadConfirmBracketLong
SIZING = "_qty"


class MfiStochRsiMacdQuadConfirmBracketLongTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = MfiStochRsiMacdQuadConfirmBracketLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
        )
        self.strategy = MfiStochRsiMacdQuadConfirmBracketLong(self.config)

    def test_defaults(self) -> None:
        self.assertEqual(self.config.mfi_buy_max, 23.0)
        self.assertEqual(self.config.stop_loss_pct, 2.1)

    def test_advance_runs_without_error(self) -> None:
        bar_type = self.config.bar_type
        for i in range(40):
            px = 50000.0 - i * 10.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{px:.2f}"),
                high=Price.from_str(f"{px + 5:.2f}"),
                low=Price.from_str(f"{px - 5:.2f}"),
                close=Price.from_str(f"{px:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i,
                ts_init=i,
            )
            buy = self.strategy._advance(bar, trade=True)
            self.assertIsInstance(buy, bool)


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
        result = getattr(STRATEGY_CLS, SIZING)(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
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


BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL")


def _bar_stub(*, long=False, pending=False, signal=False, stop_price=0.0, avg_px_open=100.0,
              open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    book = {"positions": positions if open_positions is None else open_positions,
            "long": long, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=2.1),
        portfolio=SimpleNamespace(is_net_long=lambda i: book["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: book["positions"]),
        _stop_price=stop_price, _exit_pending=False,
        _advance=lambda bar, trade: signal,
        _has_pending=lambda: book["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in ("_rebuild_stop", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, book


def _market_bar(low, close):
    return SimpleNamespace(bar_type=BAR, low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_signal_enters_with_stop_from_signal_close():
    stub, calls, _ = _bar_stub(signal=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("enter", 100.0)]
    assert stub._stop_price == pytest.approx(97.9)


def test_stop_hit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, stop_price=97.9)
    STRATEGY_CLS.on_bar(stub, _market_bar(97.9, 98.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._stop_price == 0.0


def test_no_entry_while_long_or_pending():
    stub, calls, _ = _bar_stub(long=True, stop_price=90.0, signal=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == []
    stub, calls, _ = _bar_stub(pending=True, signal=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == []


def test_restart_rebuilds_stop_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(199.0, 199.5))
    assert calls == []
    assert stub._stop_price == pytest.approx(200.0 * 0.979)
    STRATEGY_CLS.on_bar(stub, _market_bar(195.7, 196.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_restart_without_position_record_latches_until_flat():
    stub, calls, book = _bar_stub(long=True, open_positions=[], signal=True)
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    book["long"], book["pending"] = False, True
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    book["pending"] = False
    STRATEGY_CLS.on_bar(stub, _market_bar(99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MfiStochRsiMacdQuadConfirmBracketLongConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        STRATEGY_CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
