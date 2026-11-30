import ast
import json
import unittest
from datetime import datetime
from datetime import timezone

from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from strategies.mfi_adx_macd_liquidity_scalp import (
    MfiAdxMacdLiquidityScalp,
    MfiAdxMacdLiquidityScalpConfig,
)
from strategies.mfi_adx_macd_liquidity_scalp import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
STRATEGY_CLS = MfiAdxMacdLiquidityScalp
SIZING = "_qty"

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, volume: float = 10.0) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 7_200_000_000_000
    hi = close + 1.0
    lo = close - 1.0
    cl = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=cl,
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=cl,
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MfiAdxMacdLiquidityScalpConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = MfiAdxMacdLiquidityScalp(config)
        self.assertEqual(strategy.config.ema_slow, 100)

    def test_advance_warmup_path(self):
        config = MfiAdxMacdLiquidityScalpConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = MfiAdxMacdLiquidityScalp(config)
        close = 100.0
        for index in range(1, 120):
            vol = 10.0 + index * 0.05
            strategy._advance(_make_bar(close, index=index, volume=vol), trade=False)
            close += 0.15
        long_sig, short_sig = strategy._advance(_make_bar(close, index=120, volume=20.0), trade=True)
        self.assertIsInstance(long_sig, bool)
        self.assertIsInstance(short_sig, bool)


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


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False), avg_px_open=100.0,
              open_positions=None, stop=0.0, take_profit=0.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    book = {"positions": positions if open_positions is None else open_positions,
            "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR_TYPE, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=0.75, take_profit_pct=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: book["long"],
                                  is_net_short=lambda i: book["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: book["positions"]),
        _exit_pending=False, _deferred_entry=None, _stop_price=stop, _take_profit_price=take_profit,
        _advance=lambda bar, trade: signals if trade else (False, False),
        _has_pending=lambda: book["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_bracket_hit", "_ensure_brackets", "_latch_exit", "_is_flat", "_open"):
        setattr(stub, name, MethodType(getattr(STRATEGY_CLS, name), stub))
    return stub, calls, book


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR_TYPE, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_signal_enters_with_bracket_from_signal_close():
    stub, calls, _ = _bar_stub(signals=(True, False))
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub._stop_price == pytest.approx(99.25)
    assert stub._take_profit_price == pytest.approx(101.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, book = _bar_stub(short=True, signals=(True, False), stop=101.0, take_profit=98.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry[0] == OrderSide.BUY
    # The old short keeps its own bracket until the close fills.
    assert stub._stop_price == 101.0
    book["positions"], book["short"] = [], False
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._stop_price == pytest.approx(99.25)


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=(True, False), stop=101.0, take_profit=98.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    STRATEGY_CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, book2 = _bar_stub(short=True, signals=(True, False), stop=101.0, take_profit=98.0)
    STRATEGY_CLS.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    book2["positions"], book2["short"], book2["pending"] = [], False, True
    STRATEGY_CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_stop_hit_closes_reduce_only():
    stub, calls, _ = _bar_stub(long=True, stop=99.25, take_profit=101.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(100.0, 99.25, 99.5))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._stop_price == 0.0


def test_missing_bracket_rebuilt_from_average_entry_after_restart():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=200.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(201.0, 199.0, 200.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(201.5)
    assert stub._take_profit_price == pytest.approx(198.0)
    STRATEGY_CLS.on_bar(stub, _market_bar(201.5, 199.0, 201.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_position_without_strategy_record_latches_until_flat():
    stub, calls, book = _bar_stub(long=True, open_positions=[], signals=(False, True))
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    book["long"], book["pending"] = False, True
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    book["pending"] = False
    STRATEGY_CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.SELL, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return MfiAdxMacdLiquidityScalpConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.01},
    {"stop_loss_pct": 100.0},
    {"take_profit_pct": 0.01},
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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()
