import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_atr_consolidation_bracket import (
    EmaAtrConsolidationBracket,
    EmaAtrConsolidationBracketConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.1f}"),
        high=Price.from_str(f"{close + 5:.1f}"),
        low=Price.from_str(f"{close - 5:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaAtrConsolidationBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = EmaAtrConsolidationBracket(config)
        self.assertEqual(strategy.config.ema_long, 200)

    def test_advance_warms_indicators(self):
        config = EmaAtrConsolidationBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema_short=5,
            ema_long=10,
            atr_length=5,
            consolidation_lookback=5,
        )
        strategy = EmaAtrConsolidationBracket(config)
        result = None
        price = 100.0
        for i in range(30):
            price += (i % 3 - 1) * 2.0
            result = strategy._advance(_bar(price, i + 1), trade=True)
        self.assertIsNotNone(result)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest

from nautilus_trader.model.enums import OrderSide as _OrderSide

from strategies.ema_atr_consolidation_bracket import strategy as _module
from strategies.ema_atr_consolidation_bracket.strategy import EmaAtrConsolidationBracket as _Strategy
from strategies.ema_atr_consolidation_bracket.strategy import EmaAtrConsolidationBracketConfig as _Config

_PACKAGE = Path(__file__).resolve().parents[1]
_SLUG = "ema-atr-consolidation-bracket"


def _v3_preset() -> dict:
    return json.loads((_PACKAGE / "configs/default.json").read_text(encoding="utf-8"))


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    capital = cfg["initial_capital"] * 1000.0
    one = _size(_sizing_stub(initial_capital=capital, leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=capital, leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


@_pytest.mark.parametrize("kind", ["position", "reservation"])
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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05},
])
def test_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((_PACKAGE / "marketplace.json").read_text(encoding="utf-8"))
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


_BAR = BarType.from_str(_v3_preset()["strategy"]["bar_type"])
_INSTRUMENT = InstrumentId.from_str(_v3_preset()["strategy"]["instrument_id"])
_OVERRIDDEN = {"_enter", "_has_pending", "_advance", "_qty"}


def _market_bar(high, low, close):
    return _NS(bar_type=_BAR, high=_NS(as_double=lambda: high), low=_NS(as_double=lambda: low),
               close=_NS(as_double=lambda: close), ts_event=0)


def _stub(*, long=False, short=False, avg_px_open=100.0, open_positions=None, pending=False,
          signal=None, atr=2.0, stop=0.0, take_profit=0.0):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    box = {"positions": positions if open_positions is None else open_positions, "pending": pending}

    def advance(bar, trade):
        close = bar.close.as_double()
        return (signal == "bull", signal == "bear", close, bar.high.as_double(), bar.low.as_double())

    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type=_BAR, config=_v3_config(),
        portfolio=_NS(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=_NS(positions_open=lambda **kw: box["positions"]),
        _exit_pending=False, _deferred_entry=None, _stop_price=stop, _take_profit_price=take_profit,
        _atr=_NS(value=atr),
        _has_pending=lambda: box["pending"], _advance=advance,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda *args: calls.append(("enter",) + args),
    )
    for name, member in vars(_Strategy).items():
        if name.startswith("_") and not name.startswith("__") and callable(member) and name not in _OVERRIDDEN:
            setattr(stub, name, _MethodType(member, stub))
    return stub, calls, box


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


_EXIT = [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]


def test_percent_stop_from_average_entry_exits_even_when_bracket_trails_lower():
    # Bracket re-anchored far below; the percent stop from avg_px_open still fires.
    stub, calls, _ = _stub(long=True, stop=50.0, take_profit=500.0)
    _Strategy.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == _EXIT and stub._exit_pending is True and not _entries(calls)


def test_short_percent_stop_boundary():
    stub, calls, _ = _stub(short=True, avg_px_open=200.0, stop=500.0, take_profit=1.0)
    _Strategy.on_bar(stub, _market_bar(219.99, 199.0, 200.0))
    assert calls == []
    _Strategy.on_bar(stub, _market_bar(220.0, 199.0, 200.0))
    assert calls == _EXIT


def test_bracket_hit_latches_without_same_bar_reentry():
    stub, calls, _ = _stub(long=True, stop=97.0, take_profit=109.0, signal="bull")
    _Strategy.on_bar(stub, _market_bar(101.0, 96.5, 98.0))
    assert calls == _EXIT and not _entries(calls)
    assert stub._stop_price == 0.0 and stub._exit_pending is True


def test_same_direction_signal_refreshes_brackets_from_close():
    stub, calls, _ = _stub(long=True, stop=97.0, take_profit=109.0, signal="bull")
    _Strategy.on_bar(stub, _market_bar(104.0, 99.0, 103.0))
    assert calls == []
    assert stub._stop_price == 99.0 and stub._take_profit_price == 115.0


def test_restart_rebuilds_brackets_from_avg_px_open_and_atr():
    stub, calls, _ = _stub(long=True, avg_px_open=100.0, atr=2.0)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []
    assert stub._stop_price == 96.0 and stub._take_profit_price == 112.0
    _Strategy.on_bar(stub, _market_bar(101.0, 95.9, 96.0))
    assert calls == _EXIT


def test_restart_without_atr_or_position_record_closes_via_latch():
    stub, calls, _ = _stub(long=True, atr=None)
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == _EXIT and stub._exit_pending is True
    stub2, calls2, _ = _stub(short=True, open_positions=[])
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == _EXIT and stub2._exit_pending is True


def test_exit_latch_closes_reduce_only_until_flat_without_pending():
    stub, calls, box = _stub(long=True)
    assert stub._latch_exit(True) is True
    assert calls == _EXIT
    box["pending"] = True
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    box["pending"] = False
    assert stub._latch_exit(False) is False and stub._exit_pending is False


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, box = _stub(short=True, stop=110.0, take_profit=80.0, signal="bull")
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_OrderSide.BUY, 100.0, 96.0, 112.0)
    box["positions"] = []
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert calls[-1] == ("enter", _OrderSide.BUY, 100.0)
    assert stub._stop_price == 96.0 and stub._take_profit_price == 112.0


def test_reversal_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _stub(long=True, stop=90.0, take_profit=120.0, signal="bear")
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTRUMENT))
    assert not _entries(calls)
    stub2, calls2, box2 = _stub(long=True, stop=90.0, take_profit=120.0, signal="bear")
    _Strategy.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    box2["positions"] = []
    box2["pending"] = True
    _Strategy.on_position_closed(stub2, _NS(instrument_id=_INSTRUMENT))
    assert not _entries(calls2)


def test_latched_exit_blocks_entries_until_flat_without_pending():
    stub, calls, box = _stub(pending=True, signal="bear")
    stub._exit_pending = True
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not _entries(calls)
    box["pending"] = False
    _Strategy.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", _OrderSide.SELL, 100.0)
    assert stub._stop_price == 104.0 and stub._take_profit_price == 88.0


if __name__ == "__main__":
    unittest.main()
