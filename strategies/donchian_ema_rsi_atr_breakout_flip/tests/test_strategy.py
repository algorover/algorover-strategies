import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.donchian_ema_rsi_atr_breakout_flip import (
    DonchianEmaRsiAtrBreakoutFlip,
    DonchianEmaRsiAtrBreakoutFlipConfig,
)


def _bar(bar_type: BarType, high: float, low: float, close: float, ts: int, volume: float = 100.0) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = DonchianEmaRsiAtrBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            entry_length=10,
            exit_length=5,
            ema_length=10,
            rsi_length=5,
            atr_length=5,
            volatility_sma_length=5,
            use_volume_filter=False,
        )
        self.strategy = DonchianEmaRsiAtrBreakoutFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.entry_length, 10)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(60):
            close += 200.0 if index % 3 == 0 else -100.0
            bar = _bar(self.bar_type, close + 500.0, close - 500.0, close, index)
            result = self.strategy._advance(bar, trade=False)
            if index >= 55:
                self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.donchian_ema_rsi_atr_breakout_flip import strategy as strategy_module
from strategies.donchian_ema_rsi_atr_breakout_flip.strategy import DonchianEmaRsiAtrBreakoutFlip, DonchianEmaRsiAtrBreakoutFlipConfig

PACKAGE = _V3Path(__file__).resolve().parents[1]
SLUG = "donchian-ema-rsi-atr-breakout-flip"


def _preset() -> dict:
    return _v3_json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return _v3_json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = DonchianEmaRsiAtrBreakoutFlip._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return DonchianEmaRsiAtrBreakoutFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DonchianEmaRsiAtrBreakoutFlip(_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DonchianEmaRsiAtrBreakoutFlip(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


if __name__ == "__main__":
    unittest.main()


# --- V3 order-path behaviour --------------------------------------------------------

INSTRUMENT = "BTCUSDT-PERP.BINANCE"
SIGNAL_BAR = _V3BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False, False, False),
              atr_stop=None, avg_px_open=100.0, atr_value=2.0, record=True):
    calls = []
    position = SimpleNamespace(avg_px_open=avg_px_open)
    state = {"positions": [position] if (long or short) and record else [], "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, atr_multiplier=1.5,
                               use_longs=True, use_shorts=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _atr=SimpleNamespace(value=atr_value), _atr_stop=atr_stop, _side=0,
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat", "_arm", "_restore_stop"):
        setattr(stub, name, MethodType(getattr(DonchianEmaRsiAtrBreakoutFlip, name), stub))
    return stub, calls, state


def _closed():
    return SimpleNamespace(instrument_id=INSTRUMENT)


def test_v3_flat_entry_arms_atr_stop_and_sizes_once():
    stub, calls, _ = _bar_stub(signals=(True, False, False, False))
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    assert stub._atr_stop == pytest.approx(97.0)


def test_v3_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False, False, False), atr_stop=200.0)
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0, pytest.approx(97.0))
    state["positions"] = []
    DonchianEmaRsiAtrBreakoutFlip.on_position_closed(stub, _closed())
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._atr_stop == pytest.approx(97.0) and stub._deferred_entry is None


def test_v3_channel_exit_plus_opposite_signal_defers_entry():
    stub, calls, state = _bar_stub(long=True, signals=(False, True, True, False), atr_stop=50.0)
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry[0] == OrderSide.SELL


def test_v3_deferred_flip_not_opened_while_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=(True, False, False, False), atr_stop=200.0)
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    DonchianEmaRsiAtrBreakoutFlip.on_position_closed(stub, _closed())
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=(True, False, False, False), atr_stop=200.0)
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub2, _market_bar(102.0, 98.0, 100.0))
    state2["positions"], state2["pending"] = [], True
    DonchianEmaRsiAtrBreakoutFlip.on_position_closed(stub2, _closed())
    assert not [c for c in calls2 if c[0] == "enter"]


def test_v3_atr_stop_cancels_closes_reduce_only_and_latches_without_flip():
    stub, calls, state = _bar_stub(long=True, signals=(False, True, False, False), atr_stop=97.0)
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(101.0, 97.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None and stub._atr_stop is None


def test_v3_short_atr_stop_uses_bar_high():
    stub, calls, _ = _bar_stub(short=True, atr_stop=103.0)
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(102.9, 99.0, 100.0))
    assert calls == []
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(103.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _bar_stub(pending=True, signals=(True, False, False, False))
    stub._exit_pending = True
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_v3_same_side_signal_reanchors_stop_without_second_entry():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False, False, False), atr_stop=90.0)
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(102.0, 98.0, 100.0))
    assert calls == [] and stub._atr_stop == pytest.approx(97.0)


def test_v3_restart_rebuilds_atr_stop_from_avg_px_open_then_stop_triggers():
    stub, calls, _ = _bar_stub(long=True, atr_stop=None, avg_px_open=100.0, atr_value=2.0)
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(101.0, 97.5, 100.0))
    assert calls == [] and stub._atr_stop == pytest.approx(97.0)
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(101.0, 97.0, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


@pytest.mark.parametrize("missing", ["record", "atr"])
def test_v3_restart_without_record_or_atr_latch_closes_without_entry(missing):
    stub, calls, _ = _bar_stub(short=True, signals=(False, True, False, False),
                               record=missing != "record",
                               atr_value=None if missing == "atr" else 2.0)
    DonchianEmaRsiAtrBreakoutFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
