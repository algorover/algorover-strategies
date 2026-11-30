import json
from pathlib import Path
import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_vwap_adx_vol_scalp_bracket import (
    EmaVwapAdxVolScalpBracket,
    EmaVwapAdxVolScalpBracketConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
HTF_BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


def _make_bar(
    bar_type: BarType,
    close: float,
    *,
    index: int,
    volume: str = "100.000",
) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    step = 900_000_000_000 if "15-MINUTE" in str(bar_type) else 3_600_000_000_000
    ts += index * step
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(volume),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = EmaVwapAdxVolScalpBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = EmaVwapAdxVolScalpBracket(config)
        self.assertEqual(strategy.config.ema_short_length, 9)

    def test_advance_warmup_path(self):
        config = EmaVwapAdxVolScalpBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = EmaVwapAdxVolScalpBracket(config)
        price = 50000.0
        for index in range(1, 80):
            strategy._advance_htf(_make_bar(HTF_BAR_TYPE, price + index, index=index))
        for index in range(1, 80):
            strategy._advance_chart(
                _make_bar(BAR_TYPE, price + index * 10, index=index, volume="500.000"),
                trade=False,
            )
        result = strategy._advance_chart(
            _make_bar(BAR_TYPE, price + 800, index=80, volume="500.000"),
            trade=True,
        )
        self.assertIsNotNone(result)

    def test_long_signal_compares_rsi_on_percent_scale(self):
        strategy = self._rsi_scale_strategy()
        self._seed_htf(strategy, 100.0)
        for index in range(300):
            volume = 1000.0 if index == 299 else 10.0
            strategy._advance_chart(
                _flat_bar(BAR_TYPE, 200.0 - 0.2 * index, index=index, volume=volume),
                trade=True,
            )
        result = strategy._advance_chart(
            _flat_bar(BAR_TYPE, 160.0, index=300, volume=10000.0),
            trade=True,
        )
        raw_rsi = float(strategy._rsi.value)
        self.assertLess(raw_rsi, float(strategy.config.rsi_long_min))
        self.assertGreater(raw_rsi * 100.0, float(strategy.config.rsi_long_min))
        self.assertEqual(result, (True, False))

    def test_short_signal_compares_rsi_on_percent_scale(self):
        strategy = self._rsi_scale_strategy(rsi_short_max=10.0)
        self._seed_htf(strategy, 300.0)
        for index in range(300):
            volume = 1000.0 if index == 299 else 10.0
            strategy._advance_chart(
                _flat_bar(BAR_TYPE, 100.0 + 0.2 * index, index=index, volume=volume),
                trade=True,
            )
        result = strategy._advance_chart(
            _flat_bar(BAR_TYPE, 100.0 + 0.2 * 299 - 15.0, index=300, volume=10000.0),
            trade=True,
        )
        raw_rsi = float(strategy._rsi.value)
        self.assertLess(raw_rsi, float(strategy.config.rsi_short_max))
        self.assertGreater(raw_rsi * 100.0, float(strategy.config.rsi_short_max))
        self.assertEqual(result, (False, False))

    def _rsi_scale_strategy(self, **overrides):
        config = EmaVwapAdxVolScalpBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            **overrides,
        )
        return EmaVwapAdxVolScalpBracket(config)

    def _seed_htf(self, strategy, close: float) -> None:
        for index in range(60):
            strategy._advance_htf(_flat_bar(HTF_BAR_TYPE, close, index=index, volume=10.0))


def _flat_bar(bar_type: BarType, close: float, *, index: int, volume: float) -> Bar:
    origin = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    step = 900_000_000_000 if "15-MINUTE" in str(bar_type) else 3_600_000_000_000
    ts = origin + index * step
    text = f"{close:.10f}"
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(text),
        high=Price.from_str(text),
        low=Price.from_str(text),
        close=Price.from_str(text),
        volume=Quantity.from_str(f"{volume:.3f}"),
        ts_event=ts,
        ts_init=ts,
    )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema_vwap_adx_vol_scalp_bracket import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaVwapAdxVolScalpBracket
V3_CONFIG = strategy_module.EmaVwapAdxVolScalpBracketConfig
SIZING = V3_CLASS._qty
SLUG = "ema-vwap-adx-vol-scalp-bracket"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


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
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    # At least one live order, and enough that one more order breaches the cap.
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 0.3}, {"stop_atr_mult": 0.05}, {"ema_short_length": 30}])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "SOLUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _bar_stub(*, long=False, short=False, pending=False, signals=None, atr=2.0,
              avg_px_open=100.0, stop=0.0, target=0.0):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []}
    stub = SimpleNamespace(
        id="S-1", instrument=object(), signal_bar_type=SIGNAL_BAR, htf_bar_type=None,
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_atr_mult=1.5, target_atr_mult=3.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _atr=SimpleNamespace(value=atr), _stop_price=stop, _take_profit_price=target,
        _exit_pending=False,
        _advance_chart=lambda bar, trade: signals if trade else None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    for name in ("_bracket_hit", "_clear_brackets", "_has_bracket", "_rebuild_bracket",
                 "_latch_exit", "_seed_brackets"):
        setattr(stub, name, MethodType(getattr(V3_CLASS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_v3_atr_stop_closes_reduce_only_and_latches():
    stub, calls, state = _bar_stub(long=True, stop=97.0, target=106.0, signals=(True, False))
    V3_CLASS.on_bar(stub, _market_bar(101.0, 96.9, 98.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0
    # Still exposed on the next bar: keep closing, never enter.
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls[-1] == ("close", INSTRUMENT, True)
    state.update(long=False, positions=[], pending=True)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1][0] == "enter"


def test_v3_short_stop_and_no_exit_inside_bracket():
    stub, calls, _ = _bar_stub(short=True, stop=103.0, target=94.0)
    V3_CLASS.on_bar(stub, _market_bar(102.9, 95.0, 100.0))
    assert calls == []
    V3_CLASS.on_bar(stub, _market_bar(103.0, 95.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_restart_rebuilds_bracket_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0, atr=2.0)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._stop_price == pytest.approx(97.0)
    assert stub._take_profit_price == pytest.approx(106.0)
    assert calls == []
    V3_CLASS.on_bar(stub, _market_bar(101.0, 96.9, 99.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_v3_restart_without_atr_or_record_is_closed():
    stub, calls, _ = _bar_stub(short=True, atr=None)
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub2, calls2, state2 = _bar_stub(long=True)
    state2["positions"] = []
    V3_CLASS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls2


def test_v3_no_entry_while_position_or_pending():
    stub, calls, _ = _bar_stub(long=True, stop=90.0, target=120.0, signals=(False, True))
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    stub2, calls2, _ = _bar_stub(pending=True, signals=(True, False))
    V3_CLASS.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls == [] and calls2 == []


def test_v3_rejected_sizing_does_not_seed_bracket():
    stub, calls, _ = _bar_stub(signals=(True, False))
    stub._enter = lambda side, price: False
    V3_CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._stop_price == 0.0 and stub._take_profit_price == 0.0


if __name__ == "__main__":
    unittest.main()
