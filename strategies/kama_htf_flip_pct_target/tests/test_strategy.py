import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.kama_htf_flip_pct_target import strategy as strategy_module
import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.kama_htf_flip_pct_target import KamaHtfFlipPctTarget, KamaHtfFlipPctTargetConfig

SIGNAL_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")
HTF_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
WARMUP_DAYS = 30
BAR_COUNT = min(3000, WARMUP_DAYS * 96)


def _make_bar(bar_type: BarType, close: float, *, index: int, step_ns: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * step_ns
    spread = max(close * 0.002, 1.0)
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = KamaHtfFlipPctTargetConfig(
            instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            bar_type=SIGNAL_BAR,
        )
        strategy = KamaHtfFlipPctTarget(config)
        self.assertEqual(strategy.config.kama_er_length, 10)

    def test_advance_numeric_path(self) -> None:
        strategy = KamaHtfFlipPctTarget(
            KamaHtfFlipPctTargetConfig(
                instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
                bar_type=SIGNAL_BAR,
                kama_er_length=5,
                kama_fast_length=2,
                kama_slow_length=10,
            )
        )
        price = 50000.0
        for index in range(40):
            htf = _make_bar(HTF_BAR, price, index=index, step_ns=3_600_000_000_000)
            strategy._update_htf_kama(htf)
            price += 25.0
        for index in range(BAR_COUNT):
            price += (index % 5 - 2) * 3.0
            long_sig, short_sig = strategy._advance(
                _make_bar(SIGNAL_BAR, price, index=index, step_ns=900_000_000_000),
                trade=False,
            )
            self.assertIsInstance(long_sig, bool)
            self.assertIsInstance(short_sig, bool)
        self.assertTrue(strategy._kama.initialized)

PACKAGE = Path(__file__).resolve().parents[1]
CLASS = KamaHtfFlipPctTarget
CONFIG = KamaHtfFlipPctTargetConfig
SIZER_NAME = "_qty"
SLUG = "kama-htf-flip-pct-target"
OLD_FRACTION = 0.3
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR = "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"


def _prime(stub, signal) -> None:
    sigs = {None: (False, False), OrderSide.BUY: (True, False), OrderSide.SELL: (False, True)}[signal]
    stub._advance = lambda bar, trade: sigs
    stub._entry_price = 0.0
    stub.htf_bar_type = "HTF"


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
        result = getattr(CLASS, SIZER_NAME)(stub, 100.0)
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
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue", "notional_fraction"}


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    config = CONFIG.parse(json.dumps(preset["strategy"]))
    strategy = CLASS(config)
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["required_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(OLD_FRACTION)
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


def _bar_stub(*, long=False, short=False, pending=False, signal=None,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = {**_preset()["strategy"], "stop_loss_pct": 10.0}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short,
                                  is_flat=lambda i: not (long or short)),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side)),
    )
    stub.config.instrument_id = INSTRUMENT
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(CLASS, name), stub))
    _prime(stub, signal)
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=_px(high), low=_px(low), close=_px(close),
                           open=_px(close), volume=_px(1000.0), ts_event=0, ts_init=0)


def _px(value):
    return SimpleNamespace(as_double=lambda: value)


def _closed(stub):
    CLASS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", True)]
    assert stub._deferred_entry[0] == OrderSide.BUY
    state["positions"] = []
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.BUY)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(short=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    _closed(stub)  # a position record is still open
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    _closed(stub2)
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_cancels_and_closes_reduce_only_without_flip():
    stub, calls, _ = _bar_stub(long=True, signal=OrderSide.SELL, avg_px_open=100.0)
    CLASS.on_bar(stub, _market_bar(101.0, 90.0, 90.5))
    assert calls == [("cancel",), ("close", True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLASS.on_bar(stub, _market_bar(109.9, 99.0, 105.0))
    assert calls == []
    CLASS.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed_through_latch():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=OrderSide.BUY)
    stub._exit_pending = True
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signal=OrderSide.BUY)
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signal=OrderSide.SELL)
    CLASS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL)]


def _config(**overrides):
    return CONFIG.parse(json.dumps({**_preset()["strategy"], **overrides}))


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLASS(_config(**overrides))


def test_take_profit_closes_reduce_only_and_scales_with_equivalent_fraction():
    # tp move = 10 / (100 * leverage 1 * order_fraction 0.3) = 33.3% from the entry close
    stub, calls, _ = _bar_stub(long=True)
    stub._entry_price = 100.0
    CLASS.on_bar(stub, _market_bar(133.0, 120.0, 133.0))
    assert calls == []
    CLASS.on_bar(stub, _market_bar(134.0, 120.0, 133.5))
    assert calls == [("close", True)] and stub._entry_price == 0.0
    assert stub._deferred_entry is None


def test_take_profit_with_signal_defers_reentry_until_flat():
    stub, calls, state = _bar_stub(long=True, signal=OrderSide.SELL)
    stub._entry_price = 100.0
    CLASS.on_bar(stub, _market_bar(134.0, 120.0, 133.5))
    assert calls == [("close", True)] and stub._deferred_entry[0] == OrderSide.SELL
    state["positions"] = []
    _closed(stub)
    assert calls[-1] == ("enter", OrderSide.SELL)


if __name__ == "__main__":
    unittest.main()
