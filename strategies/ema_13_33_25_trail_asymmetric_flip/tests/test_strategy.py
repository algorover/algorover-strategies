import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_13_33_25_trail_asymmetric_flip import (
    Ema133325TrailAsymmetricFlip,
    Ema133325TrailAsymmetricFlipConfig,
)
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ema_13_33_25_trail_asymmetric_flip import strategy as strategy_module

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 500:.2f}"),
        low=Price.from_str(f"{close - 500:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ema133325TrailAsymmetricFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(Ema133325TrailAsymmetricFlip(config).config.long_ema_length, 33)

    def test_advance_smoke(self) -> None:
        config = Ema133325TrailAsymmetricFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = Ema133325TrailAsymmetricFlip(config)
        bar_count = min(3000, config.warmup_days * 1)
        for i in range(bar_count):
            strategy._advance(_bar(50_000.0 + i * 10.0, i), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SIGNAL-INSTRUMENT"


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
        result = Ema133325TrailAsymmetricFlip._qty(stub, 100.0)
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
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ema-13-33-25-trail-asymmetric-flip"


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
    return Ema133325TrailAsymmetricFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"trail_distance_pct": 0.001},
    {"trail_distance_pct": 100.0},
    {"trail_offset_pct": 0.0001},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 1.2},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Ema133325TrailAsymmetricFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Ema133325TrailAsymmetricFlip(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for other in variant["venues"].values():
            assert other["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["trail_distance_pct"]["constraints"]["minimum"] > 0
    assert definitions["trail_offset_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
CLS = Ema133325TrailAsymmetricFlip
LONG_STANCE = (11.0, 10.5, 10.0)   # short >= long, short > mid
SHORT_STANCE = (9.0, 10.5, 10.0)   # short <= long, short < mid
NEUTRAL_SHORT_HOLD = (9.9, 10.5, 10.0)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def _bar_stub(*, long=False, short=False, pending=False, emas=None, trail=0.0):
    calls = []
    state = {"positions": [object()] if (long or short) else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, trail_distance_pct=0.4,
                               trail_offset_pct=0.08),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _bar_exiting=False, _trail_stop=trail,
        _advance=lambda bar, trade: emas,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, high, low: calls.append(("enter", side, price, high, low)),
    )
    for name in ("_refresh_trail", "_latch_exit", "_is_flat", "_close_position", "_arm_trail"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, emas=LONG_STANCE, trail=1000.0)
    CLS.on_bar(stub, _market_bar(100.2, 100.0, 100.1))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.1, 100.2, 100.0)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.1, 100.2, 100.0)
    assert stub._deferred_entry is None


def test_deferred_flip_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, emas=SHORT_STANCE, trail=1.0)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.5))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, emas=SHORT_STANCE, trail=1.0)
    CLS.on_bar(stub2, _market_bar(101.0, 99.0, 100.5))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_flat_stance_enters_directly():
    stub, calls, _ = _bar_stub(emas=SHORT_STANCE)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0, 101.0, 99.0)]


def test_long_trail_boundary_cancels_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, emas=LONG_STANCE, trail=99.0)
    CLS.on_bar(stub, _market_bar(99.3, 99.01, 99.2))
    assert calls == [] and stub._trail_stop == 99.0
    CLS.on_bar(stub, _market_bar(99.3, 99.0, 99.2))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._bar_exiting is True
    assert stub._deferred_entry is None


def test_short_trail_only_tightens_and_blocks_same_bar_flip():
    stub, calls, _ = _bar_stub(short=True, emas=LONG_STANCE, trail=101.0)
    CLS.on_bar(stub, _market_bar(101.0, 101.3, 101.1))
    assert stub._trail_stop == 0.0
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert not [c for c in calls if c[0] == "enter"] and stub._deferred_entry is None


def test_trail_arms_for_restart_position_without_known_stop():
    stub, calls, _ = _bar_stub(long=True, emas=LONG_STANCE, trail=0.0)
    CLS.on_bar(stub, _market_bar(100.0, 99.9, 99.95))
    assert stub._trail_stop == pytest.approx(100.0 * 0.996 * 0.9992)
    assert calls == []


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, emas=LONG_STANCE)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0, 101.0, 99.0)


def test_asymmetric_short_exit_closes_without_latch():
    stub, calls, _ = _bar_stub(short=True, emas=(10.8, 10.5, 11.0), trail=1000.0)
    CLS.on_bar(stub, _market_bar(100.2, 100.0, 100.1))
    assert calls == [("close", INSTRUMENT, True)] and stub._exit_pending is False
    stub2, calls2, _ = _bar_stub(short=True, emas=NEUTRAL_SHORT_HOLD, trail=1000.0)
    CLS.on_bar(stub2, _market_bar(100.2, 100.0, 100.1))
    assert calls2 == []


def test_entry_arms_trail_only_after_approved_sizing():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT, trail_distance_pct=0.4,
                               trail_offset_pct=0.08),
        _trail_stop=0.0, _qty=lambda price: None, submit_order=submitted.append,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
    )
    stub._arm_trail = MethodType(CLS._arm_trail, stub)
    CLS._enter(stub, OrderSide.BUY, 100.0, 101.0, 99.0)
    assert submitted == [] and stub._trail_stop == 0.0
    stub._qty = lambda price: 2.0
    CLS._enter(stub, OrderSide.BUY, 100.0, 101.0, 99.0)
    assert submitted[0]["order_side"] == OrderSide.BUY and submitted[0]["quantity"] == 2.0
    assert stub._trail_stop == pytest.approx(101.0 * 0.996 * 0.9992)


if __name__ == "__main__":
    unittest.main()
