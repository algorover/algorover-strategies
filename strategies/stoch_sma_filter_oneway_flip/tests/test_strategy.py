import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.stoch_sma_filter_oneway_flip import (
    StochSmaFilterOnewayFlip,
    StochSmaFilterOnewayFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(
    close: float,
    *,
    index: int,
    high: float | None = None,
    low: float | None = None,
    open_: float | None = None,
) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    hi = high if high is not None else close + 5.0
    lo = low if low is not None else close - 5.0
    op = open_ if open_ is not None else close
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{op:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = StochSmaFilterOnewayFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = StochSmaFilterOnewayFlip(config)
        self.assertEqual(strategy.config.stoch_buy_level, 20.0)

    def test_advance_warmup_path(self):
        config = StochSmaFilterOnewayFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = StochSmaFilterOnewayFlip(config)
        price = 50000.0
        for index in range(1, 80):
            wobble = (index % 7) * 20.0
            strategy._advance(
                _make_bar(price + wobble, index=index, high=price + wobble + 50, low=price + wobble - 50),
                trade=False,
            )
        result = strategy._advance(
            _make_bar(price, index=80, high=price + 50, low=price - 50),
            trade=True,
        )
        self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.stoch_sma_filter_oneway_flip import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
Cls = strategy_module.StochSmaFilterOnewayFlip
CfgCls = strategy_module.StochSmaFilterOnewayFlipConfig


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


INSTRUMENT = _preset()["strategy"]["instrument_id"]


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
        result = Cls._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(initial_capital=10000.0, leverage=1.0, max_equivalent_leverage=4.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=10000.0, leverage=2.0, max_equivalent_leverage=4.0))
    _event(capsys)
    expected = 10000.0 * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2.0 * expected, abs=0.01)
    assert float(two) > float(one)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "stoch-sma-filter-oneway-flip"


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
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}
    assert manifest["taxonomy"]["directionality"] == "long_short"
    assert profile["shorting_required"] is True


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


STUB_EXTRA = {}


def _bar_stub(*, long=False, short=False, pending=False, signals=None, avg_px_open=100.0,
              open_positions=None, **extra):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(),
        config=SimpleNamespace(**{**_preset()["strategy"], "instrument_id": INSTRUMENT}),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"],
                                  is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
        **{**STUB_EXTRA, **extra},
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


BAR = "BT"
STOP = _preset()["strategy"]["stop_loss_pct"]


def _market_bar(high, low, close, open_=None):
    open_ = close if open_ is None else open_
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: open_))


LONG_SIGNAL = (True, False)
FLAT_SIGNAL = (False, False)


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=LONG_SIGNAL)
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state.update(positions=[], short=False)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)
    assert stub._deferred_entry is None


def test_reversal_does_not_open_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(short=True, signals=LONG_SIGNAL)
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(short=True, signals=LONG_SIGNAL)
    Cls.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2.update(positions=[], short=False, pending=True)
    Cls.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_latches_reduce_only_exit_without_entry():
    stub, calls, state = _bar_stub(long=True, signals=LONG_SIGNAL, avg_px_open=100.0)
    level = 100.0 * (100.0 - STOP) / 100.0
    Cls.on_bar(stub, _market_bar(101.0, level + 0.01, 100.0))
    assert calls == []
    Cls.on_bar(stub, _market_bar(101.0, level, level))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    state.update(positions=[], long=False, pending=True)
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub._advance = lambda bar, trade: FLAT_SIGNAL
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False


def test_short_stop_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, signals=FLAT_SIGNAL, avg_px_open=100.0)
    level = 100.0 * (100.0 + STOP) / 100.0
    Cls.on_bar(stub, _market_bar(level - 0.01, 99.0, 100.0))
    assert calls == []
    Cls.on_bar(stub, _market_bar(level, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, signals=FLAT_SIGNAL, open_positions=[])
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_rebuilds_stop_from_average_entry():
    stub, calls, _ = _bar_stub(long=True, signals=FLAT_SIGNAL, avg_px_open=200.0)
    level = 200.0 * (100.0 - STOP) / 100.0
    Cls.on_bar(stub, _market_bar(201.0, level, level))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_flat_signal_enters_through_managed_sizing_path():
    stub, calls, _ = _bar_stub(signals=LONG_SIGNAL)
    Cls.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub2, calls2, _ = _bar_stub(signals=LONG_SIGNAL, pending=True)
    Cls.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == []
    stub3, calls3, _ = _bar_stub(long=True, signals=LONG_SIGNAL)
    Cls.on_bar(stub3, _market_bar(101.0, 99.0, 100.0))
    assert calls3 == []


if __name__ == "__main__":
    unittest.main()
