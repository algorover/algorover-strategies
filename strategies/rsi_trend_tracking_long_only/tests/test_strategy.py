import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rsi_trend_tracking_long_only import (
    RsiTrendTrackingLongOnly,
    RsiTrendTrackingLongOnlyConfig,
)
from strategies.rsi_trend_tracking_long_only.strategy import (
    WilderRsi,
    fixed_exit_levels,
    long_exit_reason,
)


class RsiTrendTrackingLongOnlyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = RsiTrendTrackingLongOnlyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-3-MINUTE-LAST-EXTERNAL"),
            rsi_length=14,
            oversold_level=25.0,
            take_profit_pct=0.07,
            stop_loss_pct=0.035,
        )
        strategy = RsiTrendTrackingLongOnly(config)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.oversold_level, 25.0)
        self.assertEqual(config.take_profit_pct, 0.07)
        self.assertEqual(config.stop_loss_pct, 0.035)
        self.assertIsNone(strategy._entry_price)

    def test_wilder_rsi_warms_up_and_preserves_direction(self) -> None:
        rising = WilderRsi(3)
        rising_values = [rising.update(value) for value in (1.0, 2.0, 3.0, 4.0)]
        self.assertEqual(rising_values, [None, None, None, 100.0])

        falling = WilderRsi(3)
        falling_values = [falling.update(value) for value in (4.0, 3.0, 2.0, 1.0)]
        self.assertEqual(falling_values, [None, None, None, 0.0])
        self.assertLess(falling_values[-1], 25.0)

    def test_fixed_long_exit_levels_match_source_percentages(self) -> None:
        take_profit, stop_loss = fixed_exit_levels(100.0, 0.07, 0.035)
        self.assertAlmostEqual(take_profit, 107.0)
        self.assertAlmostEqual(stop_loss, 96.5)
        self.assertEqual(long_exit_reason(100.0, 108.0, 99.0, take_profit, stop_loss), "take_profit")
        self.assertEqual(long_exit_reason(100.0, 101.0, 96.0, take_profit, stop_loss), "stop_loss")

    def test_same_bar_exit_uses_intrabar_path(self) -> None:
        self.assertEqual(long_exit_reason(106.0, 108.0, 96.0, 107.0, 96.5), "take_profit")
        self.assertEqual(long_exit_reason(97.0, 108.0, 96.0, 107.0, 96.5), "stop_loss")

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = dict(preset["strategy"])
        values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
        values["bar_type"] = BarType.from_str(values["bar_type"])
        config = RsiTrendTrackingLongOnlyConfig(**values)
        strategy = RsiTrendTrackingLongOnly(config)
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertIsInstance(strategy, RsiTrendTrackingLongOnly)



# --- Strategy Refactor V3 contract -------------------------------------------------
import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.rsi_trend_tracking_long_only import strategy as strategy_module
from strategies.rsi_trend_tracking_long_only.strategy import RsiTrendTrackingLongOnly, RsiTrendTrackingLongOnlyConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-trend-tracking-long-only"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RsiTrendTrackingLongOnly._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = base["initial_capital"] * 1.0 * base["order_fraction"] / (100.0 * 2.0)
    assert one == pytest.approx(expected, abs=0.01)
    assert two == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return RsiTrendTrackingLongOnlyConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 1.0, "max_total_exposure_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"stop_loss_pct": 0.0005}, {"stop_loss_pct": 1.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        RsiTrendTrackingLongOnly(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiTrendTrackingLongOnly(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    c = strategy.config
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= c.leverage
    assert c.max_equivalent_leverage >= c.leverage
    assert c.leverage * c.order_fraction == pytest.approx(0.95)
    assert c.order_fraction <= c.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    allowed = {"name", "path", "role", "value_source", "editable", "value_type", "unit",
               "constraints", "description"}
    for definition in definitions.values():
        assert set(definition) <= allowed
        assert definition["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(item) <= 256 for item in manifest["limitations"] + manifest["capabilities"])


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"


def _market_bar(high, low, close, open_=None):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close if open_ is None else open_))


def _stub(*, long=False, short=False, pending=False, rsi=50.0, entry_price=100.0,
          avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1",
        config=SimpleNamespace(instrument_id=INSTRUMENT, take_profit_pct=0.07,
                               stop_loss_pct=0.035, oversold_level=20.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _rsi=SimpleNamespace(update=lambda close: rsi),
        _entry_price=entry_price if (long or short) else None,
        _entry_pending=False, _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in ("_avg_entry", "_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(RsiTrendTrackingLongOnly, name), stub))
    return stub, calls, state


def _run(stub, bar):
    return RsiTrendTrackingLongOnly._advance(stub, bar, trade=True)


def test_stop_loss_cancels_and_closes_reduce_only_and_latches():
    stub, calls, _ = _stub(long=True)
    _run(stub, _market_bar(101.0, 96.51, 97.0))
    assert calls == []
    _run(stub, _market_bar(101.0, 96.5, 97.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_take_profit_closes_reduce_only_without_latch():
    stub, calls, _ = _stub(long=True)
    _run(stub, _market_bar(107.0, 100.0, 106.0))
    assert calls == [("close", INSTRUMENT, True)] and stub._exit_pending is False


def test_restart_rebuilds_exit_levels_from_average_entry():
    stub, calls, _ = _stub(long=True, avg_px_open=200.0)
    stub._entry_price = None
    _run(stub, _market_bar(201.0, 199.0, 200.0))
    assert stub._entry_price == 200.0 and calls == []
    _run(stub, _market_bar(201.0, 193.0, 194.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _stub(long=True, open_positions=[])
    stub._entry_price = None
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls and stub._exit_pending is True


def test_exit_latch_blocks_entry_until_flat_without_pending():
    stub, calls, _ = _stub(pending=True, rsi=10.0)
    stub._exit_pending = True
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_entry_only_when_flat_without_pending_or_pending_entry():
    stub, calls, _ = _stub(rsi=10.0)
    _run(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]
    stub2, calls2, _ = _stub(long=True, rsi=10.0)
    _run(stub2, _market_bar(101.0, 99.0, 100.0))
    stub3, calls3, _ = _stub(rsi=10.0)
    stub3._entry_pending = True
    _run(stub3, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == [] and calls3 == []


def test_denied_or_rejected_entry_clears_pending_flag():
    stub = SimpleNamespace(_entry_pending=True)
    RsiTrendTrackingLongOnly.on_order_denied(stub, object())
    assert stub._entry_pending is False
    stub._entry_pending = True
    RsiTrendTrackingLongOnly.on_order_rejected(stub, object())
    assert stub._entry_pending is False
