import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.ema_hma_trend_following import (
    EmaHmaTrendFollowing,
    EmaHmaTrendFollowingConfig,
)
from strategies.ema_hma_trend_following.strategy import (
    _exit_reason,
    _hma,
    _source_close,
    _trend,
)


class EmaHmaTrendFollowingTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = EmaHmaTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            use_heikin_ashi=True,
            use_stop_loss=True,
            ema_length=9,
            hma_length=69,
            stop_loss_percent=-6.5,
            warmup_days=77,
        )
        strategy = EmaHmaTrendFollowing(config)
        self.assertEqual(config.ema_length, 9)
        self.assertEqual(config.hma_length, 69)
        self.assertEqual(config.stop_loss_percent, -6.5)
        self.assertIsInstance(strategy, EmaHmaTrendFollowing)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = EmaHmaTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            **{key: value for key, value in values.items() if key not in {"instrument_id", "bar_type"}},
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertGreater(config.order_fraction, 0.0)

    def test_discovery_resolves_exact_pair(self) -> None:
        descriptor = resolve_strategy(
            "ema_hma_trend_following", strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, EmaHmaTrendFollowing)
        self.assertIs(descriptor.config_cls, EmaHmaTrendFollowingConfig)

    def test_heikin_ashi_close_and_hma_warmup(self) -> None:
        self.assertEqual(_source_close(10.0, 14.0, 8.0, 12.0, True), 11.0)
        self.assertEqual(_source_close(10.0, 14.0, 8.0, 12.0, False), 12.0)
        values = [float(value) for value in range(1, 8)]
        self.assertIsNone(_hma(values[:5], 5))
        self.assertIsNotNone(_hma(values[:6], 5))

    def test_source_comparison_direction_is_preserved(self) -> None:
        rising = [float(value) for value in range(1, 100)]
        falling = list(reversed(rising))
        self.assertEqual(_trend(rising, 9, 69), -1)
        self.assertEqual(_trend(falling, 9, 69), 1)

    def test_exit_requires_profit_or_downward_stop_cross(self) -> None:
        self.assertEqual(
            _exit_reason(
                trend=-1,
                close=106.0,
                entry_price=100.0,
                previous_close=107.0,
                previous_stop=93.5,
                stop_price=93.5,
                use_stop_loss=True,
            ),
            "trend",
        )
        self.assertIsNone(
            _exit_reason(
                trend=-1,
                close=99.0,
                entry_price=100.0,
                previous_close=101.0,
                previous_stop=93.5,
                stop_price=93.5,
                use_stop_loss=True,
            ),
        )
        self.assertEqual(
            _exit_reason(
                trend=1,
                close=93.0,
                entry_price=100.0,
                previous_close=94.0,
                previous_stop=93.5,
                stop_price=93.5,
                use_stop_loss=True,
            ),
            "stop",
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.ema_hma_trend_following import strategy as strategy_module
from strategies.ema_hma_trend_following.strategy import EmaHmaTrendFollowing, EmaHmaTrendFollowingConfig

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "TEST-PERP.BINANCE"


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
        result = EmaHmaTrendFollowing._quantity(stub, 100.0)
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
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return EmaHmaTrendFollowingConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaHmaTrendFollowing(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.15)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert definitions["hard_stop_loss_pct"]["constraints"]["minimum"] > 0


def _market_bar(high, low, close, open_=None):
    bar_type = _BarType.from_str(_preset()["strategy"]["bar_type"])
    return SimpleNamespace(bar_type=bar_type, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: close if open_ is None else open_))


CLS = EmaHmaTrendFollowing


def _bar_stub(*, long=False, short=False, pending=False, trend=0,
              avg_px_open=100.0, open_positions=None, use_stop_loss=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    bar_type = _BarType.from_str(_preset()["strategy"]["bar_type"])
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, bar_type=bar_type, hard_stop_loss_pct=10.0,
                               stop_loss_percent=-6.5, use_stop_loss=use_stop_loss),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_price=0.0, _previous_close=None, _previous_stop=None,
        _had_long_previous_bar=False,
        _update_signal=lambda bar: trend,
        _has_pending_orders=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter_long", price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_refresh_entry_price"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def test_bullish_alignment_enters_long_when_flat():
    stub, calls, _ = _bar_stub(trend=1)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter_long", 100.0)]


def test_source_close_cross_stop_is_kept():
    stub, calls, _ = _bar_stub(long=True, trend=1, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(96.0, 94.0, 95.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(94.0, 92.0, 93.0))
    assert calls == [("close", INSTRUMENT, True)]


def test_hard_stop_from_actual_average_entry_latches_even_when_source_stop_disabled():
    stub, calls, _ = _bar_stub(long=True, trend=1, avg_px_open=100.0, use_stop_loss=False)
    CLS.on_bar(stub, _market_bar(95.0, 90.1, 94.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(95.0, 90.0, 94.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_gap_below_source_stop_is_protected_by_hard_stop():
    # After a restart the strategy has no previous close/stop, so the source cross
    # cannot fire on a bar that is already below it; the hard stop from avg_px_open does.
    strategy = CLS(_config())
    assert strategy._previous_stop is None and strategy._exit_pending is False
    stub, calls, _ = _bar_stub(long=True, trend=1, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(91.0, 89.0, 90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, trend=1)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter_long"]
    stub._has_pending_orders = lambda: False
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter_long", 100.0)


def test_existing_long_is_never_added_to():
    stub, calls, _ = _bar_stub(long=True, trend=1)
    CLS.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"hard_stop_loss_pct": 0.05},
    {"hard_stop_loss_pct": 100.0},
    {"stop_loss_percent": 1.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))
