from __future__ import annotations

import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.data import BarType

from strategies.noros_bollinger_tracking_strategy.strategy import NorosBollingerTrackingStrategy
from strategies.noros_bollinger_tracking_strategy.strategy import NorosBollingerTrackingStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class NorosBollingerTrackingStrategyTest(unittest.TestCase):
    def test_discovery_exposes_one_strategy_and_config(self) -> None:
        descriptor = resolve_strategy(
            "noros_bollinger_tracking_strategy", strategies_root=PACKAGE_ROOT.parent
        )

        self.assertIs(descriptor.strategy_cls, NorosBollingerTrackingStrategy)
        self.assertIs(descriptor.config_cls, NorosBollingerTrackingStrategyConfig)

    def test_explicit_source_defaults_are_constructible(self) -> None:
        config = NorosBollingerTrackingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
            bb_length=20,
            bb_mult=2.0,
            long_enabled=True,
            short_enabled=True,
            use_trend_entry=True,
            use_counter_trend_entry=True,
            max_entries=5,
            warmup_days=1,
        )

        self.assertEqual(config.bb_length, 20)
        self.assertEqual(config.bb_mult, 2.0)
        self.assertTrue(config.long_enabled)
        self.assertTrue(config.short_enabled)
        self.assertTrue(config.use_trend_entry)
        self.assertTrue(config.use_counter_trend_entry)
        self.assertEqual(config.max_entries, 5)

    def test_default_config_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(NorosBollingerTrackingStrategyConfig, payload["strategy"])
        market = payload["backtest"]["markets"][0]

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(payload["backtest"]["days"], 90)
        self.assertFalse(payload["backtest"]["download"])
        self.assertGreaterEqual(config.warmup_days * 24 * 60, 30 * 30)

    def test_trend_signals_preserve_direction_and_average_price_gate(self) -> None:
        common = {
            "basis": 100.0,
            "upper": 110.0,
            "lower": 90.0,
            "body_ema": 10.0,
            "long_enabled": True,
            "short_enabled": True,
            "use_trend_entry": True,
            "use_counter_trend_entry": False,
        }

        self.assertEqual(
            NorosBollingerTrackingStrategy._signals(
                open_price=106.0,
                close=104.0,
                source=105.0,
                position_average=105.0,
                is_long=True,
                is_short=False,
                **common,
            ),
            (True, False, False),
        )
        self.assertEqual(
            NorosBollingerTrackingStrategy._signals(
                open_price=94.0,
                close=96.0,
                source=95.0,
                position_average=95.0,
                is_long=False,
                is_short=True,
                **common,
            ),
            (False, True, False),
        )

    def test_counter_trend_signals_use_close_against_outer_bands(self) -> None:
        common = {
            "open_price": 100.0,
            "source": 100.0,
            "basis": 100.0,
            "upper": 110.0,
            "lower": 90.0,
            "body_ema": 30.0,
            "position_average": None,
            "is_long": False,
            "is_short": False,
            "long_enabled": True,
            "short_enabled": True,
            "use_trend_entry": False,
            "use_counter_trend_entry": True,
        }

        self.assertEqual(NorosBollingerTrackingStrategy._signals(close=90.0, **common), (True, False, False))
        self.assertEqual(NorosBollingerTrackingStrategy._signals(close=110.0, **common), (False, True, False))

    def test_exit_requires_favorable_candle_and_half_average_body(self) -> None:
        common = {
            "source": 100.0,
            "basis": 100.0,
            "upper": 120.0,
            "lower": 80.0,
            "body_ema": 10.0,
            "position_average": 100.0,
            "long_enabled": False,
            "short_enabled": False,
            "use_trend_entry": False,
            "use_counter_trend_entry": False,
        }

        self.assertEqual(
            NorosBollingerTrackingStrategy._signals(
                open_price=100.0, close=106.0, is_long=True, is_short=False, **common
            ),
            (False, False, True),
        )
        self.assertEqual(
            NorosBollingerTrackingStrategy._signals(
                open_price=100.0, close=94.0, is_long=False, is_short=True, **common
            ),
            (False, False, True),
        )
        self.assertEqual(
            NorosBollingerTrackingStrategy._signals(
                open_price=100.0, close=105.0, is_long=True, is_short=False, **common
            ),
            (False, False, False),
        )

    def test_marketplace_declares_semver_version(self) -> None:
        marketplace = json.loads((PACKAGE_ROOT / "marketplace.json").read_text(encoding="utf-8"))

        self.assertRegex(marketplace["version"], r"^\d+\.\d+\.\d+$")

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            self.assertTrue(source.read_text(encoding="utf-8").isascii(), source)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.noros_bollinger_tracking_strategy import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.NorosBollingerTrackingStrategy
CfgCls = strategy_module.NorosBollingerTrackingStrategyConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.00061133 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.00061133 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "noros-bollinger-tracking-strategy"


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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.003}, {"max_total_exposure_fraction": 1.2}, {"max_entries": 7}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy fixed 1 HYPE at the HYPEUSDT 2026-05-22..2026-08-20 median daily close 61.133 USDT with venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(61.133)
    assert notional >= 5.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_stop_loss_hit_uses_scaled_boundaries():
    hit = strategy_module.stop_loss_hit
    assert hit(1, 100.0, 101.0, 92.0, 8.0)
    assert not hit(1, 100.0, 101.0, 92.01, 8.0)
    assert hit(-1, 100.0, 108.0, 99.0, 8.0)
    assert not hit(-1, 100.0, 107.99, 99.0, 8.0)
    assert hit(1, None, 101.0, 99.0, 8.0)  # no average entry fails closed
    assert not hit(0, None, 101.0, 99.0, 8.0)


def _flip_stub(*, flat=True, pending=False, positions=None, **extra):
    calls = []
    st = {"flat": flat, "pending": pending, "positions": positions or []}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, **extra}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(),
        _exit_pending=False, _deferred_entry=None,
        portfolio=SimpleNamespace(is_flat=lambda i: st["flat"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry_order=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    stub._has_pending = lambda: st["pending"]
    stub._has_pending_orders = stub._has_pending
    for name in ("_latch_exit", "_stop_required", "on_position_closed"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _pbar(high, low, close=None):
    close = low if close is None else close
    return SimpleNamespace(
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def test_latch_exit_closes_reduce_only_until_flat_without_entry():
    stub, calls, st = _flip_stub(flat=False)
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    stub._latch_exit()
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    st.update(flat=True, pending=True)
    stub._latch_exit()
    assert stub._exit_pending is True
    st["pending"] = False
    stub._latch_exit()
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_deferred_reversal_opens_only_when_flat_with_nothing_pending():
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    stub, calls, st = _flip_stub(flat=False)
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub.on_position_closed(event)
    assert calls == [] and stub._deferred_entry is None  # old side still open: no opening
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    st.update(flat=True, pending=True)
    stub.on_position_closed(event)
    assert calls == []
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    st["pending"] = False
    stub._exit_pending = True
    stub.on_position_closed(event)
    assert calls == []  # a latched risk exit never re-opens
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub._exit_pending = False
    stub.on_position_closed(event)
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    stub, _, st = _flip_stub(flat=False)
    pct = stub.config.stop_loss_pct
    assert stub._stop_required(_pbar(101.0, 99.0), 1)  # no position record: fail closed
    st["positions"] = [SimpleNamespace(avg_px_open=200.0)]
    assert not stub._stop_required(_pbar(201.0, 200.0 * (100.0 - pct) / 100.0 + 0.01), 1)
    assert stub._stop_required(_pbar(201.0, 200.0 * (100.0 - pct) / 100.0), 1)
    assert stub._stop_required(_pbar(200.0 * (100.0 + pct) / 100.0, 199.0), -1)


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=leg * (cfg.max_entries - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * cfg.max_entries * 1.2) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _nb_stub(*, net=0.0, pending=False, side=None, count=0, avg=100.0, signals=(False, False, False)):
    positions = [SimpleNamespace(avg_px_open=avg)] if net else []
    stub, calls, st = _flip_stub(flat=net == 0.0, pending=pending, positions=positions)
    stub.portfolio.net_position = lambda i: net
    stub._entry_side, stub._entry_count = side, count
    stub._update_state = lambda bar: (100.0, 100.0, 110.0, 90.0, 1.0)
    stub._average_entry_price = lambda: avg if net else None
    stub._signals = lambda **kw: signals
    stub._submit_leg = lambda side, price: calls.append(("enter", side, price)) or True
    for name in ("_submit_entry", "_reverse", "_submit_entry_order"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    bar = _pbar(101.0, 99.0, 100.0)
    bar.bar_type = stub.config.bar_type
    bar.open = SimpleNamespace(as_double=lambda: 100.0)
    return stub, calls, bar


def test_pyramid_adds_until_the_source_leg_limit():
    stub, calls, bar = _nb_stub(net=4.0, side=OrderSide.BUY, count=4, signals=(True, False, False))
    Cls.on_bar(stub, bar)
    assert calls == [("enter", OrderSide.BUY, 100.0)] and stub._entry_count == 5
    Cls.on_bar(stub, bar)
    assert calls == [("enter", OrderSide.BUY, 100.0)]  # sixth same-side leg is never submitted


def test_reversal_closes_first_then_opens_one_leg_when_flat():
    stub, calls, bar = _nb_stub(net=3.0, side=OrderSide.BUY, count=3, signals=(False, True, False))
    Cls.on_bar(stub, bar)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    stub.portfolio.is_flat = lambda i: True
    stub.on_position_closed(SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)
    assert (stub._entry_side, stub._entry_count) == (OrderSide.SELL, 1)


def test_restart_position_without_recorded_legs_is_closed():
    stub, calls, bar = _nb_stub(net=2.0, side=None, count=0, signals=(True, False, False))
    Cls.on_bar(stub, bar)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_stop_touch_latches_exit_before_candle_signals():
    stub, calls, _ = _nb_stub(net=-2.0, side=OrderSide.SELL, count=2, signals=(True, False, False))
    bar = _pbar(105.0, 99.0, 104.0)
    bar.bar_type = stub.config.bar_type
    bar.open = SimpleNamespace(as_double=lambda: 100.0)
    Cls.on_bar(stub, bar)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
