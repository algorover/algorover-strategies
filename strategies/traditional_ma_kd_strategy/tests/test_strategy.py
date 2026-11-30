import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.traditional_ma_kd_strategy import (
    TraditionalMaKdStrategy,
    TraditionalMaKdStrategyConfig,
)
from strategies.traditional_ma_kd_strategy.strategy import (
    evaluate_signal,
    should_exit_position,
    update_smoothed_value,
)


class TraditionalMaKdStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = TraditionalMaKdStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"
            ),
            ema_period=120,
            kd_period=9,
            k_smoothing=3,
            d_smoothing=3,
            stop_loss_pct=2.0,
        )
        strategy = TraditionalMaKdStrategy(config)

        self.assertEqual(strategy.config.ema_period, 120)
        self.assertEqual(strategy.config.kd_period, 9)
        self.assertEqual(strategy.config.k_smoothing, 3)
        self.assertEqual(strategy.config.d_smoothing, 3)
        self.assertEqual(strategy.config.stop_loss_pct, 2.0)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = TraditionalMaKdStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            ema_period=strategy_values["ema_period"],
            kd_period=strategy_values["kd_period"],
            k_smoothing=strategy_values["k_smoothing"],
            d_smoothing=strategy_values["d_smoothing"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            order_fraction=strategy_values["order_fraction"],
            warmup_days=strategy_values["warmup_days"],
        )

        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreaterEqual(
            int(config.warmup_days) * 48,
            int(config.ema_period) + 1,
        )
        self.assertEqual(
            preset["backtest"]["markets"][0]["instrument_id"],
            str(config.instrument_id),
        )
        self.assertEqual(
            preset["backtest"]["markets"][0]["bar_type"],
            str(config.bar_type),
        )

    def test_fmz_smoothing_recurrence(self) -> None:
        first = update_smoothed_value(None, 60.0, 3)
        second = update_smoothed_value(first, 30.0, 3)

        self.assertEqual(first, 60.0)
        self.assertEqual(second, 50.0)

    def test_signal_direction_matches_fmz_rules(self) -> None:
        self.assertEqual(evaluate_signal(close=101.0, ema=100.0, k=40.0, d=50.0), 1)
        self.assertEqual(evaluate_signal(close=99.0, ema=100.0, k=60.0, d=50.0), -1)
        self.assertEqual(evaluate_signal(close=101.0, ema=100.0, k=60.0, d=50.0), 0)

    def test_long_exit_requires_stop_or_conditional_profit(self) -> None:
        self.assertTrue(
            should_exit_position(
                side=1,
                close=97.9,
                entry_price=100.0,
                ema=99.0,
                stop_loss_pct=2.0,
            )
        )
        self.assertTrue(
            should_exit_position(
                side=1,
                close=102.0,
                entry_price=100.0,
                ema=103.0,
                stop_loss_pct=2.0,
            )
        )
        self.assertFalse(
            should_exit_position(
                side=1,
                close=102.0,
                entry_price=100.0,
                ema=101.0,
                stop_loss_pct=2.0,
            )
        )

    def test_short_exit_mirrors_source_rules(self) -> None:
        self.assertTrue(
            should_exit_position(
                side=-1,
                close=102.1,
                entry_price=100.0,
                ema=101.0,
                stop_loss_pct=2.0,
            )
        )
        self.assertTrue(
            should_exit_position(
                side=-1,
                close=98.0,
                entry_price=100.0,
                ema=97.0,
                stop_loss_pct=2.0,
            )
        )
        self.assertFalse(
            should_exit_position(
                side=-1,
                close=98.0,
                entry_price=100.0,
                ema=99.0,
                stop_loss_pct=2.0,
            )
        )


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest
from nautilus_trader.model.enums import OrderSide as _Side

from strategies.traditional_ma_kd_strategy import strategy as _module
from strategies.traditional_ma_kd_strategy.strategy import TraditionalMaKdStrategy as _Strategy
from strategies.traditional_ma_kd_strategy.strategy import TraditionalMaKdStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_INSTR = "X-PERP.BINANCE"


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    stub = _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )
    return stub


_PRICE = 100.0


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, _PRICE)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=_PRICE)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (_PRICE * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "traditional-ma-kd-strategy"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert strategy.config.leverage == venue["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.1)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- exits, latch, restart and reversal behaviour --------------------------------


def _mbar(high=101.0, low=99.0, close=100.0, open_=None, volume=1.0, ts=10**18):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close),
               open=f(close if open_ is None else open_), volume=f(volume), ts_event=ts)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, methods=(), cfg=None,
          **extra):
    calls = []
    live = {"long": long, "short": short, "pending": pending,
            "positions": [_NS(avg_px_open=avg, is_long=long, is_short=short, id="P-1",
                              quantity=_NS(as_double=lambda: 1.0))] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{**{k: getattr(full, k) for k in full.__struct_fields__}, **(cfg or {})})
    cfg.instrument_id = _INSTR
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"],
                      net_position=lambda i: 1.0 if live["long"] else (-1.0 if live["short"] else 0.0)),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda *a, **k: (calls.append(("enter", next((x for x in a if isinstance(x, _Side)), _Side.BUY))), True)[1],
    )
    for key, value in extra.items():
        setattr(stub, key, value)
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_fill_price", "_loss_hit", "_stage",
                 "on_position_closed", *methods):
        if hasattr(_Strategy, name) and name not in extra:
            setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _closed():
    return _NS(instrument_id=_INSTR)


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]



def _s(signal=0, **kw):
    stub, calls, live = _stub(**kw)
    stub._advance = lambda *a, **k: stub.signal
    stub._ema = _NS(value=100.0)
    stub._submitted_side = 0
    stub._submitted_entry_price = 0.0
    stub.signal = signal
    return stub, calls, live


def _cbar(close):
    return _mbar(high=close + 0.1, low=close - 0.1, close=close)


def test_flat_signal_enters_long_and_short():
    stub, calls, _ = _s(signal=1)
    _Strategy.on_bar(stub, _cbar(100.0))
    stub.signal = -1
    _Strategy.on_bar(stub, _cbar(100.0))
    assert calls == [("enter", _Side.BUY), ("enter", _Side.SELL)]


def test_open_position_does_not_add_or_reverse():
    stub, calls, _ = _s(signal=-1, long=True)
    _Strategy.on_bar(stub, _cbar(100.0))
    assert calls == []


def test_pending_order_blocks_entry():
    stub, calls, _ = _s(signal=1, pending=True)
    _Strategy.on_bar(stub, _cbar(100.0))
    assert not _entries(calls)


def test_long_close_stop_from_actual_fill_latches_until_flat():
    stub, calls, live = _s(long=True)
    _Strategy.on_bar(stub, _cbar(98.01))
    assert calls == []
    _Strategy.on_bar(stub, _cbar(98.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    stub.signal = 1
    _flat(live)
    live["pending"] = True
    _Strategy.on_bar(stub, _cbar(100.0))
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _cbar(100.0))
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_close_stop_uses_restart_avg_px_open():
    stub, calls, _ = _s(short=True, avg=200.0)
    _Strategy.on_bar(stub, _cbar(203.99))
    assert calls == []
    _Strategy.on_bar(stub, _cbar(204.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _s(long=True, record=False)
    _Strategy.on_bar(stub, _cbar(100.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


if __name__ == "__main__":
    unittest.main()
