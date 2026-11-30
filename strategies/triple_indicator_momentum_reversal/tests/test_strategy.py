import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.triple_indicator_momentum_reversal import (
    TripleIndicatorMomentumReversal,
    TripleIndicatorMomentumReversalConfig,
)
from strategies.triple_indicator_momentum_reversal.strategy import _SignalEngine


class TripleIndicatorMomentumReversalTests(unittest.TestCase):
    def _config(self, **overrides) -> TripleIndicatorMomentumReversalConfig:
        values = {
            "instrument_id": InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            "bar_type": BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        }
        values.update(overrides)
        return TripleIndicatorMomentumReversalConfig(**values)

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = self._config(
            use_heikin_ashi=True,
            is_crypto=True,
            cci_period=20,
            atr_multiplier=2.0,
            atr_period=5,
            trend_lookback=17,
            bb_length=10,
            bb_multiplier=2.0,
            kc_length=10,
            kc_multiplier=1.5,
            use_true_range=True,
            squeeze_lookback=14,
            cdv_heikin_ashi=True,
            cdv_lookback=14,
            take_profit_pct=2.0,
            stop_loss_pct=6.0,
            leverage=1.0,
            trade_direction="long_short",
            initial_capital=1000.0,
            order_fraction=1.0,
        )
        self.assertEqual(config.cci_period, 20)
        self.assertEqual(config.take_profit_pct, 2.0)
        self.assertEqual(config.stop_loss_pct, 6.0)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])
        config = TripleIndicatorMomentumReversalConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(config.instrument_id, InstrumentId.from_str(market["instrument_id"]))
        self.assertEqual(config.bar_type, BarType.from_str(market["bar_type"]))
        self.assertGreater(config.warmup_days, 0)

    def test_discovery_resolves_single_public_pair(self) -> None:
        descriptor = resolve_strategy(
            "triple_indicator_momentum_reversal",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, TripleIndicatorMomentumReversal)
        self.assertIs(descriptor.config_cls, TripleIndicatorMomentumReversalConfig)

    def test_signal_engine_runs_both_directional_regimes(self) -> None:
        engine = _SignalEngine(
            self._config(
                cci_period=3,
                atr_period=2,
                trend_lookback=1,
                bb_length=3,
                kc_length=3,
                squeeze_lookback=1,
                cdv_lookback=1,
            ),
        )
        results = []
        closes = [100, 98, 96, 94, 92, 90, 95, 100, 105, 110, 115, 120]
        for close in closes:
            results.append(engine.update(close - 1, close + 2, close - 2, close, 1000))
        self.assertTrue(any(result is not None for result in results))
        self.assertTrue(all(result is None or len(result) == 2 for result in results))

    def test_invalid_trade_direction_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "trade_direction"):
            TripleIndicatorMomentumReversal(self._config(trade_direction="sideways"))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.triple_indicator_momentum_reversal import strategy as _module
from strategies.triple_indicator_momentum_reversal.strategy import TripleIndicatorMomentumReversal as _Strategy
from strategies.triple_indicator_momentum_reversal.strategy import TripleIndicatorMomentumReversalConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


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
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    price = 100.0
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0), price=price)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0), price=price)
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (price * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "triple-indicator-momentum-reversal"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, price=100.0, **kwargs) is None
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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
    {'trade_direction': 'sideways'},
])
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
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: full balance x leverage 1 -> order_fraction 1.0 (ruling).
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.95)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- exits, latch, restart and reversal behaviour --------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close), volume=f(1.0))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, signal=None, entry=0.0):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _v3_config()
    cfg = _NS(**{k: getattr(full, k) for k in full.__struct_fields__})
    cfg.instrument_id = _INSTR
    engine = _NS(current_close=100.0)
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(), config=cfg, _signals=engine,
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None, _entry_price=entry,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda side, price, close: calls.append(("enter", side)),
    )
    stub._advance = lambda bar: live["signal"]
    for name in ("_has_pending", "_latch_exit", "_is_flat", "_position_entry", "on_position_closed"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live, engine


def _entries(calls):
    return [c for c in calls if c[0] == "enter"]


def test_flat_signal_enters_both_sides():
    stub, calls, _, _ = _stub(signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY)]
    stub, calls, _, _ = _stub(signal=(False, True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.SELL)]


def test_source_stop_latches_until_flat():
    stub, calls, live, engine = _stub(long=True, entry=100.0, signal=(True, False))
    engine.current_close = 94.0
    _Strategy.on_bar(stub, _mbar(low=93.0, close=94.0))
    assert calls == []
    engine.current_close = 93.99
    _Strategy.on_bar(stub, _mbar(low=93.0, close=93.99))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True)
    live["signal"] = (True, False)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not _entries(calls)
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_short_take_profit_closes_reduce_only():
    stub, calls, _, _ = _stub(short=True, entry=100.0, signal=(False, False))
    _Strategy.on_bar(stub, _mbar(low=98.0))
    assert calls == [("close", True)] and stub._entry_price == 0.0


def test_restart_rebuilds_entry_from_avg_px_open():
    stub, calls, _, engine = _stub(long=True, avg=200.0, signal=(False, False))
    engine.current_close = 190.0
    _Strategy.on_bar(stub, _mbar(high=191.0, low=189.0, close=190.0))
    assert calls == [] and stub._entry_price == 200.0
    engine.current_close = 187.0
    _Strategy.on_bar(stub, _mbar(high=191.0, low=186.0, close=187.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _, _ = _stub(long=True, record=False, signal=(False, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_entry():
    stub, calls, _, _ = _stub(pending=True, signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live, _ = _stub(short=True, entry=100.0, signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._deferred_entry[0] == _Side.BUY
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still short -> no entry
    assert not _entries(calls)
    live.update(short=False, positions=[], pending=True)
    stub._deferred_entry = (_Side.BUY, 100.0, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert not _entries(calls)
    live["pending"] = False
    stub._deferred_entry = (_Side.BUY, 100.0, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls[-1] == ("enter", _Side.BUY)


if __name__ == "__main__":
    unittest.main()
