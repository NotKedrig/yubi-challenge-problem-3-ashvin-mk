"""Determinism, accounting identity, venue behaviour, rival randomization."""
import numpy as np

from conftest import build
from mm.core.types import (CancelAck, OrderAck, OrderReject, OwnFill, PlaceOrder, ReplaceOrder,
                           Side, TimeInForce)
from mm.sim.exchange import Exchange, ExchangeConfig
from mm.sim.metrics import decompose2, summarize
from mm.sim.rivals.zoo import KINDS, make_rival


def test_determinism_bit_identical():
    a, b = build(3, 800).run(), build(3, 800).run()
    assert a.digest == b.digest
    assert build(4, 800).run().digest != a.digest


def test_accounting_identity_exact(small_match):
    res = small_match
    for name, rec in res.agents.items():
        pnl2, sp2, carry2, fees2 = decompose2(rec, res.mid2)
        assert pnl2 == sp2 + carry2 - fees2, name
        # equity from running cash/pos equals recomputation from the fill list
        cash = sum(-s * p * q - fee for _, _, s, p, q, fee, _ in rec.fills)
        pos = sum(s * q for _, _, s, _, q, _, _ in rec.fills)
        assert (cash, pos) == (rec.cash, rec.pos)
        assert rec.equity2[-1] == 2 * cash + pos * res.mid2[-1]


def test_fills_conserved_between_counterparties(small_match):
    ex = small_match.exchange
    assert len({r[3] for r in ex.fill_log}) == len(ex.fill_log)       # unique fill ids (no double fills)
    assert len(ex.fill_log) == 2 * len(ex.tape)
    net_pos = sum(s.value * q for _, _, _, _, s, _, q, _, _ in ex.fill_log)
    net_cash = sum(-s.value * p * q for _, _, _, _, s, p, q, _, _ in ex.fill_log)
    assert net_pos == 0 and net_cash == 0                              # zero-sum before fees


def test_book_invariants_after_match(small_match):
    small_match.exchange.book.check_invariants()


def test_no_agent_trades_with_itself(small_match):
    assert all(t.maker_owner != t.taker_owner for t in small_match.exchange.tape)


def test_summary_metrics_sane(small_match):
    for name, rec in small_match.agents.items():
        s = summarize(rec, small_match.mid2)
        assert 0 <= s.quote_uptime <= 1
        assert s.max_drawdown >= 0
        assert abs(s.pnl - (s.spread_capture + s.carry - s.fees)) < 1e-9


def test_rival_params_randomized_per_match():
    seen = set()
    for seed in range(5):
        r = make_rival("as_skew", np.random.default_rng(seed))
        seen.add(tuple(sorted(r.params.items())))
    assert len(seen) == 5
    assert len(KINDS) >= 8


def test_exchange_ack_fill_cancel_semantics():
    ex = Exchange(ExchangeConfig(maker_fee=-1, taker_fee=2))
    out = ex.handle("m", PlaceOrder("m1", "X", Side.SELL, 100, 5), 1)
    assert isinstance(out[0][2], OrderAck)
    out = ex.handle("t", PlaceOrder("t1", "X", Side.BUY, 100, 8, TimeInForce.IOC), 2)
    fills = [e for _, _, e in out if isinstance(e, OwnFill)]
    assert {(f.client_order_id, f.qty, f.fee) for f in fills} == {("m1", 5, -5), ("t1", 5, 10)}
    assert any(isinstance(e, CancelAck) and e.client_order_id == "t1" for _, _, e in out)  # IOC remainder
    dup = ex.handle("t", PlaceOrder("t1", "X", Side.BUY, 100, 1), 3)
    assert isinstance(dup[0][2], OrderReject)


def test_replace_semantics():
    ex = Exchange(ExchangeConfig())
    ex.handle("m", PlaceOrder("a", "X", Side.BUY, 100, 10), 1)
    ex.handle("o", PlaceOrder("o1", "X", Side.BUY, 100, 10), 2)
    # qty down keeps priority
    ex.handle("m", ReplaceOrder("a", "b", 100, 4), 3)
    assert ex.book.orders[min(ex.book.orders)].cid == "b"
    # price change loses priority and old cid is dead
    out = ex.handle("m", ReplaceOrder("b", "c", 99, 4), 4)
    assert any(isinstance(e, CancelAck) and e.client_order_id == "b" for _, _, e in out)
    assert isinstance(ex.handle("m", ReplaceOrder("b", "d", 98, 1), 5)[0][2], OrderReject)


def test_many_seeds_no_crash_and_book_ok():
    for seed in range(8):
        res = build(100 + seed, 1000).run()
        res.exchange.book.check_invariants()
        assert res.n_trades > 0
