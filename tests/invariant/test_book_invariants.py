"""Order book: no crossed book, FIFO, conservation of quantity, STP."""
from hypothesis import given, settings, strategies as st

from mm.core.types import Side
from mm.sim.book import LimitOrderBook

op = st.one_of(
    st.tuples(st.just("add"), st.sampled_from(["a", "b", "c"]), st.sampled_from([Side.BUY, Side.SELL]),
              st.integers(95, 105), st.integers(1, 20), st.booleans(), st.booleans()),
    st.tuples(st.just("cancel"), st.integers(0, 60)),
    st.tuples(st.just("reduce"), st.integers(0, 60), st.integers(1, 5)),
)


@settings(max_examples=300, deadline=None)
@given(st.lists(op, max_size=120), st.booleans())
def test_book_fuzz(ops, stp):
    book = LimitOrderBook(stp=stp)
    submitted = filled = cancelled = rest_before = 0
    n = 0
    for o in ops:
        if o[0] == "add":
            _, owner, side, px, qty, ioc, post = o
            n += 1
            before = sum(x.qty for x in book.orders.values())
            res = book.add(owner, f"c{n}", side, px, qty, ts=n, ioc=ioc, post_only=post)
            if res.reject:
                assert not res.trades
            else:
                tq = sum(t.qty for t in res.trades)
                after = sum(x.qty for x in book.orders.values())
                # conservation: resting change = rested qty - maker qty consumed
                assert after - before == (res.remaining if res.rested else 0) - tq
                assert tq + res.remaining == qty
                for t in res.trades:
                    assert not (stp and t.maker_owner == t.taker_owner)
                    if side is Side.BUY:
                        assert t.price <= px
                    else:
                        assert t.price >= px
        elif o[0] == "cancel":
            if book.orders:
                oid = sorted(book.orders)[o[1] % len(book.orders)]
                before = sum(x.qty for x in book.orders.values())
                got, _ = book.cancel(oid)
                assert before - sum(x.qty for x in book.orders.values()) == got.qty
        else:
            if book.orders:
                oid = sorted(book.orders)[o[1] % len(book.orders)]
                if book.orders[oid].qty > o[2]:
                    book.reduce(oid, o[2])
        book.check_invariants()


def test_price_time_priority():
    b = LimitOrderBook()
    b.add("a", "1", Side.SELL, 100, 5, 1)
    b.add("b", "2", Side.SELL, 100, 5, 2)
    b.add("c", "3", Side.SELL, 99, 3, 3)
    res = b.add("d", "4", Side.BUY, 100, 10, 4)
    assert [(t.maker_owner, t.price, t.qty) for t in res.trades] == [("c", 99, 3), ("a", 100, 5), ("b", 100, 2)]


def test_stp_cancels_incoming_remainder():
    b = LimitOrderBook()
    b.add("a", "1", Side.SELL, 100, 5, 1)
    res = b.add("a", "2", Side.BUY, 100, 5, 2)
    assert res.trades == [] and res.stp_cancelled and not res.rested
    assert b.level_qty(Side.SELL, 100) == 5


def test_lot_and_tick_validation():
    b = LimitOrderBook(lot_size=5, price_step=2)
    assert b.add("a", "1", Side.BUY, 100, 3, 1).reject == "bad_qty"
    assert b.add("a", "2", Side.BUY, 101, 5, 1).reject == "bad_price"
    assert b.add("a", "3", Side.BUY, 100, 5, 1).reject is None


def test_post_only_rejects_crossing():
    b = LimitOrderBook()
    b.add("a", "1", Side.SELL, 100, 5, 1)
    assert b.add("b", "2", Side.BUY, 100, 1, 2, post_only=True).reject == "would_cross"
