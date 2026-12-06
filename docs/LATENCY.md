# Latency (per-event on_event cost incl. risk gate; replay of one recorded 6000-step match)
Machine: Intel64 Family 6 Model 154, 16 logical CPUs, Windows, Python 3.14.7, single thread. No before/after optimization was done (not enough time); no regression test added.
Throughput 50,142 events/s (33,589 events).

| event type | n | p50 us | p95 us | p99 us | p99.9 us |
|---|---|---|---|---|---|
| BookDelta | 21086 | 7.2 | 10.4 | 14.4 | 51.7 |
| Tick | 6000 | 65.8 | 122.2 | 194.3 | 342.8 |
| OrderAck | 2858 | 6.0 | 7.6 | 10.1 | 47.2 |
| CancelAck | 2808 | 6.5 | 8.7 | 11.2 | 47.8 |
| PublicTrade | 753 | 20.3 | 28.4 | 42.9 | 86.5 |
| OwnFill | 71 | 13.8 | 18.0 | 36.2 | 60.1 |
| all | 33589 | 7.4 | 80.6 | 119.9 | 224.3 |
