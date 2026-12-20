# Examples / أمثلة

```bash
python3 examples/demo.py                 # B+tree + CPU scheduling tour
python3 cli.py query "SELECT * FROM users;"
python3 cli.py                            # interactive REPL (.help inside)
python3 cli.py serve                      # dashboard at http://127.0.0.1:8000/
python3 bench/bench.py --rows 20000 --queries 5000
python3 run_all_tests.py                  # full suite: 460 tests
```

`demo.py` output (verified):

```
== B+tree (order=4) ==
len: 8 height: 2 valid: True
search(12): row-12 | search(99): None
range_scan(6, 17): [(6, 'row-6'), (7, 'row-7'), (10, 'row-10'), (12, 'row-12'), (17, 'row-17')]
after delete(10), keys: [5, 6, 7, 12, 17, 20, 30]

== CPU scheduling ==
FCFS: avg waiting=3.33 avg turnaround=8.67 utilization=100%
  | P1 | P2 | P3 |
Round-Robin q=2: avg waiting=6.00 avg turnaround=11.33 utilization=100%
  | P1 | P2 | P3 | P1 | P2 | P3 | P1 | P3 |
```
