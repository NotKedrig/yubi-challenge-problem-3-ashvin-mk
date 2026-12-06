# Usage: make run | test | bench | tournament | check   (Linux/macOS/Docker; on Windows use docker or run the python commands directly)
PY ?= python
export PYTHONPATH := src

run:            ## end-to-end demo on seeded sample data (<3 min)
	$(PY) -m mm.demo --seeds 10 --steps 6000

test:           ## unit + edge-case + invariant + property tests
	$(PY) -m pytest -q

bench:          ## baseline vs each rival, 1v1 and mixed (slow: ~10 min)
	$(PY) -m mm.bench.baseline_bench --seeds 20 --steps 6000

tournament:     ## alias for the mixed-field demo with more seeds
	$(PY) -m mm.demo --seeds 30 --steps 6000

eval-opponent:  ## retrain + evaluate the opponent model (writes docs/OPPONENT_EVAL.md)
	$(PY) -m mm.opponent.train

check: test run ## CI-style local check

.PHONY: run test bench tournament eval-opponent check
