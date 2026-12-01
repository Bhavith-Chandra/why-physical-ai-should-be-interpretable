# All targets run from code/. Paper numbers come only from aggregate.py -> paper/numbers.tex.
SEEDS ?= 0 1 2 3 4
PY ?= python

.PHONY: all train posthoc triangulate planner localize aggregate validate paper smoke clean-rerun

all: train posthoc triangulate planner localize aggregate validate paper

train:
	cd code && for s in $(SEEDS); do for m in clean confounded; do \
	  $(PY) run.py --mode $$m --seed $$s --episodes 1000 --epochs 15 > results/$${m}_s$$s.log 2>&1 || exit 1; done; done
	cd code && RERUN=1 $(PY) run.py --mode confounded --seed 0 --episodes 1000 --epochs 15 > rerun/rerun.log 2>&1

posthoc:
	cd code && $(PY) posthoc.py

triangulate:
	cd code && $(PY) triangulate.py $(SEEDS)

planner:
	cd code && $(PY) planner.py

localize:
	cd code && $(PY) localize.py

aggregate:
	cd code && $(PY) aggregate.py && $(PY) figures.py

validate:
	cd code && $(PY) validate.py

paper:
	for f in main main_neurips; do pdflatex -interaction=nonstopmode $$f >/dev/null && bibtex $$f >/dev/null && pdflatex -interaction=nonstopmode $$f >/dev/null && pdflatex -interaction=nonstopmode $$f >/dev/null; done

# Fast end-to-end test of the whole pipeline on a tiny budget (numbers are meaningless; checks the plumbing).
smoke:
	cd code && RERUN=1 $(PY) run.py --mode clean --seed 123 --episodes 60 --epochs 1 && RERUN=1 $(PY) run.py --mode confounded --seed 123 --episodes 60 --epochs 1
	@echo "smoke OK"
