.PHONY: test study all

test:
	python3 -m unittest discover -s tests -v

study:
	python3 scripts/run_study.py

all: test study
