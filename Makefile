BLOOD ?= $(HOME)/.blood/bin/blood
PYTHON ?= python3

.PHONY: all fixtures check lint test release-test clean

all: check lint test release-test

fixtures:
	$(PYTHON) scripts/gen_fixtures.py

check:
	$(BLOOD) check

lint:
	$(BLOOD) lint

test:
	$(BLOOD) test

release-test:
	$(BLOOD) test --release

clean:
	rm -rf .blood
