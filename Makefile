# Build and check helpers for the audit's C library and Python test suite.
#
#   make tedlib   compile checks/tedlib.c -> checks/tedlib.so
#   make test     run the lightweight pytest suite (builds tedlib first)
#   make check    run tests and byte-compile the Python sources
#   make clean    remove the compiled library and caches
#
# Requires a C compiler (cc or gcc; override with `make CC=gcc`) and, for
# `make test`, the pinned packages in requirements.txt.

CC ?= cc
CFLAGS ?= -O2 -Wall
PYTHON ?= python3
TEDLIB := checks/tedlib.so

.PHONY: help tedlib test check clean

help:
	@echo "  make tedlib   compile checks/tedlib.c -> checks/tedlib.so"
	@echo "  make test     run the offline pytest suite"
	@echo "  make check    run tests and byte-compile scripts/ and checks/"
	@echo "  make clean    remove checks/tedlib.so, caches, and byte-code"

tedlib: $(TEDLIB)

$(TEDLIB): checks/tedlib.c
	$(CC) $(CFLAGS) -shared -fPIC -o $@ $< -lm

test: $(TEDLIB)
	$(PYTHON) -m pytest -q tests

check: test
	$(PYTHON) -m compileall -q scripts checks

clean:
	rm -f $(TEDLIB)
	rm -rf .pytest_cache
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
