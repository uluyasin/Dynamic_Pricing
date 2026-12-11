# Replication of "Who sees whom, and when? Price leadership, information latency
# and the outcomes of algorithmic pricing".
#
#   make            build the simulation engine
#   make analysis   tables, figures and text statistics from the session data in data/
#   make check      re-simulate a sample of stored sessions and compare them with data/
#   make simulate   rerun every learning session (three to four hours with two workers)

CC     = gcc
ARCH   ?= -march=native
CFLAGS ?= -O3 $(ARCH) -fPIC
PYTHON ?= python3
WORKERS ?= 2

LIB = src/libqlearn.so

all: $(LIB)

$(LIB): src/qlearn.c src/mlp.c
	$(CC) $(CFLAGS) -c src/qlearn.c -o src/qlearn.o
	$(CC) $(CFLAGS) -ffast-math -c src/mlp.c -o src/mlp.o
	$(CC) -shared -o $@ src/qlearn.o src/mlp.o -lm

analysis:
	$(PYTHON) analysis/theory.py
	$(PYTHON) analysis/tables.py
	$(PYTHON) analysis/figures.py
	$(PYTHON) analysis/statistics.py

check: $(LIB)
	$(PYTHON) analysis/check_reproduction.py

simulate: $(LIB)
	$(PYTHON) experiments/run.py --out output/simulations --workers $(WORKERS)

calvano: $(LIB)
	$(PYTHON) experiments/calvano_benchmark.py

clean:
	rm -f src/*.o $(LIB)

.PHONY: all analysis check simulate calvano clean
