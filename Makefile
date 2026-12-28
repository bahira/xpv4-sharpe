CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  ?= -lm

xp_sharpe: xp_sharpe.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: all run run_cov clean

all: xp_sharpe xp_sharpe_cov

xp_sharpe_cov: xp_sharpe_cov.c
	$(CC) -O3 -march=native -std=gnu11 -Wall -Wextra -Werror $< -o $@ $(LDLIBS)

run: xp_sharpe
	./xp_sharpe

run_cov: xp_sharpe_cov
	./xp_sharpe_cov

clean:
	rm -f xp_sharpe xp_sharpe.exe xp_sharpe_cov xp_sharpe_cov.exe
