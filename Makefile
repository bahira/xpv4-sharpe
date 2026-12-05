CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  ?= -lm

xp_sharpe: xp_sharpe.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: run clean

run: xp_sharpe
	./xp_sharpe

clean:
	rm -f xp_sharpe xp_sharpe.exe
