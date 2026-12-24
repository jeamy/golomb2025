CC=gcc
CFLAGS=-Wall -O3 -std=c99 -fopenmp -march=native -flto
LDFLAGS=-Wl,-z,noexecstack -lm
PREFIX=bin
SRCDIR=src
INCDIR=include
ASMDIR=$(SRCDIR)/asm

SRC=$(SRCDIR)/main.c $(SRCDIR)/solver.c $(SRCDIR)/solver_mpa_harness.c $(SRCDIR)/lut.c \
     $(SRCDIR)/solver_creative.c $(SRCDIR)/bench.c $(SRCDIR)/dup_avx2_gather.c \
     $(SRCDIR)/dup_avx512.c $(SRCDIR)/solver_physics.c \
     $(SRCDIR)/solver_evolution.c $(SRCDIR)/solver_traditional_opt.c $(SRCDIR)/choose.c \
     $(SRCDIR)/construct.c $(SRCDIR)/prove.c

# ASM sources: FASM (unrolled scalar -af), NASM (AVX2 gather -an)
FASM_OBJ=$(ASMDIR)/dup_avx2_unrolled.o
NASM_OBJ=$(ASMDIR)/dup_avx2_gather_nasm.o
ASM_MP_OBJ=$(ASMDIR)/solver_mp_v2.o

# Link both ASM implementations
OBJ=$(SRC:.c=.o) $(FASM_OBJ) $(NASM_OBJ) $(ASM_MP_OBJ)
TARGET=$(PREFIX)/golomb

all: $(TARGET)

$(TARGET): $(OBJ)
	@mkdir -p $(PREFIX)
	$(CC) $(CFLAGS) $(LDFLAGS) $^ -o $@

$(SRCDIR)/solver_traditional_opt.o: $(SRCDIR)/bits_dfs.h $(INCDIR)/choose.h

%.o: %.c
	$(CC) $(CFLAGS) -I$(INCDIR) -c $< -o $@

# FASM rule (unrolled scalar)
$(ASMDIR)/dup_avx2_unrolled.o: $(ASMDIR)/dup_avx2_unrolled.asm
	fasm $< $@

# NASM rule for AVX2 gather (alternative, use with: make ASM_OBJ=src/dup_avx2_gather_nasm.o)
$(ASMDIR)/dup_avx2_gather_nasm.o: $(ASMDIR)/dup_avx2_gather.asm
	nasm -f elf64 -o $@ $<

# NASM rule for ASM -mpa solver
$(ASMDIR)/solver_mp_v2.o: $(ASMDIR)/solver_mp_v2.asm
	nasm -f elf64 -o $@ $<

# Lower-bound table data/choose16.bin (tracked; only needed after changing the
# generator).
choose:
	@mkdir -p $(PREFIX) data
	$(CC) -Wall -O3 -std=gnu99 -fopenmp -march=native -I$(INCDIR) tools/gen_choose.c -o $(PREFIX)/gen_choose
	$(PREFIX)/gen_choose data/choose16.bin

clean:
	rm -rf $(OBJ) $(TARGET) $(ASMDIR)/*.o $(SRCDIR)/*.o

.PHONY: all clean choose
