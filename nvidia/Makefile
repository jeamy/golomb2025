# NVIDIA/CUDA build for golomb_nv

CUDA_HOME ?= /usr/local/cuda
# Compiler toolkit (headers, nvcc)
CUDA_TOOLKIT ?= $(CUDA_HOME)
# Runtime to link/load (libcudart), can differ from toolkit
CUDA_RUNTIME_HOME ?= $(CUDA_HOME)
NVCC ?= $(CUDA_TOOLKIT)/bin/nvcc
# nvcc 13.0 accepts GCC <= 15 (the system default GCC 16 is rejected).
ifeq ($(origin CC),default)
CC := gcc-15
endif
HOSTCXX ?= g++-15
CFLAGS := -O3 -Wall -std=c11 -I../include -march=native -mtune=native
NVFLAGS := -O3 -std=c++17 \
    -D__GLIBC_USE_ISOC2X=0 -U_ISOC2X_SOURCE -U_ISOC23_SOURCE \
    -Xcompiler "-fopenmp -O3 -Wall -march=native -mtune=native" \
    -I../include -gencode arch=compute_75,code=[sm_75,compute_75] -ccbin $(HOSTCXX)
# Link OpenMP runtime explicitly instead of passing -fopenmp to nvcc
# (nvcc does not accept -fopenmp as a direct option at link time).
LDFLAGS := -lgomp -lpthread

BIN_DIR := ./
BIN := $(BIN_DIR)/golomb_nv

OBJS_HOST := host_lut.o host_solver.o host_traditional.o host_choose.o host_construct.o host_prove.o
OBJS_CUDA := golomb_nv.o

all: $(BIN)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

host_lut.o: ../src/lut.c ../include/golomb.h
	$(CC) $(CFLAGS) -c -o $@ $<

host_solver.o: ../src/solver.c ../include/golomb.h
	$(CC) $(CFLAGS) -c -o $@ $<

host_traditional.o: ../src/solver_traditional_opt.c ../src/bits_dfs.h ../include/golomb.h ../include/choose.h
	$(CC) $(CFLAGS) -c -o $@ $<

host_construct.o: ../src/construct.c ../include/prove.h ../include/golomb.h
	$(CC) $(CFLAGS) -c -o $@ $<

host_prove.o: ../src/prove.c ../include/prove.h ../include/golomb.h
	$(CC) $(CFLAGS) -c -o $@ $<

host_choose.o: ../src/choose.c ../include/choose.h
	$(CC) $(CFLAGS) -c -o $@ $<

%.o: %.cu golomb_bits.h golomb_narrow.h ../include/golomb.h ../include/choose.h ../include/prove.h
	$(NVCC) $(NVFLAGS) -c -o $@ $<

$(BIN): $(BIN_DIR) $(OBJS_HOST) $(OBJS_CUDA)
	$(NVCC) $(NVFLAGS) -o $@ $(OBJS_CUDA) $(OBJS_HOST) -L$(CUDA_RUNTIME_HOME)/lib64 -Xlinker -rpath -Xlinker $(CUDA_RUNTIME_HOME)/lib64 $(LDFLAGS)

clean:
	rm -f $(OBJS_CUDA) $(OBJS_HOST) $(BIN)

.PHONY: all clean
