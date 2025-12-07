# Makefile for MPI + CUDA trapezoid solver
#
# 必须包含的变量（可在命令行覆盖）：
#   ARCH      -- GPU 架构，如 sm_35 或 sm_60
#   HOST_COMP -- 主机端 MPI 编译器，必须能用于 nvcc 的 -ccbin
#
# 示例：
#   make ARCH=sm_35 HOST_COMP=mpicxx
#   make ARCH=sm_60 HOST_COMP=mpicxx

ARCH      ?= sm_35
HOST_COMP ?= mpicxx

NVCC   ?= nvcc
TARGET ?= trapezoid_mpi_cuda
SRC    ?= trapezoid_mpi_cuda.cu

NVCC_FLAGS := -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP)

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

clean:
	rm -f $(TARGET) *.o trapezoid_u_m*.csv trapezoid_perf_m*.csv
