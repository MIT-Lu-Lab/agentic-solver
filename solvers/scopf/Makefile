# make              builds build/scopf
# make BUILD=dir    puts the program elsewhere
# make ARCH=native  uses every instruction of this machine; the default runs on any x86-64 CPU with AVX2 and FMA
# Needs GCC 13 or newer.
CXX ?= g++
ARCH ?= x86-64-v3
BUILD ?= build
COMMON = ../power-grid-common

FLAGS = -std=c++20 -O3 -march=$(ARCH) -fopenmp -I$(COMMON) -Wall -static-libstdc++ -static-libgcc -fno-math-errno -fno-trapping-math

all: $(BUILD)/scopf

$(BUILD)/scopf: src/scopf.cpp $(wildcard src/*.hpp $(COMMON)/*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(FLAGS) -o $@ $<

clean:
	rm -f $(BUILD)/scopf

.PHONY: all clean
