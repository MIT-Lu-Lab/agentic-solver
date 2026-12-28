# make              builds build/acuc and build/acuc-check
# make BUILD=dir    puts the programs elsewhere
# make ARCH=native  uses every instruction of this machine; the default runs on any x86-64 CPU with AVX2 and FMA
# Needs GCC 13 or newer.
CXX ?= g++
ARCH ?= x86-64-v3
BUILD ?= build
COMMON = ../power-grid-common

FLAGS = -std=c++20 -O3 -march=$(ARCH) -fopenmp -I$(COMMON) -Wall -static-libstdc++ -static-libgcc -fno-math-errno -fno-trapping-math
FAST = -fassociative-math -fno-signed-zeros -freciprocal-math

all: $(BUILD)/acuc $(BUILD)/acuc-check

$(BUILD)/acuc: src/acuc.cpp $(wildcard src/*.hpp $(COMMON)/*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(FLAGS) $(FAST) -Wno-unknown-pragmas -o $@ $<

$(BUILD)/acuc-check: src/check.cpp $(wildcard src/*.hpp $(COMMON)/*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(FLAGS) $(FAST) -Wno-unknown-pragmas -o $@ $<

clean:
	rm -f $(BUILD)/acuc $(BUILD)/acuc-check

.PHONY: all clean
