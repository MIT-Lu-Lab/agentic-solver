# make              builds build/acopf
# make BUILD=dir    puts the program elsewhere
# make ARCH=native  uses every instruction of this machine; the default runs on any x86-64 CPU with AVX2 and FMA
# make TUNE=cpu     CPU model for which the code is scheduled
# Needs GCC 13 or newer.
CXX ?= g++
ARCH ?= x86-64-v3
BUILD ?= build
COMMON = ../power-grid-common
TUNE ?= znver3

FLAGS = -std=c++20 -O3 -march=$(ARCH) -fopenmp -I$(COMMON) -Wall -static-libstdc++ -static-libgcc -fno-math-errno -fno-trapping-math
FAST = -fassociative-math -fno-signed-zeros -freciprocal-math

all: $(BUILD)/acopf

$(BUILD)/acopf: src/acopf.cpp $(wildcard src/*.hpp $(COMMON)/*.hpp)
	@mkdir -p $(BUILD)
	$(CXX) $(FLAGS) $(FAST) -mtune=$(TUNE) -o $@ $<

clean:
	rm -f $(BUILD)/acopf

.PHONY: all clean
