CXX ?= g++
CXXFLAGS ?= -std=c++20 -O3 -march=native -fopenmp -Wall
bin/tap: src/main.cpp src/*.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -o $@ src/main.cpp
clean:
	rm -rf bin
.PHONY: clean
