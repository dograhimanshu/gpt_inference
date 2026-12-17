CXX = g++
CXXFLAGS = -std=c++20 -O3
BIN = inference/gpt2
SRC = inference/main.cc

.PHONY: run build clean

run: build
	cd inference && ./gpt2

build: $(BIN)

$(BIN): $(SRC) inference/include/json.hpp
	$(CXX) $(CXXFLAGS) -o $(BIN) $(SRC)

clean:
	rm -f $(BIN)
