CXX = g++
CXXFLAGS = -std=c++20 -O3
BIN = gpt2
SRC = main.cc

.PHONY: run build clean

run: build
	./$(BIN)

build: $(BIN)

$(BIN): $(SRC) include/json.hpp
	$(CXX) $(CXXFLAGS) -o $(BIN) $(SRC)

clean:
	rm -f $(BIN)
