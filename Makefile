CC      = gcc
CFLAGS  = -Wall -Wextra -g -O2
LDFLAGS = -lm

# Common source files (all examples and tests link against these)
COMMON_SRC = src/matrix.c src/activation.c src/loss.c \
             src/layer.c src/network.c src/utils.c

# ---------------------------------------------------------------
# Default target: build everything
# ---------------------------------------------------------------
all: xor iris test_matrix test_activation test_backprop

# ---------------------------------------------------------------
# Examples
# ---------------------------------------------------------------
xor: examples/xor.c $(COMMON_SRC)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

iris: examples/iris.c $(COMMON_SRC)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

# ---------------------------------------------------------------
# Tests
# ---------------------------------------------------------------
test_matrix: tests/test_matrix.c src/matrix.c
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_activation: tests/test_activation.c src/activation.c src/matrix.c
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test_backprop: tests/test_backprop.c $(COMMON_SRC)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

# ---------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------
test: test_matrix test_activation test_backprop
	@echo ""
	@echo ">>> Running test_matrix"
	./test_matrix
	@echo ""
	@echo ">>> Running test_activation"
	./test_activation
	@echo ""
	@echo ">>> Running test_backprop"
	./test_backprop

# ---------------------------------------------------------------
# Run examples
# ---------------------------------------------------------------
run_xor: xor
	./xor

run_iris: iris
	./iris

# ---------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------
clean:
	rm -f xor iris test_matrix test_activation test_backprop \
	      data/iris_weights.bin

.PHONY: all test run_xor run_iris clean
