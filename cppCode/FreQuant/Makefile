BUILD_DIR ?= build
BUILD_TYPE ?= Release
JOBS ?= $(shell nproc)

.PHONY: all configure build test smoke clean

all: build

configure:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE)

build: configure
	cmake --build $(BUILD_DIR) -j $(JOBS)

test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure

smoke: build
	BUILD_DIR=$(BUILD_DIR) ./scripts/run_smoke.sh

clean:
	cmake -E remove_directory $(BUILD_DIR)
