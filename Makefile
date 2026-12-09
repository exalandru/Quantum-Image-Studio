# Quantum Image Studio (QIS) -- root entry point. The app's own Makefile is src/app/Makefile.
ROOT      := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
DIST      := $(ROOT)/dist
ENGINEDIR := $(ROOT)/src/engine
APPDIR    := $(ROOT)/src/app

# Python for the Pillow/numpy artwork scripts: the goldens venv, else the repo venv, else system.
PYTHON ?= $(firstword $(wildcard $(ROOT)/build/goldens-venv/bin/python $(ROOT)/.venv/bin/python) python3)
# ruff: the repo venv's, else one on PATH.
RUFF   ?= $(firstword $(wildcard $(ROOT)/.venv/bin/ruff) ruff)

.PHONY: help build build-engine build-app test test-engine test-app lint install build-dmg \
	dmg-background dmg-preview app-icon clean

help:
	@printf '%s\n' \
		'make build           Build the engine and the app (release)' \
		'make build-app       Assemble dist/Quantum Image Studio.app (engine, metallib, resources, ad-hoc signed)' \
		'make test            Run the engine and app test suites (slow: several minutes each)' \
		'make lint            ruff over tools/ and scripts/' \
		'make install         Copy the app to /Applications (refuses while QIS is running)' \
		'make build-dmg       Package the app into dist/Quantum-Image-Studio-<version>.dmg' \
		'make dmg-background  Re-render assets/dmg/background*.png (rare; commit the result)' \
		'make dmg-preview     Composite the real icons onto the background -> /tmp/qis-dmg-preview.png' \
		'make app-icon        Render assets/icons/*.svg to png/ and repack icon.icns (rare)' \
		'make clean           Remove dist/ and the SwiftPM build directories'

build: build-engine build-app

build-engine:
	cd "$(ENGINEDIR)" && swift build -c release --product qis-engine

build-app:
	$(MAKE) -C "$(APPDIR)" app

test: test-engine test-app

# The goldens were captured with MLX's Winograd convolution off (the Python side never
# uses it); with it on, every conv-heavy parity test (VAEs, Real-ESRGAN) drifts past its bound.
#
# Both suites run through scripts/swift-test-guarded.sh: it kills the run when the summed PHYSICAL footprint (MLX/Metal memory
# included, unlike RSS) of the test process tree exceeds TEST_MEM_LIMIT_GB, and prints the peak. Defaults are per suite
# (engine 32, app 8); an environment or command-line TEST_MEM_LIMIT_GB overrides them.
GUARD := $(ROOT)/scripts/swift-test-guarded.sh

test-engine: TEST_MEM_LIMIT_GB ?= 32
test-engine:
	cd "$(ENGINEDIR)" && MLX_CONV_WINOGRAD=0 TEST_MEM_LIMIT_GB=$(TEST_MEM_LIMIT_GB) "$(GUARD)"

test-app: TEST_MEM_LIMIT_GB ?= 8
test-app:
	cd "$(APPDIR)" && TEST_MEM_LIMIT_GB=$(TEST_MEM_LIMIT_GB) "$(GUARD)"

lint:
	"$(RUFF)" check --config "$(ROOT)/ruff.toml" "$(ROOT)/tools" "$(ROOT)/scripts"

install:
	$(MAKE) -C "$(APPDIR)" install

# Uses the committed assets/dmg/*.png: no Python needed to package.
build-dmg: build-app
	"$(ROOT)/scripts/make-dmg.sh"

# NOT a build dependency: the PNGs are committed.
dmg-background:
	"$(PYTHON)" "$(ROOT)/scripts/dmg-background.py"

dmg-preview:
	"$(PYTHON)" "$(ROOT)/scripts/dmg-preview.py"

# Renders assets/icons/*.svg into png/, then packs icon.icns, validating every slot.
app-icon:
	node "$(ROOT)/scripts/render-app-icon.mjs"
	node "$(ROOT)/scripts/pack-app-icon.mjs"

clean:
	rm -rf "$(DIST)" "$(ENGINEDIR)/.build" "$(APPDIR)/.build"
