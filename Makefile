# Quantum Image Studio (QIS) -- root entry point. The app's own Makefile is src/app/Makefile.
ROOT      := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
DIST      := $(ROOT)/dist
ENGINEDIR := $(ROOT)/src/engine
APPDIR    := $(ROOT)/src/app

# Python for the Pillow/numpy artwork scripts: the goldens venv, else the repo venv, else system.
PYTHON ?= $(firstword $(wildcard $(ROOT)/build/goldens-venv/bin/python $(ROOT)/.venv/bin/python) python3)
# ruff: the repo venv's, else one on PATH.
RUFF   ?= $(firstword $(wildcard $(ROOT)/.venv/bin/ruff) ruff)

.PHONY: release help build build-engine build-app test test-engine test-engine-real test-app lint install build-dmg \
	dmg-background dmg-preview app-icon clean

help:
	@printf '%s\n' \
		'make build           Build the engine and the app (release)' \
		'make build-app       Assemble dist/Quantum Image Studio.app (engine, metallib, resources, ad-hoc signed)' \
		'make test            Run the engine and app test suites (slow: several minutes each)' \
		'make test-engine-real FAMILY=<name>  One family'"'"'s real-weight classes, strict (a missing weight or golden FAILS); families: $(REAL_FAMILIES)' \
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
# uses it); with it on, every conv-heavy parity test (VAEs) drifts past its bound.
#
# Both suites run through scripts/swift-test-guarded.sh: it kills the run when the summed PHYSICAL footprint (MLX/Metal memory
# included, unlike RSS) of the test process tree exceeds TEST_MEM_LIMIT_GB, and prints the peak. Defaults are per suite
# (engine 32, app 8); an environment or command-line TEST_MEM_LIMIT_GB overrides them.
GUARD := $(ROOT)/scripts/swift-test-guarded.sh

test-engine: TEST_MEM_LIMIT_GB ?= 32
test-engine:
	cd "$(ENGINEDIR)" && MLX_CONV_WINOGRAD=0 TEST_MEM_LIMIT_GB=$(TEST_MEM_LIMIT_GB) "$(GUARD)"

# One family's real-weight classes, in strict mode: QIS_REQUIRE_WEIGHTS=<family> turns every missing weight, golden or store model of
# that family into a failure instead of a skip (src/engine/Tests/QISTestSupport/RealWeights.swift). One --filter regex per family.
# Data layout and variables: DEVELOPERS.md, "Real-weight tests".
REAL_FAMILIES := krea2 qwen21 flux3 h3image anima ideogram46 fibo2 moss ltx25 stylus
E := QISEngineTests
REAL_krea2       := $(E)\.(Krea2ParityTests|TextEncoderParityTests|VAEParityTests|Img2ImgParityTests|VAEWeightKeysTests|LatentPreviewTests|ConverterTests)
REAL_qwen21      := $(E)\.(Qwen21ParityTests|EditParityTests|VAEParityTests|LatentPreviewTests|ConverterTests)
REAL_flux3       := $(E)\.(Flux3ParityTests|EditParityTests|VAEParityTests|LatentPreviewTests)
REAL_h3image     := $(E)\.(H3ImageParityTests|LatentPreviewTests)
REAL_anima       := $(E)\.(AnimaParityTests|Img2ImgParityTests|LatentPreviewTests)
REAL_ideogram46  := $(E)\.(Ideogram46ParityTests|LatentPreviewTests)
REAL_fibo2       := $(E)\.Fibo2ParityTests
REAL_moss        := $(E)\.MossParityTests
REAL_ltx25       := ($(E)\.(LTXBF16ParityTests|LTXConditioningParityTests|LTXConverterTests|LTXDiffVAEParityTests|LTXDiTParityTests|LTXSamplerParityTests|LTXTextParityTests|LTXTokenizerParityTests|LTXVAEParityTests|LTXVideoEncoderParityTests)|LTXServeIntegrationTests)
REAL_stylus      := ($(E)\.StylusRewriteRealModelTests|RewriteServerTests)

test-engine-real: TEST_MEM_LIMIT_GB ?= 80
test-engine-real: TEST_TIMEOUT_S ?= 1800
test-engine-real:
	@test -n "$(FAMILY)" -a -n "$(REAL_$(FAMILY))" || { echo "usage: make test-engine-real FAMILY=<$(REAL_FAMILIES)>"; exit 2; }
	cd "$(ENGINEDIR)" && MLX_CONV_WINOGRAD=0 QIS_REQUIRE_WEIGHTS=$(FAMILY) TEST_TIMEOUT_S=$(TEST_TIMEOUT_S) TEST_MEM_LIMIT_GB=$(TEST_MEM_LIMIT_GB) "$(GUARD)" --filter '$(REAL_$(FAMILY))'

test-app: TEST_MEM_LIMIT_GB ?= 8
test-app:
	cd "$(APPDIR)" && TEST_MEM_LIMIT_GB=$(TEST_MEM_LIMIT_GB) "$(GUARD)"

# Pure check on the app bundle recipe (nothing is built): it must copy LICENSE and THIRD-PARTY-NOTICES.md into Contents/Resources.
check-notices:
	"$(ROOT)/scripts/check-bundle-notices.sh" --self-test
	"$(ROOT)/scripts/check-bundle-notices.sh"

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

# The only way to build what gets published: the kind of release is explicit (PRERELEASE=rc.N, or PRERELEASE= for a final), the tree is
# committed, and ../QuantumKit sits on the tag of QUANTUMKIT_VERSION (scripts/release-guard.sh). With QUANTUM_SIGN_IDENTITY set to a
# Developer ID, the app and the image are signed with it, notarized and stapled (scripts/sign.sh); a final requires it.
release:
	@scripts/release-guard.sh "$(origin PRERELEASE)"
	QUANTUM_NOTARIZE=$${QUANTUM_SIGN_IDENTITY:+1} $(MAKE) build-dmg

clean:
	rm -rf "$(DIST)" "$(ENGINEDIR)/.build" "$(APPDIR)/.build"
