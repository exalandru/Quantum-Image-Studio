# QIS build entry points. Run from src/app.
ROOT      := $(abspath ../..)
DIST      := $(ROOT)/dist
APP       ?= $(DIST)/Quantum Image Studio.app
ENGINEDIR := $(ROOT)/src/engine
# CFBundleVersion: one integer, the repo's commit count (monotonic on this branch). Override with BUILD=<n>.
BUILD     ?= $(shell git -C "$(ROOT)" rev-list --count HEAD)
# QuantumPrerelease: the test-version marker of this build (`rc.2`), read by the in-app update check. Empty for a final: `make app PRERELEASE=`.
PRERELEASE ?= rc.2
INSTALL   := /Applications/Quantum Image Studio.app

.PHONY: build test engine app install clean

build:
	swift build

test:
	swift test

engine:
	cd $(ENGINEDIR) && swift build -c release --product qis-engine

app: engine
	swift build -c release --product QIS
	rm -rf "$(APP)"
	mkdir -p "$(APP)/Contents/MacOS" "$(APP)/Contents/Resources"
	BIN=$$(swift build -c release --show-bin-path); \
	  cp "$$BIN/QIS" "$(APP)/Contents/MacOS/QIS"
	ENGBIN=$$(cd $(ENGINEDIR) && swift build -c release --show-bin-path); \
	  cp "$$ENGBIN/qis-engine" "$(APP)/Contents/MacOS/qis-engine"; \
	  if [ -f "$$ENGBIN/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib" ]; then \
	    cp "$$ENGBIN/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib" "$(APP)/Contents/MacOS/mlx.metallib"; \
	  elif [ -f "$$ENGBIN/mlx.metallib" ]; then \
	    cp "$$ENGBIN/mlx.metallib" "$(APP)/Contents/MacOS/mlx.metallib"; \
	  else \
	    echo "ERROR: mlx metallib not found under $$ENGBIN" >&2; exit 1; \
	  fi
	@# Every SwiftPM resource bundle the engine links (swift-transformers_Hub, swift-crypto_Crypto, ...): the generated Bundle.module
	@# accessors look for them in the app's Resources, and trap at first use when one is missing.
	ENGBIN=$$(cd $(ENGINEDIR) && swift build -c release --show-bin-path); \
	  for b in "$$ENGBIN"/*.bundle; do cp -R "$$b" "$(APP)/Contents/Resources/"; done; \
	  ls "$(APP)/Contents/Resources" | grep -q 'swift-transformers_Hub.bundle' || { echo "ERROR: engine resource bundles not copied" >&2; exit 1; }
	@# The QuantumKit packages' resources (QuantumModels: the suite icons; QuantumUI) are read through their SwiftPM resource bundles.
	cp -R "$$(swift build -c release --show-bin-path)"/QuantumKit_*.bundle "$(APP)/Contents/Resources/"
	test -n "$(BUILD)" || { echo "BUILD is empty (git rev-list --count HEAD failed)" >&2; exit 1; }
	sed -e 's/__BUILD__/$(BUILD)/g' -e 's/__PRERELEASE__/$(PRERELEASE)/g' Info.plist > "$(APP)/Contents/Info.plist"
	cp "$(ROOT)/assets/icons/icon.icns" "$(APP)/Contents/Resources/AppIcon.icns"
	cp Sources/QISCore/Resources/footprints.json Sources/QISCore/Resources/quantum-requirements.json "$(APP)/Contents/Resources/"
	cp Sources/QISCore/Resources/krea-styles.json Sources/QISCore/Resources/krea-style-*.jpg "$(APP)/Contents/Resources/"
	cp "$(ROOT)/LICENSE" "$(ROOT)/THIRD-PARTY-NOTICES.md" "$(APP)/Contents/Resources/"
	rm -rf "$(APP)/Contents/Resources/rewrite"
	cp -R "$(ENGINEDIR)/Resources/rewrite" "$(APP)/Contents/Resources/rewrite"
	"$(ROOT)/scripts/sign.sh" app "$(APP)"
	@# The packaged engine must find its own resources (no weights, no GPU); a failure here fails the build.
	"$(APP)/Contents/MacOS/qis-engine" --self-check
	@echo "built $(APP)"

install:
	@if pgrep -x QIS >/dev/null 2>&1; then \
	  echo "ERROR: QIS is currently running; quit QIS before installing." >&2; \
	  exit 1; \
	fi
	@if [ ! -d "$(APP)" ]; then \
	  echo "ERROR: $(APP) does not exist; run 'make app' first." >&2; \
	  exit 1; \
	fi
	rm -rf "$(INSTALL)"
	cp -R "$(APP)" "$(INSTALL)"
	@echo "installed $(INSTALL)"

clean:
	rm -rf .build $(DIST)
