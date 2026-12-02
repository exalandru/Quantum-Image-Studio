# QIS build entry points. Run from src/app.
ROOT      := $(abspath ../..)
DIST      := $(ROOT)/dist
APP       ?= $(DIST)/Quantum Image Studio.app
ENGINEDIR := $(ROOT)/src/engine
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
	cp Info.plist "$(APP)/Contents/Info.plist"
	cp "$(ROOT)/assets/icons/icon.icns" "$(APP)/Contents/Resources/AppIcon.icns"
	cp Sources/QISCore/Resources/footprints.json "$(APP)/Contents/Resources/footprints.json"
	rm -rf "$(APP)/Contents/Resources/rewrite"
	cp -R "$(ENGINEDIR)/Resources/rewrite" "$(APP)/Contents/Resources/rewrite"
	codesign --force --deep -s - "$(APP)"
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
