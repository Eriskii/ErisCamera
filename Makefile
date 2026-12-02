CARGO ?= cargo
OUT   := target/dist
APP   := $(OUT)/ErisCamera.app

export MACOSX_DEPLOYMENT_TARGET := 26.0

.PHONY: app install test check fmt clean

app:
	$(CARGO) build --release -p eriscamera
	rm -rf $(APP)
	mkdir -p $(APP)/Contents/MacOS $(APP)/Contents/Resources
	cp resources/Info.plist $(APP)/Contents/
	cp resources/AppIcon.icns $(APP)/Contents/Resources/
	cp target/release/eriscamera $(APP)/Contents/MacOS/ErisCamera
	codesign --force --sign "$${ERISCAMERA_SIGN:--}" $(APP)

install: app
	mkdir -p ~/Applications
	rm -rf ~/Applications/ErisCamera.app
	cp -R $(APP) ~/Applications/

test:
	$(CARGO) test --workspace

check:
	$(CARGO) check --workspace --all-targets

fmt:
	$(CARGO) fmt --all

clean:
	$(CARGO) clean
