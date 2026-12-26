#!/usr/bin/env bash
# Does this Blood build a module whose memory several workers can share?
rm -rf ../shared && mkdir ../shared && cp kernel.blood ../shared/
for flags in '"--shared-memory", "--import-memory", "--max-memory=1073741824"' '"--import-memory"'; do
  cat > ../shared/package.blood <<END
Package {
    name: "kernel"
    caps: []
    ffi: Ffi { symbols: ["convolve", "arrange"], common: Link { ld_flags: [$flags] } }
}
END
  echo "asked for $flags:"; (cd ../shared && blood build kernel --target wasm32-unknown-unknown --emit cdylib -o shared.wasm 2>&1 | tail -4)
done
