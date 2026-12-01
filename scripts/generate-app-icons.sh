#!/bin/sh
# Builds the app-bundle icon set from crates/deco-gui/assets/icon.svg: the
# artwork drawn in light gray on a dark rounded tile (macOS icon grid), then
# rendered to the PNG sizes cargo-packager turns into .icns and Linux icons,
# plus a multi-size .ico for Windows. Needs rsvg-convert and ImageMagick.
set -eu

cd "$(dirname "$0")/.."
source_svg=crates/deco-gui/assets/icon.svg
out=crates/deco-gui/assets/app-icon
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

mkdir -p "$out"
artwork=$(sed -e 's#<svg[^>]*>##' -e 's#</svg>##' -e 's/currentColor/#d6d6d6/g' "$source_svg")
cat > "$out/app-icon.svg" <<SVG
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024">
  <rect x="100" y="100" width="824" height="824" rx="185" fill="#303030"/>
  <g transform="translate(160 160) scale(11)">
$artwork
  </g>
</svg>
SVG

render() {
    rsvg-convert --width "$1" --height "$1" --keep-aspect-ratio "$out/app-icon.svg" --output "$2"
}

render 32 "$out/32x32.png"
render 128 "$out/128x128.png"
render 256 "$out/128x128@2x.png"
render 256 "$out/256x256.png"
render 512 "$out/512x512.png"
render 1024 "$out/512x512@2x.png"

for size in 16 24 32 48 64 256; do
    render "$size" "$tmp/$size.png"
done
magick "$tmp/16.png" "$tmp/24.png" "$tmp/32.png" "$tmp/48.png" "$tmp/64.png" "$tmp/256.png" "$out/icon.ico"
