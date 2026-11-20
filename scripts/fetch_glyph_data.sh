#!/usr/bin/env bash
# Downloads the glyph data and fonts at pinned upstream versions into data/glyph_sources/ and verifies each file's
# SHA-256. A file that is already present with the pinned SHA-256 is not downloaded again; any mismatch fails the run
# and leaves no file at the target path.
#
# Pins (owned by this script):
#   - Make Me a Hanzi graphics.txt, COPYING and the English Arphic Public License text:
#     github.com/skishore/makemeahanzi at commit bddc96d41bef78427ed0e034e9f7e31d71fd1b92 (2026-03-08).
#   - Ma Shan Zheng, Zhi Mang Xing and Noto Serif SC (variable, wght 200-900) with their OFL.txt:
#     github.com/google/fonts at commit cc5661d43cd4f9aad5567033a8e15ca28dc35c86 (2026-11-19).
#   - LXGW WenKai Regular: GitHub release v1.530 (2026-10-17) of github.com/lxgw/LxgwWenKai; OFL.txt at the
#     release tag's commit 4becfb4d5cf0c92cfdb60a6e9b504bda43315325.
#   - cnchar order-plugin stroke data (src/cnchar/plugin/order/dict/stroke-order-jian.json, the simplified stroke
#     orders as stroke-code strings, and stroke-table.json, the 26 stroke codes) and LICENSE (MIT):
#     github.com/theajack/cnchar at commit b8397db3e08e88ebbf8acf92b5cbab1a7e4c1550 (2026-08-02), the latest commit of
#     the default branch on 2026-11-20. The data files were last changed in 7413db9b (2023-03-19,
#     stroke-order-jian.json) and 7ed2b519 (2021-07-29, stroke-table.json).
#
# Downloads are anonymous: no token or credential is read.
# Usage: bash scripts/fetch_glyph_data.sh
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$ROOT_DIR/data/glyph_sources"
MAKEMEAHANZI=https://raw.githubusercontent.com/skishore/makemeahanzi/bddc96d41bef78427ed0e034e9f7e31d71fd1b92
GOOGLE_FONTS=https://raw.githubusercontent.com/google/fonts/cc5661d43cd4f9aad5567033a8e15ca28dc35c86/ofl
WENKAI_RELEASE=https://github.com/lxgw/LxgwWenKai/releases/download/v1.530
WENKAI_TREE=https://raw.githubusercontent.com/lxgw/LxgwWenKai/4becfb4d5cf0c92cfdb60a6e9b504bda43315325
CNCHAR=https://raw.githubusercontent.com/theajack/cnchar/b8397db3e08e88ebbf8acf92b5cbab1a7e4c1550

# fetch <relative target> <url> <sha256>
fetch() {
  local target="$DATA_DIR/$1" url="$2" expected="$3"
  if [[ -f "$target" ]] && [[ "$(sha256sum "$target" | cut -d' ' -f1)" == "$expected" ]]; then
    echo "ok (present)  $1"
    return
  fi
  mkdir -p "$(dirname "$target")"
  local partial="$target.partial"
  curl --fail --silent --show-error --location --retry 3 --output "$partial" "$url"
  local measured
  measured="$(sha256sum "$partial" | cut -d' ' -f1)"
  if [[ "$measured" != "$expected" ]]; then
    rm -f "$partial"
    echo "SHA-256 mismatch for $1: expected $expected, measured $measured" >&2
    exit 1
  fi
  mv "$partial" "$target"
  echo "ok (fetched)  $1"
}

fetch makemeahanzi/graphics.txt "$MAKEMEAHANZI/graphics.txt" \
  a28c478b5178e98f67f510b2d52fde08a69dc664654ef43498253b9b764d46ee
fetch makemeahanzi/COPYING "$MAKEMEAHANZI/COPYING" \
  26fa6b699b32401de4b75a4af574c2e0a99b3df6cb12df9313d257ee4634359c
fetch makemeahanzi/APL/ARPHICPL.TXT "$MAKEMEAHANZI/APL/english/ARPHICPL.TXT" \
  3a5e90c0957524a89e48203febcd4492ca4393678abaa7e5b4d70f3ff32b386d

fetch ma_shan_zheng/MaShanZheng-Regular.ttf "$GOOGLE_FONTS/mashanzheng/MaShanZheng-Regular.ttf" \
  6d2546bb189c732a8ca29af9e22457b152387d158aa459e4ac2ce1e51788b7fb
fetch ma_shan_zheng/OFL.txt "$GOOGLE_FONTS/mashanzheng/OFL.txt" \
  d7bdb1cee215b689e23c2f95672a6084c790542170648267a55114103d756a08
fetch zhi_mang_xing/ZhiMangXing-Regular.ttf "$GOOGLE_FONTS/zhimangxing/ZhiMangXing-Regular.ttf" \
  644e0cae9b40f0b10ab729a01bd32032e3973bac22be3dccae01bf6ae7fde969
fetch zhi_mang_xing/OFL.txt "$GOOGLE_FONTS/zhimangxing/OFL.txt" \
  10947328199e369a3e6b4a67e8e5507ed99d5bbb264a1f156415aa9b665e4d15
fetch "noto_serif_sc/NotoSerifSC[wght].ttf" "$GOOGLE_FONTS/notoserifsc/NotoSerifSC%5Bwght%5D.ttf" \
  050080d9255a86808f2945bffac582b31ef32bc36411ce29563b4961670c66f9
fetch noto_serif_sc/OFL.txt "$GOOGLE_FONTS/notoserifsc/OFL.txt" \
  5e0da210fb04058a8c0087985d2d456b931c2579811a49655721d3cf0c36b6d6

fetch lxgw_wenkai/LXGWWenKai-Regular.ttf "$WENKAI_RELEASE/LXGWWenKai-Regular.ttf" \
  2d73eea94ad808999d90c0000c239a84a33b09d4bc6ab6c5b8bbf1eda8a7fc8b
fetch lxgw_wenkai/OFL.txt "$WENKAI_TREE/OFL.txt" \
  1a25e35da1031c6c3436fde545bb9cb5aca954e9873afe510c834b8b79bd21a0

fetch cnchar/stroke-order-jian.json "$CNCHAR/src/cnchar/plugin/order/dict/stroke-order-jian.json" \
  412e3beb587aa5e8b423655226b956eaef0496e8c06e486d7584b2f3e1dbcdcc
fetch cnchar/stroke-table.json "$CNCHAR/src/cnchar/plugin/order/dict/stroke-table.json" \
  3d8faaf8feb76e4e13c3a335a6a3b370a5b1ce0b817c548442852f2090642e4f
fetch cnchar/LICENSE "$CNCHAR/LICENSE" \
  d1bd3660226adebd251dcdd72972f7d254564247d6c5ec6b336532c09f496160

du -sh "$DATA_DIR"
