#!/bin/bash
# Build and run the scroll-view event-bounds tests against the sources in
# this tree. Exits non-zero while the unchecked event-type write is present.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

LEPT_CFLAGS=$(pkg-config --cflags lept)
LEPT_LIBS=$(pkg-config --libs lept)

g++ -std=c++17 -g -O1 -fsanitize=address,undefined -fno-sanitize-recover=address,undefined \
  -fno-omit-frame-pointer \
  -I src/viewer -I src/ccstruct -I include \
  ${LEPT_CFLAGS} \
  -o "$OUT/scrollview_event_bounds_test" \
  unittest/scrollview_event_bounds_test.cc \
  src/viewer/scrollview.cpp \
  src/viewer/svutil.cpp \
  ${LEPT_LIBS} \
  -pthread

ASAN_OPTIONS=detect_leaks=0:halt_on_error=1:abort_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:abort_on_error=1:print_stacktrace=1 \
  "$OUT/scrollview_event_bounds_test"
