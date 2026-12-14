#!/bin/bash
# Interleaved timings of the original programs and of builds of the port's
# `files` example (PORTING.md, Performance).
#
#   compare.sh OUT REPS CASES_DIR "CASE..." "LABEL:BIN:THREADS..."
#
# CASE is NAME:MODE:INP, with NAME a directory under CASES_DIR holding the
# inputs, MODE ph2dt or reloc and INP the control file. BIN is the path of
# a `files` binary, or `orig` for $ASEIS_BIN_DIR/{ph2dt,hypoDD}. Each run
# gets a fresh temporary directory holding copies of the case's files (the
# programs write outputs, some with input names such as event.dat, so
# nothing is linked back to CASES_DIR, which the script only reads). One
# line per run is appended to OUT: label, case, mode, threads, repeat,
# 1-minute load, wall and user time (s), peak RSS (KB), and the port's
# compute time (s).
set -euo pipefail
OUT=$1; REPS=$2; CASES_DIR=$3; CASES=$4; BINS=$5
CASES_DIR=$(realpath "$CASES_DIR")
# The build/ directories of this checkout and of the main checkout (for a
# worktree), which hold the reference binaries and example data.
HERE=$(dirname "$(realpath "$0")")
TOP=$(git -C "$HERE" rev-parse --show-toplevel)
MAIN=$(dirname "$(realpath "$(git -C "$HERE" rev-parse --git-common-dir)")")
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
# The only paths written: OUT and the temporary directory.
for p in "$(realpath -m "$OUT")" "$WORK"; do
  case "$p/" in
    "$CASES_DIR"/* | "$TOP/build"/* | "$MAIN/build"/*)
      echo "refusing to write $p (inside $CASES_DIR or a build/ directory)" >&2; exit 2 ;;
  esac
done
for rep in $(seq 1 "$REPS"); do
  for c in $CASES; do
    IFS=: read -r name mode inp <<< "$c"
    for b in $BINS; do
      IFS=: read -r label bin threads <<< "$b"
      d=$WORK/$label-$name-$mode
      rm -rf "$d"; mkdir -p "$d"
      # Regular files only, dereferenced, copied read-write.
      find -L "$CASES_DIR/$name" -maxdepth 1 -type f -exec cp -L {} "$d/" \;
      chmod u+w "$d"/*
      if [ "$mode" = ph2dt ]; then rm -f "$d/dt.ct" "$d/event.sel" "$d/station.sel"; fi
      load=$(cut -d' ' -f1 /proc/loadavg)
      if [ "$bin" = orig ]; then
        prog=$ASEIS_BIN_DIR/hypoDD
        [ "$mode" = ph2dt ] && prog=$ASEIS_BIN_DIR/ph2dt
        (cd "$d" && /usr/bin/time -f '%e %U %M' -o time.txt "$prog" "$inp" > /dev/null 2>&1 < /dev/null)
        comp=-
      else
        (cd "$d" && RAYON_NUM_THREADS=$threads /usr/bin/time -f '%e %U %M' -o time.txt \
          "$bin" "$mode" . "$inp" 2> err.txt)
        comp=$(grep -o 'compute=[0-9.]*' "$d/err.txt" | cut -d= -f2)
      fi
      read -r wall user rss < <(tail -1 "$d/time.txt")
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$name" "$mode" \
        "$threads" "$rep" "$load" "$wall" "$user" "$rss" "$comp" >> "$OUT"
    done
  done
done
