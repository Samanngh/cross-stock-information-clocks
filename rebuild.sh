#!/usr/bin/env bash
# Optional data refresh. Each public feed is multi-gigabyte so only fetch its opening prefix.
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -O3 itch.cpp -o itch -lz
mkdir -p data
while IFS=, read -r date url; do
  [[ "$date" = date ]] && continue
  curl -fsSL --retry 3 --range 0-899999999 "$url" -o sample.part.gz
  ./itch sample.part.gz "$date" 20 > bars.part
  gzip -cn bars.part >"data/$date.csv.gz"
  rm -f bars.part sample.part.gz
done < dates.csv
