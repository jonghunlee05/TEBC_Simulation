#!/usr/bin/env bash
# Downloads the PseudoDojo PBE norm-conserving pseudopotentials (nc-sr-04,
# standard accuracy, UPF) and the "3plus" lanthanide set (4f in core),
# checks the archives against fixed SHA-256 sums, and puts the elements the
# DFT check needs into dft/pseudo/. Lu and Yb come from the 3plus set.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p pseudo dl
get() {  # url file sha256
  [ -f "dl/$2" ] || curl -sSL --retry 6 --retry-all-errors --retry-delay 10 --connect-timeout 30 --max-time 900 -o "dl/$2" "$1"
  echo "$3  dl/$2" | sha256sum -c -
}
get https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz std.tgz \
    603d7f07d364b60b321aa5c8eb0ae809aab339c3e884e4b62f31c35370991067
get https://www.pseudo-dojo.org/pseudos/nc-sr-04-3plus_pbe_standard_upf.tgz 3plus.tgz \
    fca17712108ad8f6f8401552293da306dab8f34d48ff2bdc42e85ab028de7ec3
rm -rf dl/std dl/3plus && mkdir -p dl/std dl/3plus
tar xzf dl/std.tgz -C dl/std && tar xzf dl/3plus.tgz -C dl/3plus
for el in O Si Ca Sc Y; do cp "$(find dl/std -name "$el.upf" | head -1)" pseudo/; done
for el in Lu Yb; do cp "$(find dl/3plus -name "$el.upf" | head -1)" pseudo/; done
ls -l pseudo
