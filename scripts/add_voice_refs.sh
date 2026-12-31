#!/usr/bin/env bash
# Give a finished TTS run the hand-picked Sonya and Lina voices: copies the four "salam" clips (audio, transcript, pace)
# into the run's export, where the TTS playground, the voice agent and the real-estate agent look for voices.
# The run's own automatic references stay. Usage, on the VM: scripts/add_voice_refs.sh <run-id>
set -euo pipefail
RUNS="${RUNS_ROOT:-/srv/mlops/runs}"
SRC="${VOICE_REFS_SRC:-$RUNS/r-eb369cff/export/f5-ckpt/refs}"
run="${1:?usage: $0 <run-id>}"
out=""
for d in cosyvoice-dir f5-ckpt chatterbox-dir; do
  if [ -d "$RUNS/$run/export/$d" ]; then out="$RUNS/$run/export/$d/refs"; break; fi
done
[ -n "$out" ] || { echo "$run has no TTS export yet: wait until the run is done" >&2; exit 1; }
mkdir -p "$out"
for v in "Sonya(salam)" "Sonya(salam take2)" "Lina(salam)" "Lina(salam take2)"; do
  for ext in wav txt pace.json; do cp "$SRC/$v.$ext" "$out/"; done
done
echo "Voices of $run:"; ls "$out" | grep '\.wav$'
