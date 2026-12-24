# x_heads_resume.sh resume|verify <zip> <data> <result> [<saved run folder>]: finish the lost F1 export without a fit, then the restore check.
set -o pipefail
MODE=$1 Z=$2 DEV=$3 R=$4 SAVED=$5
KEEP=/content/xh_saved
rem() { echo $(($(date -u -d 2026-12-24T18:07:05Z +%s) + 12000 - $(date -u +%s) - 15)); }
[ "$(rem)" -gt 60 ] || { echo "[x_heads] the 200 min limit is over"; exit 98; }
W=$(mktemp -d /content/x_heads_XXXXXX)
python3 -m zipfile -e "$Z" "$W/x_heads_code" && cd "$W/x_heads_code" || exit 95
if [ "$MODE" = resume ]; then
  mkdir -p "$R" && cp -a "$SAVED" "$R/run" || exit 96
  timeout -k 15s "$(rem)s" python3 -O run_heads.py resume --data "$DEV" --out "$R/run" --index-sha b1be99ba21b331b382fe94e354c9ff18a5d97c6bb8abce9323bc473d5b177a2e 2>&1 | tee "$W/resume.log"
  rc=$?; echo "[x_heads] resume rc=$rc"; [ $rc -eq 0 ] || exit $rc
  cp -a "$R/run" "$KEEP" && grep DURABLE_INDEX "$W/resume.log" | tail -1 | awk '{print $NF}' | tee "$KEEP.sha"
  exit $?
fi
[ -s "$KEEP.sha" ] || { echo "[x_heads] no finished export on this machine"; exit 97; }
timeout -k 15s "$(rem)s" python3 -O run_heads.py verify --data "$DEV" --saved "$KEEP" --index-sha "$(cat $KEEP.sha)" --out "$W/verified"
rc=$?; echo "[x_heads] verify rc=$rc"
mkdir -p "$R"; [ -f "$W/verified/import_verified.json" ] && cp "$W/verified/import_verified.json" "$R/"
exit $rc
