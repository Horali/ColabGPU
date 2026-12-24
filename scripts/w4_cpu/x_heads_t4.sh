# x_heads_t4.sh <zip> <f0 checkpoint> <data> <result>: one new run, then the restore check in a new process.
set -o pipefail
Z=$1 F0=$2 DEV=$3 R=$4
START_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ); echo "[START_UTC] $START_UTC"
rem() { echo $(($(date -u -d "$START_UTC" +%s) + 12000 - $(date -u +%s) - 15)); }
W=$(mktemp -d /content/x_heads_XXXXXX)
python3 -m zipfile -e "$Z" "$W/x_heads_code" && cd "$W/x_heads_code" || exit 95
timeout -k 15s "$(rem)s" python3 -O run_heads.py new --data "$DEV" --f0 "$F0" --out "$R/run" --started-utc "$START_UTC" 2>&1 | tee "$W/new.log"
rc=$?; echo "[x_heads] new rc=$rc"; [ $rc -eq 0 ] || exit $rc
SHA=$(grep DURABLE_INDEX "$W/new.log" | tail -1 | awk '{print $NF}'); echo "[x_heads] detached index $SHA"
cp -a "$R/run" "$W/saved" || exit 96
timeout -k 15s "$(rem)s" python3 -O run_heads.py verify --data "$DEV" --saved "$W/saved" --index-sha "$SHA" --out "$W/verified"
rc=$?; echo "[x_heads] verify rc=$rc"
[ -f "$W/verified/import_verified.json" ] && cp "$W/verified/import_verified.json" "$R/"
exit $rc
