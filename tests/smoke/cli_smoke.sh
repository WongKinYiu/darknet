#!/usr/bin/env bash
# CLI smoke test of the darknet executable: detector test / valid / map / train (few iterations).
#   cli_smoke.sh <darknet-exe> <weights-dir> <image-list.txt (darknet labels next to images)> <work-dir> [-gpu-flags]
# Exits non-zero if any check fails.
set -u
DN=$(readlink -f "$1"); W=$(readlink -f "$2"); LIST=$(readlink -f "$3"); WORK=$4; shift 4; GPUFLAGS=${*:-}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$WORK/backup" && WORK=$(readlink -f "$WORK")
head -n 8 "$LIST" > "$WORK/list8.txt"
cat > "$WORK/smoke.data" <<EOF
classes=80
train=$WORK/list8.txt
valid=$WORK/list8.txt
names=$REPO/cfg/coco.names
backup=$WORK/backup
results=$WORK
eval=coco
EOF
# short-training cfg: yolov4-tiny at 224x224, batch 4, 3 iterations
sed -e 's/^batch=.*/batch=4/' -e 's/^subdivisions=.*/subdivisions=1/' -e 's/^width=.*/width=224/' \
    -e 's/^height=.*/height=224/' -e 's/^max_batches *=.*/max_batches=3/' -e 's/^steps=.*/steps=2,3/' \
    -e 's/^burn_in=.*/burn_in=1/' "$REPO/cfg/yolov4-tiny.cfg" > "$WORK/train.cfg"
fail=0
check() { # name, grep-pattern, logfile
    if grep -Eq "$2" "$3"; then echo "PASS $1"; else echo "FAIL $1 (see $3)"; tail -n 5 "$3"; fail=1; fi
}
cd "$REPO" || exit 2
"$DN" detector test cfg/coco.data cfg/yolov4-tiny.cfg "$W/yolov4-tiny.weights" data/dog.jpg -dont_show -ext_output $GPUFLAGS > "$WORK/test.log" 2>&1
check "detector test" '^dog: [0-9]+%' "$WORK/test.log"
"$DN" detector valid "$WORK/smoke.data" cfg/yolov4-tiny.cfg "$W/yolov4-tiny.weights" -out smoke_results $GPUFLAGS > "$WORK/valid.log" 2>&1
check "detector valid" 'Total Detection Time' "$WORK/valid.log"
check "detector valid (json)" '"category_id"' "$WORK/smoke_results.json"
"$DN" detector map "$WORK/smoke.data" cfg/yolov4-tiny.cfg "$W/yolov4-tiny.weights" -points 101 $GPUFLAGS > "$WORK/map.log" 2>&1
check "detector map" 'mean average precision \(mAP@0\.50\) = 0\.[0-9]+' "$WORK/map.log"
"$DN" detector train "$WORK/smoke.data" "$WORK/train.cfg" "$W/yolov4-tiny.conv.29" -dont_show -nocolor $GPUFLAGS > "$WORK/train.log" 2>&1
check "detector train (loss finite)" '^ *3: [0-9.]+, [0-9.]+ avg loss' "$WORK/train.log"
check "detector train (weights saved)" 'Saving weights to .*train_final\.weights' "$WORK/train.log"
"$DN" detector test "$WORK/smoke.data" "$WORK/train.cfg" "$WORK/backup/train_final.weights" data/dog.jpg -dont_show $GPUFLAGS > "$WORK/reload.log" 2>&1
check "reload trained weights" 'Predicted in' "$WORK/reload.log"
exit $fail
