#!/usr/bin/env bash
# Extended CLI smoke test (coverage of the training / classifier / utility code paths).
#   cli_smoke_extended.sh <darknet-exe> <weights-dir> <image-list.txt (darknet labels next to images)> <work-dir> [gpu flags, e.g. -i 0 or -nogpu]
# Runs tests/smoke/cli_smoke.sh first, then:
#   detector: train with random=1 (resize_network) + letter_box + -map, test -save_labels/-ext_output,
#             map with -iou_thresh 0.75 / -points 0, recall, calc_anchors
#   classifier: 2-class dataset from 16 images: train 3 iterations, valid, predict, -t top-k
#   misc: partial, imtest
set -u
DN=$(readlink -f "$1"); W=$(readlink -f "$2"); LIST=$(readlink -f "$3"); WORK=$4; shift 4; GPUFLAGS=${*:-}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
"$HERE/cli_smoke.sh" "$DN" "$W" "$LIST" "$WORK" $GPUFLAGS; fail=$?
WORK=$(readlink -f "$WORK"); X=$WORK/ext; mkdir -p "$X/backup" "$X/cls"
check() { if grep -Eq "$2" "$3"; then echo "PASS $1"; else echo "FAIL $1 (see $3)"; tail -n 5 "$3"; fail=1; fi; }
cd "$REPO" || exit 2

# ---- detector: training features ----
sed -e 's/^random=.*/random=1/' -e 's/^jitter=.*/jitter=.3/' -e 's/^\[net\]/[net]\nletter_box=1/' \
    "$WORK/train.cfg" > "$X/train_random.cfg"
grep -q '^random=1' "$X/train_random.cfg" || sed -i 's/^\[yolo\]/[yolo]\nrandom=1/' "$X/train_random.cfg"
sed "s#backup=.*#backup=$X/backup#" "$WORK/smoke.data" > "$X/smoke.data"
"$DN" detector train "$X/smoke.data" "$X/train_random.cfg" "$W/yolov4-tiny.conv.29" -dont_show -nocolor -map $GPUFLAGS > "$X/train_random.log" 2>&1
check "train random=1 letter_box -map" 'mean average precision \(mAP@0\.50\) = [0-9]' "$X/train_random.log"
"$DN" detector test cfg/coco.data cfg/yolov4-tiny.cfg "$W/yolov4-tiny.weights" -dont_show -ext_output -save_labels -thresh 0.3 $GPUFLAGS < "$WORK/list8.txt" > "$X/test_list.log" 2>&1
check "test (stdin list) -save_labels" 'Predicted in' "$X/test_list.log"
"$DN" detector map "$X/smoke.data" cfg/yolov4-tiny.cfg "$W/yolov4-tiny.weights" -iou_thresh 0.75 -points 0 $GPUFLAGS > "$X/map75.log" 2>&1
check "map -iou_thresh 0.75 -points 0" 'mAP@0\.75\)' "$X/map75.log"
"$DN" detector recall "$X/smoke.data" cfg/yolov4-tiny.cfg "$W/yolov4-tiny.weights" $GPUFLAGS > "$X/recall.log" 2>&1
check "recall" 'Recall' "$X/recall.log"
(cd "$X" && "$DN" detector calc_anchors "$X/smoke.data" -num_of_clusters 6 -width 416 -height 416 -dont_show > "$X/anchors.log" 2>&1)
check "calc_anchors" 'anchors = ' "$X/anchors.log"

# ---- classifier: 2 classes, names contain the label ----
i=0
while read -r img; do
  [ $i -ge 16 ] && break
  lab=classone; [ $((i % 2)) = 1 ] && lab=classtwo
  cp "$img" "$X/cls/${lab}_$i.jpg"; i=$((i+1))
done < "$LIST"
ls "$X"/cls/*.jpg > "$X/cls_list.txt"
printf 'classone\nclasstwo\n' > "$X/cls_labels.txt"
cat > "$X/cls.data" <<EOF
classes=2
train=$X/cls_list.txt
valid=$X/cls_list.txt
labels=$X/cls_labels.txt
backup=$X/backup
top=2
EOF
cat > "$X/cls.cfg" <<'EOF'
[net]
batch=8
subdivisions=1
width=64
height=64
channels=3
momentum=0.9
decay=0.0005
max_crop=72
min_crop=56
angle=7
hue=.1
saturation=.75
exposure=.75
learning_rate=0.01
policy=poly
power=4
max_batches=3

[convolutional]
batch_normalize=1
filters=8
size=3
stride=1
pad=1
activation=leaky

[maxpool]
size=2
stride=2

[convolutional]
batch_normalize=1
filters=16
size=3
stride=1
pad=1
activation=leaky

[avgpool]

[convolutional]
filters=2
size=1
stride=1
pad=1
activation=linear

[softmax]
groups=1
EOF
"$DN" classifier train "$X/cls.data" "$X/cls.cfg" -dont_show -topk $GPUFLAGS > "$X/cls_train.log" 2>&1
check "classifier train" 'Saving weights to .*cls_final\.weights' "$X/cls_train.log"
"$DN" classifier valid "$X/cls.data" "$X/cls.cfg" "$X/backup/cls_final.weights" $GPUFLAGS > "$X/cls_valid.log" 2>&1
check "classifier valid" 'top 2' "$X/cls_valid.log"
"$DN" classifier predict "$X/cls.data" "$X/cls.cfg" "$X/backup/cls_final.weights" "$X/cls/classone_0.jpg" -t 2 $GPUFLAGS > "$X/cls_predict.log" 2>&1
check "classifier predict" 'class(one|two)' "$X/cls_predict.log"

# ---- misc ----
"$DN" partial cfg/yolov4-tiny.cfg "$W/yolov4-tiny.weights" "$X/partial.conv.10" 10 > "$X/partial.log" 2>&1
check "partial" 'Saving weights to' "$X/partial.log"
exit $fail
