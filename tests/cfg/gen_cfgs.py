#!/usr/bin/env python3
"""Generate the differential-test cfg suite (tests/cfg/t_*.cfg).

Every darknet layer type and the main options of each are exercised by at least
one cfg. Networks are tiny (<= 64x64, batch 2) so a full CPU+GPU fwd/train run
takes seconds. Run:  python gen_cfgs.py   (writes next to this file)
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def net(w=32, h=32, c=3, batch=2, extra=""):
    return (f"[net]\nbatch={batch}\nsubdivisions=1\nwidth={w}\nheight={h}\nchannels={c}\n"
            f"momentum=0.9\ndecay=0.0005\nlearning_rate=0.001\nburn_in=0\nmax_batches=100\n"
            f"policy=constant\n{extra}\n")


def conv(f, size=3, stride=1, bn=1, act="leaky", **kw):
    s = f"[convolutional]\nbatch_normalize={bn}\nfilters={f}\nsize={size}\nstride={stride}\npad=1\nactivation={act}\n"
    return s + "".join(f"{k}={v}\n" for k, v in kw.items()) + "\n"


def sec(name, **kw):
    return f"[{name}]\n" + "".join(f"{k}={v}\n" for k, v in kw.items()) + "\n"


def cls_head(classes=10):
    # global average pool + 1x1 conv + softmax: classification loss
    return sec("avgpool") + conv(classes, size=1, bn=0, act="linear") + sec("softmax", groups=1)


YOLO_ANCH = "10,13, 16,30, 33,23, 30,61, 62,45, 59,119"


def yolo(mask, classes=4, **kw):
    base = dict(mask=mask, anchors=YOLO_ANCH, classes=classes, num=6, jitter=".3",
                ignore_thresh=".7", truth_thresh=1, random=0)
    base.update(kw)
    return sec("yolo", **base)


CFGS = {}

# ---- activations: every ACTIVATION value through conv (fwd+grad) ----
ACTS = ["logistic", "relu", "relu6", "relie", "linear", "ramp", "tanh", "plse", "revleaky", "leaky",
        "elu", "loggy", "stair", "hardtan", "lhtan", "selu", "gelu", "swish", "mish", "hard_mish",
        "normalize_channels", "normalize_channels_softmax", "normalize_channels_softmax_maxval"]
CFGS["t_activations"] = net(16, 16) + conv(8, act="leaky") + "".join(
    conv(8, act=a, bn=(i % 2)) for i, a in enumerate(ACTS)) + cls_head()
CFGS["t_activation_layer"] = net(16, 16) + conv(8, act="linear") + "".join(
    sec("activation", activation=a) for a in ["leaky", "mish", "swish", "logistic", "relu", "tanh"]) + cls_head()

# ---- convolution variants ----
CFGS["t_conv_variants"] = net(32, 32) + (
    conv(8, size=3)
    + conv(16, size=3, groups=2)
    + conv(16, size=3, dilation=2)
    + conv(16, size=5, stride=2)
    + conv(16, size=3, stride_x=2, stride_y=1)
    + conv(16, size=1, bn=0, act="linear")
    + conv(32, size=3, groups=16, act="swish")          # depthwise-like
    + conv(16, size=3, antialiasing=1, stride=2)
    + conv(16, size=3)
    + conv(16, size=3, share_index=-1)  # shares weights with the previous (same shape) conv
    + conv(16, size=3, coordconv=1)
    + conv(16, size=3, flipped=1, bn=0)
) + cls_head()
CFGS["t_conv_xnor"] = net(32, 32) + conv(16) + conv(32, xnor=1, bin_output=0) + conv(32, binary=1) + cls_head()
# bit-packed XNOR inference path (calculate_binary_weights -> align_bit_weights; GPU needs c >= 32), mode fwdbin
CFGS["t_conv_xnor_bit"] = net(32, 32) + conv(32) + conv(64, xnor=1) + conv(64, xnor=1) + cls_head()
CFGS["t_conv_rotate"] = net(32, 32) + conv(16) + conv(16, rotate=1) + conv(16, sway=1) + conv(16, stretch=1) \
    + conv(16, stretch_sway=1) + cls_head()

# ---- pooling ----
CFGS["t_pool"] = net(32, 32) + conv(8) + (
    sec("maxpool", size=2, stride=2)
    + sec("maxpool", size=3, stride=1)
    + sec("maxpool", size=2, stride_x=2, stride_y=1)
    + sec("maxpool", size=3, stride=2, padding=1)
    + sec("maxpool", size=2, stride=1, antialiasing=1)
    + sec("maxpool", maxpool_depth=1, out_channels=4)
    + conv(8)
    + sec("maxpool", size=2, stride=1, maxpool_zero_nonmax=1)
    + sec("local_avgpool", size=2, stride=2)
) + cls_head()

# ---- routing / merging / resampling ----
CFGS["t_route_shortcut"] = net(32, 32) + (
    conv(16)                                    # 0
    + conv(16)                                  # 1
    + sec("route", layers="-1", groups=2, group_id=1)  # 2: half channels
    + conv(16)                                  # 3
    + sec("route", layers="-1,-3")              # 4: 16+8
    + conv(16)                                  # 5
    + sec("shortcut", **{"from": "-5"}, activation="linear")                                # 6
    + sec("shortcut", **{"from": "-2"}, weights_type="per_feature", weights_normalization="relu", activation="linear")  # 7
    + sec("shortcut", **{"from": "-3"}, weights_type="per_channel", weights_normalization="relu", activation="swish")
    + sec("shortcut", **{"from": "-4, -6"}, weights_type="per_channel", weights_normalization="softmax", activation="linear")
    + conv(32)
    + sec("shortcut", **{"from": "-2"}, activation="leaky")   # 16 -> 32 channels
) + cls_head()
CFGS["t_resample"] = net(32, 32) + (
    conv(8)
    + sec("upsample", stride=2)
    + conv(8)
    + sec("upsample", stride=-2)        # downsample
    + sec("reorg3d", stride=2)
    + sec("reorg3d", stride=2, reverse=1)
    + sec("reorg", stride=2)
    + conv(16)
    + sec("upsample", stride=2, scale=0.5)
) + cls_head()
CFGS["t_attention"] = net(32, 32) + (
    conv(16)                                    # 0
    + conv(16)                                  # 1
    + sec("avgpool")                            # 2
    + conv(16, size=1, bn=0, act="logistic")    # 3
    + sec("scale_channels", **{"from": "-3"})   # 4
    + conv(1, size=1, bn=0, act="logistic")     # 5: 1-channel spatial map
    + sec("scale_channels", **{"from": "-2"}, scale_wh=1)   # 6
    + conv(16, size=1, bn=0, act="logistic")    # 7
    + sec("sam", **{"from": "-2"})              # 8
) + cls_head()
CFGS["t_empty"] = net(32, 32) + conv(16) + sec("empty") + conv(16) + sec("silence") + cls_head()
CFGS["t_implicit"] = net(32, 32) + conv(16) + sec("implicit", filters=16, mean=1, std=0.02) \
    + sec("scale_channels", **{"from": "-2"}) + conv(16) + cls_head()

# ---- normalisation / misc ----
CFGS["t_norm_misc"] = net(32, 32) + (
    sec("crop", crop_height=28, crop_width=28, flip=0, angle=0, saturation=1, exposure=1)
    + conv(8, bn=0)
    + sec("batchnorm")
    + sec("normalization", alpha=".0001", beta=".75", kappa=1, size=5)
    + sec("maxpool", size=2, stride=2)
    + sec("local", filters=4, size=3, stride=1, pad=1, activation="leaky")
) + cls_head()

# ---- heads / losses ----
CFGS["t_yolo_losses"] = net(64, 64) + (
    conv(16)                                    # 0
    + sec("maxpool", size=2, stride=2)          # 1
    + conv(32)                                  # 2
    + conv(3 * 9, size=1, bn=0, act="linear")   # 3
    + yolo("0,1,2", iou_loss="mse")             # 4
    + sec("route", layers="2")
    + conv(3 * 9, size=1, bn=0, act="linear")
    + yolo("3,4,5", iou_loss="giou", iou_normalizer=0.07, scale_x_y=1.05, iou_thresh=0.213)
    + sec("route", layers="2")
    + conv(3 * 9, size=1, bn=0, act="linear")
    + yolo("0,1,2", iou_loss="diou", label_smooth_eps=0.1, objectness_smooth=1, max_delta=5)
    + sec("route", layers="2")
    + conv(3 * 9, size=1, bn=0, act="linear")
    + yolo("3,4,5", iou_loss="ciou", focal_loss=1, cls_normalizer=1.0, obj_normalizer=1.0)
    + sec("route", layers="2")
    + conv(3 * 9, size=1, bn=0, act="logistic")
    + yolo("0,1,2", iou_loss="ciou", new_coords=1, scale_x_y=2.0, iou_thresh=0.2, counters_per_class="1,2,3,4")
)
CFGS["t_gaussian_yolo"] = net(64, 64) + conv(16) + sec("maxpool", size=2, stride=2) + conv(32) \
    + conv(3 * (8 + 1 + 4), size=1, bn=0, act="linear") \
    + sec("Gaussian_yolo", mask="0,1,2", anchors=YOLO_ANCH, classes=4, num=6, jitter=".3",
          ignore_thresh=".5", truth_thresh=1, iou_thresh=0.213, uc_normalizer=1.0, iou_loss="giou",
          iou_normalizer=0.5, beta_nms=0.6, random=0)
CFGS["t_region"] = net(64, 64) + conv(16) + sec("maxpool", size=2, stride=2) + conv(32) \
    + conv(5 * (5 + 4), size=1, bn=0, act="linear") \
    + sec("region", anchors="0.57,0.68, 1.87,2.06, 3.33,5.47, 7.88,3.52, 9.77,9.16", bias_match=1,
          classes=4, coords=4, num=5, softmax=1, jitter=".3", rescore=1, object_scale=5,
          noobject_scale=1, class_scale=1, coord_scale=1, absolute=1, thresh=".6", random=0)
CFGS["t_detection"] = net(64, 64) + conv(16) + sec("maxpool", size=2, stride=2) + conv(16, stride=2) \
    + sec("connected", output=4 * 4 * (2 * 5 + 4), activation="linear") \
    + sec("detection", classes=4, coords=4, rescore=1, side=4, num=2, softmax=0, sqrt=1, jitter=".2",
          object_scale=1, noobject_scale=".5", class_scale=1, coord_scale=5)
CFGS["t_connected_cost"] = net(16, 16) + conv(8) + sec("connected", output=32, activation="leaky", batch_normalize=1) \
    + sec("connected", output=16, activation="logistic") + sec("connected", output=10, activation="linear") \
    + sec("softmax", groups=1, temperature=2) + sec("cost", type="sse")
for t in ["sse", "masked", "smooth", "L1"]:
    CFGS[f"t_cost_{t}"] = net(16, 16) + conv(8) + sec("connected", output=10, activation="logistic") \
        + sec("cost", type=t)

# ---- recurrent ----
REC_NET = dict(batch=4, extra="time_steps=2\n")
CFGS["t_rnn"] = net(8, 8, **REC_NET) + conv(4, size=1) + sec("rnn", output=16, hidden=16, activation="leaky", batch_normalize=1) \
    + sec("connected", output=10, activation="linear") + sec("softmax")
CFGS["t_gru"] = net(8, 8, **REC_NET) + conv(4, size=1) + sec("gru", output=16, batch_normalize=0) \
    + sec("connected", output=10, activation="linear") + sec("softmax")
CFGS["t_lstm"] = net(8, 8, **REC_NET) + conv(4, size=1) + sec("lstm", output=16, batch_normalize=0) \
    + sec("connected", output=10, activation="linear") + sec("softmax")
CFGS["t_crnn"] = net(16, 16, **REC_NET) + sec("crnn", size=3, stride=1, pad=1, output=8, hidden=8,
                                              activation="leaky", batch_normalize=1) + cls_head()
CFGS["t_conv_lstm"] = net(16, 16, **REC_NET) + sec("conv_lstm", size=3, stride=1, pad=1, output=8,
                                                   activation="leaky", batch_normalize=1, peephole=1) \
    + sec("conv_lstm", size=3, stride=1, pad=1, output=8, activation="leaky") + cls_head()
CFGS["t_gpuonly_conv_lstm_bottleneck"] = net(16, 16, **REC_NET) + conv(8) \
    + sec("conv_lstm", size=3, stride=1, pad=1, output=8, activation="leaky", bottleneck=1) + cls_head()

# ---- optimizer / net options ----
CFGS["t_opt_adam"] = net(32, 32, extra="adam=1\nB1=0.9\nB2=0.999\neps=0.000001\n") + conv(8) + conv(16) + cls_head()
CFGS["t_opt_lossscale"] = net(32, 32, extra="loss_scale=128\n") + conv(8) + conv(16) + cls_head()

# ---- dropout (uses rand(): reference dumps are platform specific) ----
CFGS["t_platform_dropout"] = net(32, 32) + conv(8) + sec("dropout", probability=0.3) + conv(16) \
    + sec("dropout", probability=0.2, dropblock=1, dropblock_size_abs=3) + cls_head()

# ---- isolated single-feature cfgs: conv -> <feature> -> head (no error cascade) ----
ISO = {}
for a_ in ACTS:
    ISO[f"act_{a_}"] = conv(8, act="linear", bn=0) + conv(8, act=a_, bn=0)
ISO.update({
    "conv_groups": conv(8) + conv(16, groups=2),
    "conv_dilation": conv(8) + conv(16, dilation=2),
    "conv_k5s2": conv(8) + conv(16, size=5, stride=2),
    "conv_stridexy": conv(8) + conv(16, stride_x=2, stride_y=1),
    "conv_depthwise": conv(16) + conv(16, groups=16),
    "conv_antialias": conv(8) + conv(16, antialiasing=1, stride=2),
    "conv_coordconv": conv(8) + conv(16, coordconv=1),
    "conv_flipped": conv(8) + conv(16, flipped=1, bn=0),
    "conv_share": conv(8) + conv(8) + conv(8, share_index=-1),
    "max_2s2": conv(8) + sec("maxpool", size=2, stride=2),
    "max_3s1": conv(8) + sec("maxpool", size=3, stride=1),
    "max_2s1": conv(8) + sec("maxpool", size=2, stride=1),
    "max_3s2p1": conv(8) + sec("maxpool", size=3, stride=2, padding=1),
    "max_5s1": conv(8) + sec("maxpool", size=5, stride=1),
    "max_stridexy": conv(8) + sec("maxpool", size=2, stride_x=2, stride_y=1),
    "max_antialias": conv(8) + sec("maxpool", size=2, stride=1, antialiasing=1),
    "max_depth": conv(8) + sec("maxpool", maxpool_depth=1, out_channels=4),
    "max_zero_nonmax": conv(8) + sec("maxpool", size=2, stride=1, maxpool_zero_nonmax=1),
    "local_avgpool": conv(8) + sec("local_avgpool", size=2, stride=2),
    "sc_plain": conv(8) + conv(8) + sec("shortcut", **{"from": "-2"}, activation="linear"),
    "sc_feat_relu": conv(8) + conv(8) + sec("shortcut", **{"from": "-2"}, weights_type="per_feature", weights_normalization="relu", activation="linear"),
    "sc_feat_softmax": conv(8) + conv(8) + sec("shortcut", **{"from": "-2"}, weights_type="per_feature", weights_normalization="softmax", activation="linear"),
    "sc_chan_relu": conv(8) + conv(8) + sec("shortcut", **{"from": "-2"}, weights_type="per_channel", weights_normalization="relu", activation="linear"),
    "sc_chan_softmax": conv(8) + conv(8) + sec("shortcut", **{"from": "-2"}, weights_type="per_channel", weights_normalization="softmax", activation="linear"),
    "sc_multi": conv(8) + conv(8) + conv(8) + sec("shortcut", **{"from": "-2,-3"}, activation="linear"),
    "sc_chdiff": conv(8) + conv(16) + sec("shortcut", **{"from": "-2"}, activation="linear"),
    "route_groups": conv(16) + sec("route", layers="-1", groups=2, group_id=1),
    "upsample2": conv(8) + sec("upsample", stride=2),
    "downsample2": conv(8) + sec("upsample", stride=-2),
    "reorg3d": conv(8) + sec("reorg3d", stride=2),
    "reorg3d_rev": conv(8) + sec("reorg3d", stride=2, reverse=1),
    "reorg_old": conv(8) + sec("reorg", stride=2),
    "scale_channels": conv(8) + sec("avgpool") + conv(8, size=1, bn=0, act="logistic") + sec("scale_channels", **{"from": "-3"}),
    "scale_wh": conv(8) + conv(1, size=1, bn=0, act="logistic") + sec("scale_channels", **{"from": "-2"}, scale_wh=1),
    "sam": conv(8) + conv(8, size=1, bn=0, act="logistic") + sec("sam", **{"from": "-2"}),
    "batchnorm_layer": conv(8, bn=0) + sec("batchnorm"),
    "lrn": conv(8, bn=0) + sec("normalization", alpha=".0001", beta=".75", kappa=1, size=5),
})
for k_, body in ISO.items():
    CFGS[f"t_iso_{k_}"] = net(16, 16) + body + cls_head()
    # same feature without batch-norm, to separate BN-training differences from the feature itself
    if "batchnorm" not in k_:
        CFGS[f"t_isonb_{k_}"] = (net(16, 16) + body + cls_head()).replace("batch_normalize=1", "batch_normalize=0")
CFGS["t_iso_region"] = CFGS["t_region"]
CFGS["t_iso_yolo_newcoords"] = net(64, 64) + conv(16) + conv(3 * 9, size=1, bn=0, act="logistic") \
    + yolo("0,1,2", iou_loss="ciou", new_coords=1, scale_x_y=2.0)
CFGS["t_iso_yolo_plain"] = net(64, 64) + conv(16) + conv(3 * 9, size=1, bn=0, act="linear") + yolo("0,1,2")
CFGS["t_iso_yolo_scalexy"] = net(64, 64) + conv(16) + conv(3 * 9, size=1, bn=0, act="linear") + yolo("0,1,2", scale_x_y=1.05)

# ---- regression tests for upstream bugs fixed in this fork (skipped for baseline builds) ----
CFGS["t_fix_shortcut_nonorm"] = net(32, 32) + conv(16) + conv(16) \
    + sec("shortcut", **{"from": "-2"}, weights_type="per_feature", activation="linear") \
    + sec("shortcut", **{"from": "-3"}, weights_type="per_channel", activation="linear") + cls_head()   # weights_type without weights_normalization
CFGS["t_fix_rnn_noconv"] = net(8, 8, **REC_NET) + sec("rnn", output=16, hidden=16, activation="leaky") \
    + sec("connected", output=10, activation="linear") + sec("softmax")                                # network without convolutional layers

# expected status per build kind; anything not listed must pass everywhere
MANIFEST = {
    "new_only": ["t_fix_shortcut_nonorm", "t_fix_rnn_noconv"],
    "gpu_only": [],   # conv_lstm bottleneck also runs on the CPU; the t_gpuonly_ cfg name is kept for stable references
    # keys: "<cfg>" (all modes) or "<cfg>.<mode>"
    "xfail": {
        "baseline_cpu": {
            "t_conv_xnor": "binarize_weights() size = nweights (CPU OOB)",
            "t_lstm.train": "lstm l.delta never allocated (CPU train NULL deref)",
            "t_conv_lstm.train": "conv_lstm l.delta never allocated (CPU train NULL deref)",
            "t_empty": "[empty]/[silence] alias prev output -> double free in free_network",
        },
        "baseline_gpu": {
            "t_empty": "[empty]/[silence] alias prev output -> double free in free_network",
        },
    },
    "platform_specific": ["t_platform_dropout", "t_norm_misc"],   # use rand(): compare only on the same OS/libc
}

if __name__ == "__main__":
    for name, text in CFGS.items():
        (HERE / f"{name}.cfg").write_text(f"# generated by gen_cfgs.py - do not edit\n{text}")
    import json
    (HERE / "manifest.json").write_text(json.dumps(MANIFEST, indent=1))
    print(f"wrote {len(CFGS)} cfgs + manifest.json to {HERE}")
