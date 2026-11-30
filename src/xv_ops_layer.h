#ifndef XV_OPS_LAYER_H
#define XV_OPS_LAYER_H
#include "darknet.h"
#include "list.h"
#include <stdio.h>
#ifdef __cplusplus
extern "C" {
#endif

/* general tensor operations of the converted families, one layer type XV_OP (src/xv_ops_layer.c):
   [xv_matmul]  out (M x N) = alpha * op(A) @ op(B); A / B = the CHW buffer of a layer as a row-major matrix
                (default rows = C, cols = H * W; a_rows / b_rows reshape), trans_a / trans_b. out: M channels x N
                positions (the H x W of shape_from= when it has N positions, else 1 x N)
   [xv_softmax] axis=channel (per position) or spatial (per channel); clamp=V clamps the input to +-V first
   [xv_reduce]  op=mean|max over the positions -> C x 1 x 1
   [xv_norm]    type=layer (over the channels of each position) | rms | group (groups=G over C/G x H x W), eps;
                no affine (the converters write it as a 1x1 depthwise conv after)
   [xv_moe]     router= (E logits, any H x W: mean over the positions), experts=l1,l2,...: clamp, softmax, top-k,
                renormalise; threshold=T drops the experts after the first whose weight is below T, renormalise again
                (YOLO-Master ES_MOE sparse inference); out = sum_e w_e * expert_e */
/* DETR operations:
   [xv_const]    c=, h=, w=: a constant tensor read from the weights file (anchors, masks, position embeddings)
   [xv_pad]      left / right / top / bottom zero padding (from=)
   [xv_eltwise]  op=sigmoid | inv_sigmoid (clip to [0, 1], log(max(x, eps) / max(1 - x, eps))) | exp | clamp (min, max)
                 | add | sub | mul (a=, b= of the same size; b with 1 position or 1 channel broadcasts)
   [xv_flatcat]  layers=: the maps (same C) flattened and concatenated along the positions -> C x 1 x sum(H W)
   [xv_topk]     from= scores (C x N): the k positions with the highest max over C -> 1 x 1 x k indices (as floats)
   [xv_gather]   from= (C x N), idx= ([xv_topk]) -> C x 1 x k
   [xv_msda]     multi-scale deformable attention: value= (heads x hd channels x L = the [xv_flatcat] of levels=),
                 offsets= (heads x P x 2 x Q), attn= (heads x P logits x Q; softmax over all P of a head), ref= (4 x Q
                 cx cy w h in [0, 1], or ref_dims=2), points= per level (P = their sum); location = ref.xy +
                 offset / n_points(level) x ref.wh x offset_scale (ref_dims 4) or ref + offset / (W_l, H_l) (2);
                 method=bilinear (grid_sample, zeros, align_corners=False) | discrete (nearest, RT-DETRv2 dsp)
   [xv_detr]     logits= (nc x Q), boxes= (4 x Q, cx cy w h in [0, 1] of the network input), topk=K: the detection
                 output (sigmoid scores; K highest (query, class) pairs, no NMS)
   [xv_ctopk]    from=, groups=G, k=K: per position, the K largest values of each of the G channel groups (descending)
                 -> G x K channels (D-FINE LQE); [xv_softmax axis=channel groups=G]: softmax within each group */
enum { XV_K_MATMUL = 1, XV_K_SOFTMAX, XV_K_REDUCE, XV_K_NORM, XV_K_MOE, XV_K_CONST, XV_K_PAD, XV_K_ELTWISE, XV_K_FLATCAT,
       XV_K_TOPK, XV_K_GATHER, XV_K_MSDA, XV_K_DETR, XV_K_CTOPK, XV_K_RESIZE, XV_K_SLICE };
enum { XV_E_SIGMOID = 1, XV_E_INV_SIGMOID, XV_E_EXP, XV_E_CLAMP, XV_E_ADD, XV_E_SUB, XV_E_MUL, XV_E_SIN };
/* [xv_slice] from=, start=, w=, h=: positions [start, start + w*h) of the (flattened) source map as a w x h map
   (ViT tokens: drop the class / register tokens, back to the patch grid) */
/* [xv_resize] from=, w=, h= (or like= a layer): bilinear, align_corners=False, no antialias (F.interpolate) ;
   [xv_eltwise op=sin] (cos x = sin(x + pi / 2): a bias in front) */
#define XV_OP_MAXSRC 33   /* sources per op: up to 32 MoE experts + the router */

typedef struct xv_op {
    int kind;
    int src[XV_OP_MAXSRC], nsrc;
    int a_rows, b_rows, ta, tb, M, N, K, shape_from; float alpha;     /* matmul (a_rows / b_rows 0 = C) */
    int axis; float clamp;                                            /* softmax: 0 channel, 1 spatial */
    int op;                                                           /* reduce: 0 mean, 1 max */
    int norm, groups; float eps;                                      /* norm: 0 layer, 1 rms, 2 group */
    int topk; float threshold;                                        /* moe: src[0] router, src[1..] experts */
    float *w, *w_gpu;                                                 /* moe weights per image (batch x E) */
    int pad[4];                                                       /* pad: left, right, top, bottom */
    int eop; float emin, emax;                                        /* eltwise op, clamp range / inv_sigmoid eps */
    int k;                                                            /* topk / gather / detr: k */
    int heads, nlev, npts[8], lev_h[8], lev_w[8], ref_dims, discrete; float off_scale;   /* msda */
    float *idx_host;                                                  /* topk: indices on the host (batch x k) */
} xv_op;

layer parse_xv_op(list *options, const char *type, int batch, int index, network *net);
void resize_xv_op_layer(layer *l, network *net);
void forward_xv_op_layer(const layer l, network_state state);
void xv_op_load_weights(layer *l, FILE *fp);
int xv_detr_num_detections(layer l, float thresh, int batch);
int xv_detr_get_detections(layer l, int w, int h, int netw, int neth, float thresh, int relative, detection *dets, int letter, int batch);
int xv_op_is_detr(const layer *l);
#ifdef GPU
void forward_xv_op_layer_gpu(const layer l, network_state state);
#endif

#ifdef __cplusplus
}
#endif
#endif
