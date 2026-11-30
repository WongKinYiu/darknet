#include "xv_trt.h"
#include <stdlib.h>
#include <stdarg.h>
#include <pthread.h>
#include "darknet.h"
#include "network.h"
#include "yolov7_optim.h"
#include "yolov7_test.h"
#include "xv_preproc.h"
#include "ddp.h"
#include "region_layer.h"
#include "cost_layer.h"
#include "utils.h"
#include "parser.h"
#include "box.h"
#include "demo.h"
#include "option_list.h"

#ifndef __COMPAR_FN_T
#define __COMPAR_FN_T
typedef int (*__compar_fn_t)(const void*, const void*);
#ifdef __USE_GNU
typedef __compar_fn_t comparison_fn_t;
#endif
#endif

#include "http_stream.h"

static int coco_ids[] = { 1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90 };

#ifdef OPENCV
static v7test_result v7_epoch_test(char *cfgfile, char *weightfile, char *valid_list, int bs, int ib, float nms, int gpu, int verbose);
#endif

/* per-epoch test log <backup>/<base>_results.txt; on resume the best fitness of the epochs done is restored */
static double v7_results_best(const char *path, int upto_epoch, int *best_epoch)
{
    FILE *f = fopen(path, "r");
    double best = 0;
    char line[1024];
    *best_epoch = 0;
    if (!f) return best;
    while (fgets(line, sizeof(line), f)) {
        int ep = 0, tot = 0;
        double v[8];
        if (line[0] == '#') continue;
        if (sscanf(line, "%d/%d %lf %lf %lf %lf %lf %lf %lf", &ep, &tot, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6]) != 9) continue;
        if (ep <= upto_epoch && v[6] > best) { best = v[6]; *best_epoch = ep; }
    }
    fclose(f);
    return best;
}

void train_detector(char *datacfg, char *cfgfile, char *weightfile, int *gpus, int ngpus, int clear, int dont_show, int calc_map, float thresh, float iou_thresh, int mjpeg_port, int show_imgs, int benchmark_layers, char* chart_path, int mAP_epochs)
{
    list *options = read_data_cfg(datacfg);
    char *train_images = option_find_str(options, "train", "data/train.txt");
    char *valid_images = option_find_str(options, "valid", train_images);
    char *backup_directory = option_find_str(options, "backup", "/backup/");


    network net_map;
    if (calc_map) {
        FILE* valid_file = fopen(valid_images, "r");
        if (!valid_file) {
            printf("\n Error: There is no %s file for mAP calculation!\n Don't use -map flag.\n Or set valid=%s in your %s file. \n", valid_images, train_images, datacfg);
            error("Error!", DARKNET_LOC);
        }
        else fclose(valid_file);

        cuda_set_device(gpus[0]);
        printf(" Prepare additional network for mAP calculation...\n");
        net_map = parse_network_cfg_custom(cfgfile, 1, 1);
        net_map.benchmark_layers = benchmark_layers;
        const int net_classes = net_map.layers[net_map.n - 1].classes;

        int k;  // free memory unnecessary arrays
        for (k = 0; k < net_map.n - 1; ++k) free_layer_custom(net_map.layers[k], 1);

        char *name_list = option_find_str(options, "names", "data/names.list");
        int names_size = 0;
        char **names = get_labels_custom(name_list, &names_size);
        if (net_classes != names_size) {
            printf("\n Error: in the file %s number of names %d that isn't equal to classes=%d in the file %s \n",
                name_list, names_size, net_classes, cfgfile);
        }
        free_ptrs((void**)names, net_map.layers[net_map.n - 1].classes);
    }

    srand(time(0));
    char *base = basecfg(cfgfile);
    printf("%s\n", base);
    float avg_loss = -1;
    float avg_contrastive_acc = 0;
    (void)avg_contrastive_acc;   /* used only in some build configurations */
    network* nets = (network*)xcalloc(ngpus, sizeof(network));

    srand(time(0));
    int seed = rand();
    int k;
    for (k = 0; k < ngpus; ++k) {
        srand(seed);
#ifdef GPU
        cuda_set_device(gpus[k]);
#endif
        nets[k] = parse_network_cfg(cfgfile);
        nets[k].benchmark_layers = benchmark_layers;
        if (weightfile) {
            load_weights(&nets[k], weightfile);
        }
        if (clear) {
            *nets[k].seen = 0;
            *nets[k].cur_iteration = 0;
        }
        if (!nets[k].v7opt.enable) nets[k].learning_rate *= ngpus;   /* DDP keeps the official lr */
    }
    srand(time(0));
    network net = nets[0];

    const int actual_batch_size = net.batch * net.subdivisions;
    if (actual_batch_size == 1) {
        error("Error: You set incorrect value batch=1 for Training! You should set batch=64 subdivision=64", DARKNET_LOC);
    }
    else if (actual_batch_size < 8) {
        printf("\n Warning: You set batch=%d lower than 64! It is recommended to set batch=64 subdivision=64 \n", actual_batch_size);
    }

    int save_after_iterations = option_find_int(options, "saveweights", (net.max_batches < 10000) ? 1000 : 10000 );  // configure when to write weights. Very useful for smaller datasets!
	int save_last_weights_after = option_find_int(options, "savelast", 100);
    printf("Weights are saved after: %d iterations. Last weights (*_last.weight) are stored every %d iterations. \n", save_after_iterations, save_last_weights_after );


    int imgs = net.batch * net.subdivisions * ngpus;
    printf("Learning Rate: %g, Momentum: %g, Decay: %g\n", net.learning_rate, net.momentum, net.decay);
    data train, buffer;

    layer l = net.layers[net.n - 1];
    for (k = 0; k < net.n; ++k) {
        layer lk = net.layers[k];
        if (lk.type == YOLO || lk.type == YOLO_AF || lk.type == GAUSSIAN_YOLO || lk.type == REGION) {
            l = lk;
            printf(" Detection layer: %d - type = %d \n", k, l.type);
        }
    }

    int classes = l.classes;

    list *plist = get_paths(train_images);
    int train_images_num = plist->size;
    char **paths = (char **)list_to_array(plist);

    const int init_w = net.w;
    const int init_h = net.h;
    const int init_b = net.batch;
    int iter_save, iter_save_last, iter_map;
    iter_save = get_current_iteration(net);
    iter_save_last = get_current_iteration(net);
    iter_map = get_current_iteration(net);
    float mean_average_precision = -1;
    float best_map = mean_average_precision;

    load_args args = { 0 };
    args.w = net.w;
    args.h = net.h;
    args.c = net.c;
    args.paths = paths;
    args.n = imgs;
    args.m = plist->size;
    args.classes = classes;
    args.flip = net.flip;
    args.jitter = l.jitter;
    args.resize = l.resize;
    args.num_boxes = l.max_boxes;
    args.truth_size = l.truth_size;
    net.num_boxes = args.num_boxes;
    net.train_images_num = train_images_num;
    int v7_iters_per_epoch = 0;
    int v7_test_on = 0, v7_best_epoch = 0;   /* per-epoch test (official train.py: test.test on the EMA every epoch) */
    double v7_best_fitness = 0;   /* train.py: best_fitness = 0.0, best.pt when fi > best_fitness */
    char v7_results[512];
    if (net.v7opt.enable) {   /* official YOLOv7 optimiser, schedule in epochs */
#ifdef GPU
        if (ngpus > 1) {      /* DDP: each GPU a part of the batch, gradients summed, optional SyncBN */
            for (k = 0; k < ngpus; ++k) nets[k].train_images_num = train_images_num;
            dn_ddp_init(nets, ngpus, gpus);
            for (k = 0; k < ngpus; ++k) {
                cuda_set_device(gpus[k]);
                if (nets[k].sync_bn) dn_ddp_alloc_syncbn(&nets[k]);
            }
            cuda_set_device(gpus[0]);
            net.ddp = nets[0].ddp;
        }
#endif
        const int nb = v7opt_minibatches_per_epoch(&net);
        v7_iters_per_epoch = nb;   /* nb counts iterations of batch x subdivisions x GPUs images */
        net.max_batches = v7_iters_per_epoch * net.v7opt.epochs;
        v7_test_on = net.v7opt.test_every > 0;
#ifndef OPENCV
        if (v7_test_on) { printf(" v7_test: needs an OpenCV build (rect letterbox), per-epoch test off\n"); v7_test_on = 0; }
#endif
        snprintf(v7_results, sizeof(v7_results), "%s/%s_results.txt", backup_directory, base);
        if (v7_test_on) {
            const int done = (int)(get_current_iteration(net) / v7_iters_per_epoch);
            if (done > 0) {
                v7_best_fitness = v7_results_best(v7_results, done, &v7_best_epoch);
                printf(" v7_test: resume after epoch %d, best fitness %.5f (epoch %d) from %s\n", done, v7_best_fitness, v7_best_epoch, v7_results);
            } else {
                FILE *rf = fopen(v7_results, "w");
                if (!rf) file_error(v7_results);
                fprintf(rf, "# epoch/epochs lr avg_loss P R mAP@.5 mAP@.5:.95 fitness best_fitness best_epoch test_seconds"
                            " (EMA, official train.py test: rect, conf 0.001, NMS IoU %g, max_det 300)\n", net.v7opt.test_nms);
                fclose(rf);
            }
        }
#ifdef GPU
        for (k = 1; k < ngpus; ++k) {
            cuda_set_device(gpus[k]);
            nets[k].max_batches = net.max_batches;
            v7opt_init(&nets[k], weightfile);
        }
        if (ngpus > 1) cuda_set_device(gpus[0]);
#endif
        v7opt_init(&net, weightfile);
        nets[0] = net;
        printf(" v7_optimizer: %d iterations (%d images each%s) per epoch, max_batches = %d%s\n", v7_iters_per_epoch, imgs,
            ngpus > 1 ? " over all GPUs" : "", net.max_batches, (ngpus > 1 && net.sync_bn) ? ", SyncBN" : "");
    }
    args.d = &buffer;
    args.type = DETECTION_DATA;
    args.threads = 64;    // 16 or 64

    args.angle = net.angle;
    args.gaussian_noise = net.gaussian_noise;
    args.blur = net.blur;
    args.mixup = net.mixup;
    args.exposure = net.exposure;
    args.saturation = net.saturation;
    args.hue = net.hue;
    args.letter_box = net.letter_box;
    args.mosaic_bound = net.mosaic_bound;
    args.contrastive = net.contrastive;
    args.contrastive_jit_flip = net.contrastive_jit_flip;
    args.contrastive_color = net.contrastive_color;
    if (dont_show && show_imgs) show_imgs = 2;
    args.show_imgs = show_imgs;
    const int v7_threads = net.v7aug.workers > 0 ? net.v7aug.workers : 32;

#ifdef OPENCV
    //int num_threads = get_num_threads();
    //if(num_threads > 2) args.threads = get_num_threads() - 2;
    args.threads = 6 * ngpus;   // 3 for - Amazon EC2 Tesla V100: p3.2xlarge (8 logical cores) - p3.16xlarge
    //args.threads = 12 * ngpus;    // Ryzen 7 2700X (16 logical cores)
    mat_cv* img = NULL;
    float max_img_loss = net.max_chart_loss;
    int number_of_lines = 100;
    int img_size = 1000;
    char windows_name[100];
    sprintf(windows_name, "chart_%s.png", base);
    img = draw_train_chart(windows_name, max_img_loss, net.max_batches, number_of_lines, img_size, dont_show, chart_path);
#endif    //OPENCV
    if (net.contrastive && args.threads > net.batch/2) args.threads = net.batch / 2;
    if (net.track) {
        args.track = net.track;
        args.augment_speed = net.augment_speed;
        if (net.sequential_subdivisions) args.threads = net.sequential_subdivisions * ngpus;
        else args.threads = net.subdivisions * ngpus;
        args.mini_batch = net.batch / net.time_steps;
        printf("\n Tracking! batch = %d, subdiv = %d, time_steps = %d, mini_batch = %d \n", net.batch, net.subdivisions, net.time_steps, args.mini_batch);
    }
    //printf(" imgs = %d \n", imgs);
    if (net.v7aug.enable) {   /* official YOLOv7 augmentation pipeline */
        args.type = YOLOV7_DATA;
        args.v7 = &net.v7aug;
        args.threads = v7_threads * ngpus;
        if (args.threads > imgs) args.threads = imgs;
        printf(" yolov7_aug (%s%s%s): mosaic %g (mosaic9 %g) mixup %g paste_in %g copy_paste %g translate %g scale %g hsv %g/%g/%g fliplr %g, %d loader threads\n",
            net.v7aug.v9 ? "yolov9 style" : "yolov7 style", net.v7aug.albumentations ? ", albumentations" : "", net.v7aug.close_mosaic ? ", close_mosaic" : "",
            net.v7aug.mosaic, net.v7aug.mosaic9, net.v7aug.mixup, net.v7aug.paste_in, net.v7aug.copy_paste, net.v7aug.translate,
            net.v7aug.scale, net.v7aug.hsv_h, net.v7aug.hsv_s, net.v7aug.hsv_v, net.v7aug.fliplr, args.threads);
    }

    /* close_mosaic=N (YOLOv9 --close-mosaic): mosaic off for the batches of epochs >= epochs - N; a load_data()
       started when the network has done `done` iterations serves iteration done + ahead (1 = the first load, 2 = the
       prefetch issued before training the current batch) */
#define V7_CLOSE_MOSAIC(ahead) do { \
        if (net.v7aug.enable && net.v7aug.close_mosaic > 0 && v7_iters_per_epoch > 0) { \
            const int it_ = (int)get_current_iteration(net) + (ahead); \
            const int closed_ = (it_ - 1) / v7_iters_per_epoch >= net.v7opt.epochs - net.v7aug.close_mosaic; \
            if (closed_ && !args.v7->mosaic_closed) printf(" close_mosaic: mosaic off from iteration %d (epoch %d)\n", it_, (it_ - 1) / v7_iters_per_epoch + 1); \
            ((v7aug_params *)args.v7)->mosaic_closed = closed_; \
        } } while (0)
    V7_CLOSE_MOSAIC(1);
    pthread_t load_thread = load_data(args);

    int count = 0;
    double time_remaining, avg_time = -1, alpha_time = 0.01;

    //while(i*imgs < N*120){
    while (get_current_iteration(net) < net.max_batches) {
        if (l.random && count++ % 10 == 0) {
            float rand_coef = 1.4;
            if (l.random != 1.0) rand_coef = l.random;
            printf("Resizing, random_coef = %.2f \n", rand_coef);
            float random_val = rand_scale(rand_coef);    // *x or /x
            int dim_w = roundl(random_val*init_w / net.resize_step + 1) * net.resize_step;
            int dim_h = roundl(random_val*init_h / net.resize_step + 1) * net.resize_step;
            if (random_val < 1 && (dim_w > init_w || dim_h > init_h)) dim_w = init_w, dim_h = init_h;

            int max_dim_w = roundl(rand_coef*init_w / net.resize_step + 1) * net.resize_step;
            int max_dim_h = roundl(rand_coef*init_h / net.resize_step + 1) * net.resize_step;

            // at the beginning (check if enough memory) and at the end (calc rolling mean/variance)
            if (avg_loss < 0 || get_current_iteration(net) > net.max_batches - 100) {
                dim_w = max_dim_w;
                dim_h = max_dim_h;
            }

            if (dim_w < net.resize_step) dim_w = net.resize_step;
            if (dim_h < net.resize_step) dim_h = net.resize_step;
            int dim_b = (init_b * max_dim_w * max_dim_h) / (dim_w * dim_h);
            int new_dim_b = (int)(dim_b * 0.8);
            if (new_dim_b > init_b) dim_b = new_dim_b;

            args.w = dim_w;
            args.h = dim_h;

            int k;
            if (net.dynamic_minibatch) {
                for (k = 0; k < ngpus; ++k) {
                    (*nets[k].seen) = init_b * net.subdivisions * get_current_iteration(net); // remove this line, when you will save to weights-file both: seen & cur_iteration
                    nets[k].batch = dim_b;
                    int j;
                    for (j = 0; j < nets[k].n; ++j)
                        nets[k].layers[j].batch = dim_b;
                }
                net.batch = dim_b;
                imgs = net.batch * net.subdivisions * ngpus;
                args.n = imgs;
                printf("\n %d x %d  (batch = %d) \n", dim_w, dim_h, net.batch);
            }
            else
                printf("\n %d x %d \n", dim_w, dim_h);

            pthread_join(load_thread, 0);
            train = buffer;
            free_data(train);
            load_thread = load_data(args);

            for (k = 0; k < ngpus; ++k) {
                resize_network(nets + k, dim_w, dim_h);
            }
            net = nets[0];
        }
        double time = what_time_is_it_now();
        pthread_join(load_thread, 0);
        train = buffer;
        if (net.track) {
            net.sequential_subdivisions = get_current_seq_subdivisions(net);
            args.threads = net.sequential_subdivisions * ngpus;
            printf(" sequential_subdivisions = %d, sequence = %d \n", net.sequential_subdivisions, get_sequence_value(net));
        }
        V7_CLOSE_MOSAIC(2);
        load_thread = load_data(args);
        //wait_key_cv(500);

        /*
        int k;
        for(k = 0; k < l.max_boxes; ++k){
        box b = float_to_box(train.y.vals[10] + 1 + k*5);
        if(!b.x) break;
        printf("loaded: %f %f %f %f\n", b.x, b.y, b.w, b.h);
        }
        image im = float_to_image(448, 448, 3, train.X.vals[10]);
        int k;
        for(k = 0; k < l.max_boxes; ++k){
        box b = float_to_box(train.y.vals[10] + 1 + k*5);
        printf("%d %d %d %d\n", truth.x, truth.y, truth.w, truth.h);
        draw_bbox(im, b, 8, 1,0,0);
        }
        save_image(im, "truth11");
        */

        const double load_time = (what_time_is_it_now() - time);
#ifdef GPU
        if (get_current_iteration(net) % 20 == 0) dn_prof_report(20);   /* DARKNET_PROF=1 */
#endif
        printf("Loaded: %lf seconds", load_time);
        if (load_time > 0.1 && avg_loss > 0) printf(" - performance bottleneck on CPU or Disk HDD/SSD");
        printf("\n");

        time = what_time_is_it_now();
        float loss = 0;
#ifdef GPU
        if (ngpus == 1) {
            int wait_key = (dont_show) ? 0 : 1;
            loss = train_network_waitkey(net, train, wait_key);
        }
        else {
            loss = net.v7opt.enable ? train_networks_ddp(nets, ngpus, train) : train_networks(nets, ngpus, train, 4);
        }
#else
        loss = train_network(net, train);
#endif
        if (avg_loss < 0 || avg_loss != avg_loss) avg_loss = loss;    // if(-inf or nan)
        avg_loss = avg_loss*.9 + loss*.1;

        const int iteration = get_current_iteration(net);
        //i = get_current_batch(net);

        int calc_map_for_each = mAP_epochs * train_images_num / (net.batch * net.subdivisions);  // calculate mAP every mAP_epochs
        calc_map_for_each = fmax(calc_map_for_each, 100);
        int next_map_calc = iter_map + calc_map_for_each;
        next_map_calc = fmax(next_map_calc, net.burn_in);
        //next_map_calc = fmax(next_map_calc, 400);
        if (calc_map) {
            printf("\n (next mAP calculation at %d iterations) ", next_map_calc);
            if (mean_average_precision > 0) printf("\n Last accuracy mAP@%0.2f = %2.2f %%, best = %2.2f %% ", iou_thresh, mean_average_precision * 100, best_map * 100);
        }

        printf("\033[H\033[J");
        if (mean_average_precision > 0.0) {
            printf("%d/%d: loss=%0.1f map=%0.2f best=%0.2f hours left=%0.1f\007", iteration, net.max_batches, loss, mean_average_precision, best_map, avg_time);
        }
        else {
            printf("%d/%d: loss=%0.1f hours left=%0.1f\007", iteration, net.max_batches, loss, avg_time);
        }

        if (net.cudnn_half) {
            if (iteration < net.burn_in * 3) fprintf(stderr, "\n Tensor Cores are disabled until the first %d iterations are reached.\n", 3 * net.burn_in);
            else fprintf(stderr, "\n Tensor Cores are used.\n");
            fflush(stderr);
        }
        printf("\n %d: %f, %f avg loss, %f rate, %lf seconds, %d images, %f hours left\n", iteration, loss, avg_loss, get_current_rate(net), (what_time_is_it_now() - time), iteration*imgs, avg_time);
        fflush(stdout);

        int draw_precision = 0;
        (void)draw_precision;   /* -Wunused */
        if (calc_map && (iteration >= next_map_calc || iteration == net.max_batches)) {
            if (l.random) {
                printf("Resizing to initial size: %d x %d ", init_w, init_h);
                args.w = init_w;
                args.h = init_h;
                int k;
                if (net.dynamic_minibatch) {
                    for (k = 0; k < ngpus; ++k) {
                        for (k = 0; k < ngpus; ++k) {
                            nets[k].batch = init_b;
                            int j;
                            for (j = 0; j < nets[k].n; ++j)
                                nets[k].layers[j].batch = init_b;
                        }
                    }
                    net.batch = init_b;
                    imgs = init_b * net.subdivisions * ngpus;
                    args.n = imgs;
                    printf("\n %d x %d  (batch = %d) \n", init_w, init_h, init_b);
                }
                pthread_join(load_thread, 0);
                free_data(train);
                train = buffer;
                load_thread = load_data(args);
                for (k = 0; k < ngpus; ++k) {
                    resize_network(nets + k, init_w, init_h);
                }
                net = nets[0];
            }

            copy_weights_net(net, &net_map);

            // combine Training and Validation networks
            //network net_combined = combine_train_valid_networks(net, net_map);

            iter_map = iteration;
            mean_average_precision = validate_detector_map(datacfg, cfgfile, weightfile, thresh, iou_thresh, 0, net.letter_box, &net_map);// &net_combined);
            printf("\n mean_average_precision (mAP@%0.2f) = %f \n", iou_thresh, mean_average_precision);
            if (mean_average_precision >= best_map) {
                best_map = mean_average_precision;
                printf("New best mAP!\n");
                char buff[256];
                sprintf(buff, "%s/%s_best.weights", backup_directory, base);
                save_weights(net, buff);
            }

            draw_precision = 1;
        }
        time_remaining = ((net.max_batches - iteration) / ngpus)*(what_time_is_it_now() - time + load_time) / 60 / 60;
        // set initial value, even if resume training from 10000 iteration
        if (avg_time < 0) avg_time = time_remaining;
        else avg_time = alpha_time * time_remaining + (1 -  alpha_time) * avg_time;
#ifdef OPENCV
        if (net.contrastive) {
            float cur_con_acc = -1;
            for (k = 0; k < net.n; ++k)
                if (net.layers[k].type == CONTRASTIVE) cur_con_acc = *net.layers[k].loss;
            if (cur_con_acc >= 0) avg_contrastive_acc = avg_contrastive_acc*0.99 + cur_con_acc * 0.01;
            printf("  avg_contrastive_acc = %f \n", avg_contrastive_acc);
        }
        draw_train_loss(windows_name, img, img_size, avg_loss, max_img_loss, iteration, net.max_batches, mean_average_precision, draw_precision, "mAP%", avg_contrastive_acc / 100, dont_show, mjpeg_port, avg_time);
#endif    // OPENCV

        if ( (iteration >= (iter_save + save_after_iterations) || iteration % save_after_iterations == 0) )
        {
            iter_save = iteration;
#ifdef GPU
            if (ngpus != 1 && !net.v7opt.enable) sync_nets(nets, ngpus, 0);
#endif
            char buff[256];
            sprintf(buff, "%s/%s_%d.weights", backup_directory, base, iteration);
            save_weights(net, buff);
        }

        if ( (save_after_iterations > save_last_weights_after) && (iteration >= (iter_save_last + save_last_weights_after) || (iteration % save_last_weights_after == 0 && iteration > 1))) {
            iter_save_last = iteration;
#ifdef GPU
            if (ngpus != 1 && !net.v7opt.enable) sync_nets(nets, ngpus, 0);
#endif
            char buff[256];
            snprintf(buff, sizeof(buff), "%s/%s_last.weights", backup_directory, base);
            save_weights(net, buff);
            if (net.v7opt.enable) {   /* optimiser state for -resume and the EMA model */
                v7opt_save_state(&net, buff);
                snprintf(buff, sizeof(buff), "%s/%s_ema_last.weights", backup_directory, base);
                v7opt_save_ema_weights(&net, buff);
            }

            if (net.ema_alpha && is_ema_initialized(net)) {
                sprintf(buff, "%s/%s_ema.weights", backup_directory, base);
                save_weights_upto(net, buff, net.n, 1);
                printf(" EMA weights are saved to the file: %s \n", buff);
            }
        }
        if (net.v7opt.enable && v7_iters_per_epoch > 0 && iteration % v7_iters_per_epoch == 0) {   /* epoch end */
            const int ep = iteration / v7_iters_per_epoch;
            char buff[256], st[256];
            v7opt_status(&net, st, sizeof(st));
            printf("\n v7_optimizer: end of epoch %d: %s\n", ep, st);
            snprintf(buff, sizeof(buff), "%s/%s_last.weights", backup_directory, base);
            save_weights(net, buff);
            v7opt_save_state(&net, buff);
            snprintf(buff, sizeof(buff), "%s/%s_ema_last.weights", backup_directory, base);
            v7opt_save_ema_weights(&net, buff);
            if (net.v7opt.save_every > 0 && ep % net.v7opt.save_every == 0) {
                snprintf(buff, sizeof(buff), "%s/%s_ema_ep%03d.weights", backup_directory, base, ep);
                v7opt_save_ema_weights(&net, buff);
            }
#ifdef OPENCV
            if (v7_test_on && (ep % net.v7opt.test_every == 0 || ep == net.v7opt.epochs)) {
                /* official: fitness = 0.1 mAP@.5 + 0.9 mAP@.5:.95 of the EMA; best.pt when it improves (best_NNN.pt from
                   epoch index 200 on); darknet: <base>_best.weights (EMA), <base>_best.txt, <base>_best_epNNN.weights */
                const double tt = what_time_is_it_now();
                const int tb = net.v7opt.test_batch > 0 ? net.v7opt.test_batch : 2 * net.batch * net.subdivisions;
                snprintf(buff, sizeof(buff), "%s/%s_ema_last.weights", backup_directory, base);
                const v7test_result r = v7_epoch_test(cfgfile, buff, valid_images, tb, net.v7opt.test_infer_batch, net.v7opt.test_nms, gpus[0], 0);
#ifdef GPU
                cuda_set_device(gpus[0]);
#endif
                const int is_best = r.fitness > v7_best_fitness;
                if (is_best) { v7_best_fitness = r.fitness; v7_best_epoch = ep; }
                FILE *rf = fopen(v7_results, "a");
                if (rf) {
                    fprintf(rf, "%d/%d %.6g %.6g %.5f %.5f %.5f %.5f %.5f %.5f %d %.1f\n", ep, net.v7opt.epochs, get_current_rate(net), avg_loss,
                            r.p, r.r, r.map50, r.map, r.fitness, v7_best_fitness, v7_best_epoch, what_time_is_it_now() - tt);
                    fclose(rf);
                }
                printf("\n v7_test: epoch %d/%d: %d images, %d labels, P %.4f R %.4f mAP@.5 %.4f mAP@.5:.95 %.4f, fitness %.5f%s (best %.5f, epoch %d), %.1f s\n",
                       ep, net.v7opt.epochs, r.images, r.labels, r.p, r.r, r.map50, r.map, r.fitness, is_best ? " NEW BEST" : "",
                       v7_best_fitness, v7_best_epoch, what_time_is_it_now() - tt);
                if (is_best) {
                    snprintf(buff, sizeof(buff), "%s/%s_best.weights", backup_directory, base);
                    v7opt_save_ema_weights(&net, buff);
                    if (ep - 1 >= 200) {   /* official epoch index (0-based) >= 200 */
                        snprintf(buff, sizeof(buff), "%s/%s_best_ep%03d.weights", backup_directory, base, ep);
                        v7opt_save_ema_weights(&net, buff);
                    }
                    snprintf(buff, sizeof(buff), "%s/%s_best.txt", backup_directory, base);
                    FILE *bf = fopen(buff, "w");
                    if (bf) {
                        fprintf(bf, "epoch %d/%d\niteration %d\nP %.5f\nR %.5f\nmAP@.5 %.5f\nmAP@.5:.95 %.5f\nfitness %.5f\nweights %s/%s_best.weights (EMA)\n",
                                ep, net.v7opt.epochs, iteration, r.p, r.r, r.map50, r.map, r.fitness, backup_directory, base);
                        fclose(bf);
                    }
                }
            }
#endif
        }
        free_data(train);
    }
#ifdef GPU
    if (ngpus != 1 && !net.v7opt.enable) sync_nets(nets, ngpus, 0);
#endif
    char buff[256];
    sprintf(buff, "%s/%s_final.weights", backup_directory, base);
    save_weights(net, buff);
    if (net.v7opt.enable) {
        v7opt_save_state(&net, buff);
        snprintf(buff, sizeof(buff), "%s/%s_ema_final.weights", backup_directory, base);
        v7opt_save_ema_weights(&net, buff);
    }
    printf("If you want to train from the beginning, then use flag in the end of training command: -clear \n");

#ifdef OPENCV
    release_mat(&img);
    destroy_all_windows_cv();
#endif

    // free memory
    pthread_join(load_thread, 0);
    free_data(buffer);

    free_load_threads(&args);

    free(base);
    free(paths);
    free_list_contents(plist);
    free_list(plist);

    free_list_contents_kvp(options);
    free_list(options);

    for (k = 0; k < ngpus; ++k) free_network(nets[k]);
    free(nets);
    //free_network(net);

    if (calc_map) {
        net_map.n = 0;
        free_network(net_map);
    }
}


static inline int get_coco_image_id(char *filename)
{
    char *p = strrchr(filename, '/');
    char *c = strrchr(filename, '_');
    if (c) p = c;
    return atoi(p + 1);
}

/* `detector valid` options for the official YOLOv7 protocol (-nms 0.65 -greedy_nms -max_det 300) */
static float g_valid_nms = .6f;
static int g_valid_greedy_nms = 0;
static int g_valid_max_det = 0;
static int g_valid_rect = 0;      /* -rect <batch>: official rectangular inference (batch shapes of <batch> images) */
static char *g_valid_trt = 0;         /* detector valid -trt <engine> */
static float g_valid_thresh = .001f;   /* detector valid -thresh (the score threshold of the COCO json; default 0.001) */

typedef struct { int i, j; float p; } dn_cand;
static int dn_cand_desc(const void *a, const void *b)
{
    const float pa = ((const dn_cand *)a)->p, pb = ((const dn_cand *)b)->p;
    return (pa < pb) - (pa > pb);
}

typedef struct { char *s; size_t n, cap; } dn_sbuf;   /* growable text buffer (per-image output, threads) */
static void dn_sbuf_printf(dn_sbuf *b, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    char tmp[512];
    const int k = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (k < 0) return;
    if (b->n + (size_t)k + 1 > b->cap) {
        b->cap = (b->n + (size_t)k + 1) * 2;
        b->s = (char *)xrealloc(b->s, b->cap);
    }
    if ((size_t)k < sizeof(tmp)) memcpy(b->s + b->n, tmp, (size_t)k + 1);
    else { va_start(ap, fmt); vsnprintf(b->s + b->n, (size_t)k + 1, fmt, ap); va_end(ap); }
    b->n += (size_t)k;
}

static void dn_max_det_trim(detection *dets, int num_boxes, int classes)
{
    int i, j;
    if (g_valid_max_det > 0) {   /* keep only the max_det highest-scoring (box, class) pairs, as the official NMS */
        int n = 0, k;
        dn_cand *c;
        for (i = 0; i < num_boxes; ++i) for (j = 0; j < classes; ++j) if (dets[i].prob[j] > 0) ++n;
        if (n > g_valid_max_det) {
            c = (dn_cand *)xcalloc(n, sizeof(dn_cand));
            k = 0;
            for (i = 0; i < num_boxes; ++i) for (j = 0; j < classes; ++j) if (dets[i].prob[j] > 0) { c[k].i = i; c[k].j = j; c[k].p = dets[i].prob[j]; ++k; }
            qsort(c, n, sizeof(dn_cand), dn_cand_desc);
            for (k = g_valid_max_det; k < n; ++k) dets[c[k].i].prob[c[k].j] = 0;
            free(c);
        }
    }
}

static int g_xv_class_map = 0;   /* [net] xv_class_map=1 - the class index is the COCO category id */
static void format_cocos(dn_sbuf *sb, char *image_path, detection *dets, int num_boxes, int classes, int w, int h)
{
    int i, j;
    dn_max_det_trim(dets, num_boxes, classes);
    //int image_id = get_coco_image_id(image_path);
    char *p = basecfg(image_path);
    int image_id = atoi(p);
    for (i = 0; i < num_boxes; ++i) {
        float xmin = dets[i].bbox.x - dets[i].bbox.w / 2.;
        float xmax = dets[i].bbox.x + dets[i].bbox.w / 2.;
        float ymin = dets[i].bbox.y - dets[i].bbox.h / 2.;
        float ymax = dets[i].bbox.y + dets[i].bbox.h / 2.;

        if (xmin < 0) xmin = 0;
        if (ymin < 0) ymin = 0;
        if (xmax > w) xmax = w;
        if (ymax > h) ymax = h;

        float bx = xmin;
        float by = ymin;
        float bw = xmax - xmin;
        float bh = ymax - ymin;

        for (j = 0; j < classes; ++j) {
            if (dets[i].prob[j] > 0) {
                dn_sbuf_printf(sb, "{\"image_id\":%d, \"category_id\":%d, \"bbox\":[%f, %f, %f, %f], \"score\":%f},\n", image_id, g_xv_class_map ? j : coco_ids[j], bx, by, bw, bh, dets[i].prob[j]);
            }
        }
    }
    free(p);
}

static void print_cocos(FILE *fp, char *image_path, detection *dets, int num_boxes, int classes, int w, int h)
{
    dn_sbuf sb = { 0 };
    format_cocos(&sb, image_path, dets, num_boxes, classes, w, h);
    if (sb.n) fwrite(sb.s, 1, sb.n, fp);
    free(sb.s);
}

void print_detector_detections(FILE **fps, char *id, detection *dets, int total, int classes, int w, int h)
{
    int i, j;
    for (i = 0; i < total; ++i) {
        float xmin = dets[i].bbox.x - dets[i].bbox.w / 2. + 1;
        float xmax = dets[i].bbox.x + dets[i].bbox.w / 2. + 1;
        float ymin = dets[i].bbox.y - dets[i].bbox.h / 2. + 1;
        float ymax = dets[i].bbox.y + dets[i].bbox.h / 2. + 1;

        if (xmin < 1) xmin = 1;
        if (ymin < 1) ymin = 1;
        if (xmax > w) xmax = w;
        if (ymax > h) ymax = h;

        for (j = 0; j < classes; ++j) {
            if (dets[i].prob[j]) fprintf(fps[j], "%s %f %f %f %f %f\n", id, dets[i].prob[j],
                xmin, ymin, xmax, ymax);
        }
    }
}

void print_imagenet_detections(FILE *fp, int id, detection *dets, int total, int classes, int w, int h)
{
    int i, j;
    for (i = 0; i < total; ++i) {
        float xmin = dets[i].bbox.x - dets[i].bbox.w / 2.;
        float xmax = dets[i].bbox.x + dets[i].bbox.w / 2.;
        float ymin = dets[i].bbox.y - dets[i].bbox.h / 2.;
        float ymax = dets[i].bbox.y + dets[i].bbox.h / 2.;

        if (xmin < 0) xmin = 0;
        if (ymin < 0) ymin = 0;
        if (xmax > w) xmax = w;
        if (ymax > h) ymax = h;

        for (j = 0; j < classes; ++j) {
            int myclass = j;
            if (dets[i].prob[myclass] > 0) fprintf(fp, "%d %d %f %f %f %f %f\n", id, j + 1, dets[i].prob[myclass],
                xmin, ymin, xmax, ymax);
        }
    }
}

static void print_kitti_detections(FILE **fps, char *id, detection *dets, int total, int classes, int w, int h, char *outfile, char *prefix)
{
    char *kitti_ids[] = { "car", "pedestrian", "cyclist" };
    FILE *fpd = 0;
    char buffd[1024];
    snprintf(buffd, 1024, "%s/%s/data/%s.txt", prefix, outfile, id);

    fpd = fopen(buffd, "w");
    if (!fpd) file_error(buffd);
    int i, j;
    for (i = 0; i < total; ++i)
    {
        float xmin = dets[i].bbox.x - dets[i].bbox.w / 2.;
        float xmax = dets[i].bbox.x + dets[i].bbox.w / 2.;
        float ymin = dets[i].bbox.y - dets[i].bbox.h / 2.;
        float ymax = dets[i].bbox.y + dets[i].bbox.h / 2.;

        if (xmin < 0) xmin = 0;
        if (ymin < 0) ymin = 0;
        if (xmax > w) xmax = w;
        if (ymax > h) ymax = h;

        for (j = 0; j < classes; ++j)
        {
            //if (dets[i].prob[j]) fprintf(fpd, "%s 0 0 0 %f %f %f %f -1 -1 -1 -1 0 0 0 %f\n", kitti_ids[j], xmin, ymin, xmax, ymax, dets[i].prob[j]);
            if (dets[i].prob[j]) fprintf(fpd, "%s -1 -1 -10 %f %f %f %f -1 -1 -1 -1000 -1000 -1000 -10 %f\n", kitti_ids[j], xmin, ymin, xmax, ymax, dets[i].prob[j]);
        }
    }
    fclose(fpd);
}

static void eliminate_bdd(char *buf, char *a)
{
    int n = 0;
    int i, k;
    for (i = 0; buf[i] != '\0'; i++)
    {
        if (buf[i] == a[n])
        {
            k = i;
            while (buf[i] == a[n])
            {
                if (a[++n] == '\0')
                {
                    for (; buf[k + n] != '\0'; k++)
                    {
                        buf[k] = buf[k + n];
                    }
                    buf[k] = '\0';
                    break;
                }
                i++;
            }
            n = 0; i--;
        }
    }
}

static void get_bdd_image_id(char *filename)
{
    char *p = strrchr(filename, '/');
    eliminate_bdd(p, ".jpg");
    eliminate_bdd(p, "/");
    strcpy(filename, p);
}

static void print_bdd_detections(FILE *fp, char *image_path, detection *dets, int num_boxes, int classes, int w, int h)
{
    char *bdd_ids[] = { "bike" , "bus" , "car" , "motor" ,"person", "rider", "traffic light", "traffic sign", "train", "truck" };
    get_bdd_image_id(image_path);
    int i, j;

    for (i = 0; i < num_boxes; ++i)
    {
        float xmin = dets[i].bbox.x - dets[i].bbox.w / 2.;
        float xmax = dets[i].bbox.x + dets[i].bbox.w / 2.;
        float ymin = dets[i].bbox.y - dets[i].bbox.h / 2.;
        float ymax = dets[i].bbox.y + dets[i].bbox.h / 2.;

        if (xmin < 0) xmin = 0;
        if (ymin < 0) ymin = 0;
        if (xmax > w) xmax = w;
        if (ymax > h) ymax = h;

        float bx1 = xmin;
        float by1 = ymin;
        float bx2 = xmax;
        float by2 = ymax;

        for (j = 0; j < classes; ++j)
        {
            if (dets[i].prob[j])
            {
                fprintf(fp, "\t{\n\t\t\"name\":\"%s\",\n\t\t\"category\":\"%s\",\n\t\t\"bbox\":[%f, %f, %f, %f],\n\t\t\"score\":%f\n\t},\n", image_path, bdd_ids[j], bx1, by1, bx2, by2, dets[i].prob[j]);
            }
        }
    }
}

#ifdef OPENCV
typedef struct { int idx; float ar; } dn_rect_item;
static int dn_rect_cmp(const void *a, const void *b)
{
    const dn_rect_item *x = (const dn_rect_item *)a, *y = (const dn_rect_item *)b;
    if (x->ar != y->ar) return x->ar < y->ar ? -1 : 1;
    return x->idx - y->idx;
}
static int dn_str_cmp(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

#ifndef DN_VALID_PIPELINE_DEFAULT
#define DN_VALID_PIPELINE_DEFAULT 1   /* byte-identical output */
#endif
/* rect-validation post-processing (NMS, scale_coords, JSON text) of decoded detections, optionally on a worker
   thread (DARKNET_VALID_PIPELINE): two double-buffered sets of per-batch arrays, FIFO jobs (set, [i0, i1)) */
typedef struct {
    char **paths; int classes; float nms; layer *l; int vt;
    v7test_ctx *sink;   /* per-epoch test - detections go to the metric instead of the JSON text */
    float *gain[2], *gainx[2], *padw[2], *padh[2]; int *w0[2], *h0[2], *pidx[2], *nbox[2]; dn_sbuf *txt[2]; detection **dets[2];
    double t_boxes, t_nms, t_fmt;
    pthread_t th; pthread_mutex_t mu; pthread_cond_t cv; int running, stop;
    int (*q)[3]; int qcap, qh, qt; int sub[2], done[2];
} dn_rect_post;

/* official non_max_suppression() for the per-epoch test: (box, class) pairs with score > 0, the max_nms highest
   kept (official max_nms = 30000), greedy per-class NMS, the max_det highest survivors. Same result as do_nms_sort() +
   dn_max_det_trim() (each class sees its candidates in the same order: score descending, then detection index), but the
   pairs are visited once in global score order and compared only with the kept boxes of their class, stopping at
   max_det kept: O(n log n + n * max_det) instead of O(sum k_c^2), which matters for the many low-score boxes of an
   early-epoch model. */
typedef struct { float p; int i, j; } dn_pair;
static int dn_pair_cmp(const void *pa, const void *pb)
{
    const dn_pair *a = (const dn_pair *)pa, *b = (const dn_pair *)pb;
    if (a->p != b->p) return a->p < b->p ? 1 : -1;
    if (a->i != b->i) return a->i - b->i;
    return a->j - b->j;
}
static float dn_kth_largest(float *v, size_t n, size_t k)   /* quickselect: the k-th largest (1-based) value */
{
    size_t lo = 0, hi = n - 1, want = k - 1;
    while (lo < hi) {
        const float pv = v[lo + (hi - lo) / 2];
        size_t i = lo, j = hi;
        while (i <= j) {
            while (v[i] > pv) ++i;
            while (v[j] < pv) --j;
            if (i <= j) { const float t = v[i]; v[i] = v[j]; v[j] = t; ++i; if (j == 0) break; --j; }
        }
        if (want <= j) hi = j;
        else if (want >= i) lo = i;
        else return v[want];
    }
    return v[want];
}
static void dn_nms_topk(detection *dets, int nboxes, int classes, float thresh, int max_nms, int max_det)
{
    size_t n = 0, q;
    int i, j;
    for (i = 0; i < nboxes; ++i) if (dets[i].objectness != 0) for (j = 0; j < classes; ++j) if (dets[i].prob[j] > 0) ++n;
    if (!n) return;
    dn_pair *c = (dn_pair *)xcalloc(n, sizeof(dn_pair));
    q = 0;
    for (i = 0; i < nboxes; ++i) if (dets[i].objectness != 0) for (j = 0; j < classes; ++j) if (dets[i].prob[j] > 0) { c[q].p = dets[i].prob[j]; c[q].i = i; c[q].j = j; ++q; }
    if (max_nms > 0 && n > (size_t)max_nms) {   /* keep the max_nms highest (ties: detection / class order) */
        float *v = (float *)xcalloc(n, sizeof(float));
        for (q = 0; q < n; ++q) v[q] = c[q].p;
        const float t = dn_kth_largest(v, n, (size_t)max_nms);
        free(v);
        size_t above = 0, m = 0;
        for (q = 0; q < n; ++q) if (c[q].p > t) ++above;
        size_t eq_left = (size_t)max_nms - above;
        for (q = 0; q < n; ++q) if (c[q].p > t || (c[q].p == t && eq_left > 0 && (eq_left--, 1))) c[m++] = c[q];
        n = m;
    }
    qsort(c, n, sizeof(dn_pair), dn_pair_cmp);
    if (max_det <= 0) max_det = (int)n;
    int *keep = (int *)xcalloc(max_det, sizeof(int)), nk = 0;
    for (q = 0; q < n && nk < max_det; ++q) {
        const box b = dets[c[q].i].bbox;
        int sup = 0, u;
        for (u = 0; u < nk && !sup; ++u) if (c[keep[u]].j == c[q].j && box_iou(dets[c[keep[u]].i].bbox, b) > thresh) sup = 1;
        if (!sup) keep[nk++] = (int)q;
    }
    float *kp = (float *)xcalloc(nk ? nk : 1, sizeof(float));
    for (i = 0; i < nk; ++i) kp[i] = c[keep[i]].p;
    for (i = 0; i < nboxes; ++i) for (j = 0; j < classes; ++j) dets[i].prob[j] = 0;
    for (i = 0; i < nk; ++i) dets[c[keep[i]].i].prob[c[keep[i]].j] = kp[i];
    free(kp); free(keep); free(c);
}

/* NMS-free heads (YOLOv10 / YOLO26 one2one, DETR families): keep the K highest (box, class) pairs over all
   boxes and classes, no NMS. Equal to the ultralytics two-step top-k (the K best anchors by their max score, then the
   K best pairs among them): a pair among the K best overall has fewer than K pairs above it, so its anchor is among
   the K best anchors. Ties: box index, then class. */
static void dn_topk_pairs(detection *dets, int nboxes, int classes, int K)
{
    size_t n = 0, q;
    int i, j;
    for (i = 0; i < nboxes; ++i) for (j = 0; j < classes; ++j) if (dets[i].prob[j] > 0) ++n;
    if (n <= (size_t)K) return;
    dn_pair *c = (dn_pair *)xcalloc(n, sizeof(dn_pair));
    q = 0;
    for (i = 0; i < nboxes; ++i) for (j = 0; j < classes; ++j) if (dets[i].prob[j] > 0) { c[q].p = dets[i].prob[j]; c[q].i = i; c[q].j = j; ++q; }
    qsort(c, n, sizeof(dn_pair), dn_pair_cmp);
    for (q = (size_t)K; q < n; ++q) dets[c[q].i].prob[c[q].j] = 0;
    free(c);
}

static void dn_rect_post_range(dn_rect_post *pp, int set, int i0, int i1)
{
    int i;
    #pragma omp parallel for schedule(dynamic, 1)
    for (i = i0; i < i1; ++i) {
        detection *dets = pp->dets[set][i];
        const int nboxes = pp->nbox[set][i];
        const float g = pp->gain[set][i], gx = pp->gainx[set][i], pw = pp->padw[set][i], ph = pp->padh[set][i];
        int j;
        const double tp1 = pp->vt > 1 ? what_time_is_it_now() : 0;
        if (pp->l->xv_topk > 0) {
            dn_topk_pairs(dets, nboxes, pp->l->classes, pp->l->xv_topk);   /* NMS-free head */
        } else if (pp->nms && pp->sink && (pp->l->nms_kind == DEFAULT_NMS || g_valid_greedy_nms)) {
            dn_nms_topk(dets, nboxes, pp->l->classes, pp->nms, 30000, g_valid_max_det);   /* official max_nms 30000 */
        } else if (pp->nms) {
            if (pp->l->nms_kind == DEFAULT_NMS || g_valid_greedy_nms) do_nms_sort(dets, nboxes, pp->l->classes, pp->nms);
            else diounms_sort(dets, nboxes, pp->l->classes, pp->nms, pp->l->nms_kind, pp->l->beta_nms);
        }
        const double tp2 = pp->vt > 1 ? what_time_is_it_now() : 0;
        if (gx == g) for (j = 0; j < nboxes; ++j) {   /* scale_coords: (x - pad) / gain (one gain: the YOLOv7 code, bit-identical) */
            dets[j].bbox.x = (dets[j].bbox.x - pw) / g;
            dets[j].bbox.y = (dets[j].bbox.y - ph) / g;
            dets[j].bbox.w /= g;
            dets[j].bbox.h /= g;
        } else for (j = 0; j < nboxes; ++j) {        /* separate x / y gains (YOLOv6, stretch) */
            dets[j].bbox.x = (dets[j].bbox.x - pw) / gx;
            dets[j].bbox.y = (dets[j].bbox.y - ph) / g;
            dets[j].bbox.w /= gx;
            dets[j].bbox.h /= g;
        }
        pp->txt[set][i].n = 0;
        if (pp->sink) {
            dn_max_det_trim(dets, nboxes, pp->classes);
            v7test_add(pp->sink, pp->pidx[set][i], dets, nboxes, pp->classes, pp->w0[set][i], pp->h0[set][i]);
        } else format_cocos(&pp->txt[set][i], pp->paths[pp->pidx[set][i]], dets, nboxes, pp->classes, pp->w0[set][i], pp->h0[set][i]);
        free_detections(dets, nboxes);
        pp->dets[set][i] = NULL;
        if (pp->vt > 1) {   /* DARKNET_VALID_TIME=2: post-processing split (summed over threads) */
            const double tp3 = what_time_is_it_now();
            #pragma omp atomic
            pp->t_nms += tp2 - tp1;
            #pragma omp atomic
            pp->t_fmt += tp3 - tp2;
        }
    }
}

static void *dn_rect_post_worker(void *arg)
{
    dn_rect_post *pp = (dn_rect_post *)arg;
    for (;;) {
        pthread_mutex_lock(&pp->mu);
        while (pp->qh == pp->qt && !pp->stop) pthread_cond_wait(&pp->cv, &pp->mu);
        if (pp->qh == pp->qt && pp->stop) { pthread_mutex_unlock(&pp->mu); break; }
        int job[3] = { pp->q[pp->qh][0], pp->q[pp->qh][1], pp->q[pp->qh][2] };
        pp->qh = (pp->qh + 1) % pp->qcap;
        pthread_mutex_unlock(&pp->mu);
        dn_rect_post_range(pp, job[0], job[1], job[2]);
        pthread_mutex_lock(&pp->mu);
        pp->done[job[0]] += job[2] - job[1];
        pthread_cond_broadcast(&pp->cv);
        pthread_mutex_unlock(&pp->mu);
    }
    return NULL;
}

static void dn_rect_post_start(dn_rect_post *pp, int qcap)
{
    pp->qcap = qcap; pp->q = (int (*)[3])xcalloc(qcap, sizeof(*pp->q));
    pthread_mutex_init(&pp->mu, NULL); pthread_cond_init(&pp->cv, NULL);
    if (pthread_create(&pp->th, NULL, dn_rect_post_worker, pp)) error("rect: cannot start the post-processing thread", DARKNET_LOC);
    pp->running = 1;
}

static void dn_rect_post_submit(dn_rect_post *pp, int set, int i0, int i1)
{
    pthread_mutex_lock(&pp->mu);
    if ((pp->qt + 1) % pp->qcap == pp->qh) error("rect: post-processing queue full", DARKNET_LOC);
    pp->q[pp->qt][0] = set; pp->q[pp->qt][1] = i0; pp->q[pp->qt][2] = i1;
    pp->qt = (pp->qt + 1) % pp->qcap;
    pp->sub[set] += i1 - i0;
    pthread_cond_broadcast(&pp->cv);
    pthread_mutex_unlock(&pp->mu);
}

static void dn_rect_post_wait(dn_rect_post *pp, int set)   /* all submitted jobs of `set` done; resets its counters */
{
    pthread_mutex_lock(&pp->mu);
    while (pp->done[set] < pp->sub[set]) pthread_cond_wait(&pp->cv, &pp->mu);
    pp->done[set] = pp->sub[set] = 0;
    pthread_mutex_unlock(&pp->mu);
}

static void dn_rect_post_stop(dn_rect_post *pp)
{
    if (!pp->running) return;
    pthread_mutex_lock(&pp->mu); pp->stop = 1; pthread_cond_broadcast(&pp->cv); pthread_mutex_unlock(&pp->mu);
    pthread_join(pp->th, NULL);
    pthread_mutex_destroy(&pp->mu); pthread_cond_destroy(&pp->cv);
    free(pp->q);
    pp->running = 0;
}

/* official YOLOv7 test.py rectangular inference (utils/datasets.py, rect=True, pad=0.5):
   files sorted by path, then by aspect ratio h/w; batches of `bs` images share the shape
   ceil([h,w] * img_size / stride + 0.5) * stride with img_size = cfg width and stride = the largest [yolo] stride. */
static void validate_detector_rect(network *net, char **paths, int m, FILE *fp, int classes, float thresh, float nms, layer l, int *map,
                                   int bs, int ib_override, v7test_ctx *sink)
{
    const int img_size = net->w, net_w0 = net->w, net_h0 = net->h;
    int stride = 32, i, k;
    g_xv_class_map = net->xv.class_map;
    for (k = 0; k < net->n; ++k) if ((net->layers[k].type == YOLO || net->layers[k].type == YOLO_AF) && net->layers[k].h > 0) {
        const int s = net->h / net->layers[k].h;
        if (s > stride) stride = s;
    }
    qsort(paths, m, sizeof(char *), dn_str_cmp);
    dn_rect_item *it = (dn_rect_item *)xcalloc(m, sizeof(dn_rect_item));
    #pragma omp parallel for schedule(dynamic, 16)
    for (i = 0; i < m; ++i) {
        int w = 0, h = 0;
        if (!image_wh_cv(paths[i], &w, &h)) { w = h = 1; }
        it[i].idx = i;
        it[i].ar = (float)((double)h / w);
    }
    qsort(it, m, sizeof(dn_rect_item), dn_rect_cmp);
    /* each rect batch (one input shape) is loaded in parallel, inferred as one network batch
       (DARKNET_RECT_INFER_BATCH=k: inference batches of k, 1 = image by image, e.g. for low GPU memory) and post-processed (boxes, NMS, JSON text)
       in parallel; the text is written in the original order. The detections equal the image-by-image loop's
       (same letterbox, decoding and NMS; batched cuDNN convolutions can differ in the last bits). */
    const char *ib_env = getenv("DARKNET_RECT_INFER_BATCH");
    int ib = ib_override > 0 ? (ib_override < bs ? ib_override : bs) : ((ib_env && atoi(ib_env) >= 1 && atoi(ib_env) < bs) ? atoi(ib_env) : bs);   /* any k < bs */
#ifdef XV_TRT
    if (net->xv_trt && ib > xv_trt_max_batch(net)) ib = xv_trt_max_batch(net);   /* the engine's profile */
#endif
    fprintf(stderr, "rect inference: %d images, batch %d (inference batch %d), img_size %d, stride %d\n", m, bs, ib, img_size, stride);
    if (net->batch != ib) {   /* set_batch_network does not reallocate: resize once so every buffer holds the batch */
        set_batch_network(net, ib);
        resize_network(net, net->w, net->h);
    }
    int cur_w = net->w, cur_h = net->h, b0;
    const int vt = getenv("DARKNET_VALID_TIME") ? (atoi(getenv("DARKNET_VALID_TIME")) > 1 ? 2 : 1) : 0;   /* per-stage wall time */
    double t_boxes = 0, t_nms = 0, t_fmt = 0;
    const int rect_fixed = getenv("DARKNET_RECT_FIXED") ? atoi(getenv("DARKNET_RECT_FIXED")) : 0;
    if (rect_fixed > 0 && (rect_fixed % stride || rect_fixed < img_size)) error("DARKNET_RECT_FIXED: a multiple of the stride >= the image size", DARKNET_LOC);
    double t_resize = 0, t_load = 0, t_pred = 0, t_post = 0, t_out = 0, t0 = what_time_is_it_now(), tw = 0;
#define VT(acc) do { if (vt) { const double t_ = what_time_is_it_now(); acc += t_ - tw; tw = t_; } } while (0)
    float *X = NULL;
    size_t xcap = 0;
    int n_resize = 0, kb, set;
    /* DARKNET_VALID_PIPELINE=1 - NMS, scale_coords and JSON text of a chunk run on a worker thread
       while the next chunk / rect batch is loaded and inferred; per-batch arrays are double-buffered and batch k-1 is
       written after batch k's inference, so the file content is the same as without the pipeline. */
    const char *pl_env = getenv("DARKNET_VALID_PIPELINE");
    const int pipeline = pl_env ? atoi(pl_env) : DN_VALID_PIPELINE_DEFAULT;
    dn_rect_post *pp = (dn_rect_post *)xcalloc(1, sizeof(dn_rect_post));
    pp->paths = paths; pp->classes = classes; pp->nms = nms; pp->l = &l; pp->vt = vt; pp->sink = sink;
    for (set = 0; set < 2; ++set) {
        pp->gain[set] = (float *)xcalloc(bs, sizeof(float)); pp->gainx[set] = (float *)xcalloc(bs, sizeof(float)); pp->padw[set] = (float *)xcalloc(bs, sizeof(float));
        pp->padh[set] = (float *)xcalloc(bs, sizeof(float)); pp->w0[set] = (int *)xcalloc(bs, sizeof(int));
        pp->h0[set] = (int *)xcalloc(bs, sizeof(int)); pp->txt[set] = (dn_sbuf *)xcalloc(bs, sizeof(dn_sbuf));
        pp->dets[set] = (detection **)xcalloc(bs, sizeof(detection *)); pp->nbox[set] = (int *)xcalloc(bs, sizeof(int));
        pp->pidx[set] = (int *)xcalloc(bs, sizeof(int));
    }
    if (pipeline) dn_rect_post_start(pp, 2 * bs + 4);
    int prev_n = 0;
    for (b0 = 0, kb = 0; b0 < m; b0 += bs, ++kb) {
        const int b1 = (b0 + bs < m) ? b0 + bs : m, n = b1 - b0;
        set = kb & 1;
        float *gain = pp->gain[set], *gainx = pp->gainx[set], *padw = pp->padw[set], *padh = pp->padh[set];
        int *w0 = pp->w0[set], *h0 = pp->h0[set];
        const float mini = it[b0].ar, maxi = it[b1 - 1].ar;
        double sh = 1, sw = 1;
        if (maxi < 1) sh = maxi;
        else if (mini > 1) sw = 1. / mini;
        int H = (int)ceil(sh * img_size / stride + 0.5) * stride, W = (int)ceil(sw * img_size / stride + 0.5) * stride;
        if (rect_fixed > 0) H = W = rect_fixed;   /* DARKNET_RECT_FIXED=S: every batch S x S (same letterbox content, more padding) */
        if (net->xv.mode == 1 || net->xv.square) { W = net_w0; H = net_h0; }   /* stretch / square letterbox: the cfg size */
        if (vt) tw = what_time_is_it_now();
        if (W != cur_w || H != cur_h) { resize_network(net, W, H); cur_w = W; cur_h = H; ++n_resize; }
        VT(t_resize);
        const size_t per = (size_t)3 * W * H, need = per * (size_t)((n + ib - 1) / ib * ib);
        if (need > xcap) { free(X); X = (float *)xcalloc(need, sizeof(float)); xcap = need; }
        #pragma omp parallel for schedule(dynamic, 1)
        for (i = 0; i < n; ++i) {
            pp->pidx[set][i] = it[b0 + i].idx;
            xv_xform xf;
            image im = xv_load_image(paths[it[b0 + i].idx], &net->xv, img_size, W, H, &xf);   /* [net] xv_* (default: YOLOv7 test.py) */
            gain[i] = xf.gy; gainx[i] = xf.gx; padw[i] = xf.pw; padh[i] = xf.ph; w0[i] = xf.w0; h0[i] = xf.h0;
            if ((size_t)im.w * im.h * im.c != per) error("rect: letterbox size mismatch", DARKNET_LOC);
            memcpy(X + (size_t)i * per, im.data, per * sizeof(float));
            free_image(im);
        }
        if (need > per * n) memset(X + per * n, 0, (need - per * n) * sizeof(float));   /* padding of the last batch */
        VT(t_load);
        int c0;
        for (c0 = 0; c0 < n; c0 += ib) {
            network_predict(*net, X + per * c0);
            VT(t_pred);
            const int c1 = (c0 + ib < n) ? c0 + ib : n;
            #pragma omp parallel for schedule(dynamic, 1)
            for (i = c0; i < c1; ++i) {   /* decode before the next predict overwrites the outputs */
                const double tp0 = vt > 1 ? what_time_is_it_now() : 0;
                pp->nbox[set][i] = 0;
                pp->dets[set][i] = make_network_boxes_batch(net, thresh, &pp->nbox[set][i], i - c0);
                fill_network_boxes_batch(net, W, H, thresh, .5, map, 0, pp->dets[set][i], 0, i - c0);   /* network-input pixels */
                if (vt > 1) {
                    const double tp1 = what_time_is_it_now();
                    #pragma omp atomic
                    pp->t_boxes += tp1 - tp0;
                }
            }
            if (pipeline) dn_rect_post_submit(pp, set, c0, c1);
            else dn_rect_post_range(pp, set, c0, c1);
            VT(t_post);
        }
        if (pipeline) {   /* write batch k-1 (its posts overlapped batch k's load and inference), keep batch k pending */
            if (kb > 0) { dn_rect_post_wait(pp, set ^ 1); for (i = 0; i < prev_n; ++i) if (pp->txt[set ^ 1][i].n) fwrite(pp->txt[set ^ 1][i].s, 1, pp->txt[set ^ 1][i].n, fp); }
            prev_n = n;
        } else {
            for (i = 0; i < n; ++i) if (pp->txt[set][i].n) fwrite(pp->txt[set][i].s, 1, pp->txt[set][i].n, fp);
        }
        VT(t_out);
        if (!sink && b0 / bs % 20 == 0) fprintf(stderr, "%d\n", b0);
    }
    if (pipeline) {
        if (kb > 0) { set = (kb - 1) & 1; dn_rect_post_wait(pp, set); for (i = 0; i < prev_n; ++i) if (pp->txt[set][i].n) fwrite(pp->txt[set][i].s, 1, pp->txt[set][i].n, fp); }
        dn_rect_post_stop(pp);
    }
    VT(t_out);
    t_boxes = pp->t_boxes; t_nms = pp->t_nms; t_fmt = pp->t_fmt;
#undef VT
    if (vt) fprintf(stderr, "valid: %d network resizes, %.2f s\n", n_resize, t_resize);
    if (vt > 1) fprintf(stderr, "valid post-processing per image (ms, thread time): boxes %.3f, nms %.3f, scale+json %.3f\n",
                        1e3 * t_boxes / m, 1e3 * t_nms / m, 1e3 * t_fmt / m);
#ifdef GPU
    dn_layer_prof_report(m);
    dn_prof_report(1);
#endif
    if (vt) fprintf(stderr, "valid time per image (ms): resize %.2f, load %.2f, predict %.2f, boxes+nms+json %.2f, write %.2f; total %.2f (%.1f img/s)\n",
                    1e3 * t_resize / m, 1e3 * t_load / m, 1e3 * t_pred / m, 1e3 * t_post / m, 1e3 * t_out / m,
                    1e3 * (what_time_is_it_now() - t0) / m, m / (what_time_is_it_now() - t0));
    for (set = 0; set < 2; ++set) {
        for (i = 0; i < bs; ++i) free(pp->txt[set][i].s);
        free(pp->txt[set]); free(pp->gain[set]); free(pp->gainx[set]); free(pp->padw[set]); free(pp->padh[set]); free(pp->w0[set]); free(pp->h0[set]);
        free(pp->dets[set]); free(pp->nbox[set]); free(pp->pidx[set]);
    }
    free(pp); free(X);
    free(it);
}

/* official train.py per-epoch test (test.test(model=ema.ema, batch_size * 2, rect, pad 0.5, conf 0.001,
   iou_thres 0.6, multi-label, max_det 300) + ap_per_class): a fresh inference network (batch ib) with the EMA weights,
   the rect path of `detector valid -rect`, detections to the metric (yolov7_test.c). The label set is read once. */
static v7test_ctx *g_v7t_ctx = NULL;
static char **g_v7t_paths = NULL;
static int g_v7t_m = 0;
static int g_v7t_metric = -1;   /* -1: from the cfg ([net] aug_style=yolov9 -> YOLOv9 val.py metrics), 0: YOLOv7, 1: YOLOv9 */
static v7test_result v7_epoch_test(char *cfgfile, char *weightfile, char *valid_list, int bs, int ib, float nms, int gpu, int verbose)
{
    int k;
    if (!g_v7t_ctx) {
        list *pl = get_paths(valid_list);
        g_v7t_m = pl->size;
        g_v7t_paths = (char **)list_to_array(pl);
        free_list(pl);
        qsort(g_v7t_paths, g_v7t_m, sizeof(char *), dn_str_cmp);   /* the order validate_detector_rect uses */
        g_v7t_ctx = v7test_create(g_v7t_paths, g_v7t_m);
    }
    v7test_reset(g_v7t_ctx);
#ifdef GPU
    if (gpu >= 0) cuda_set_device(gpu);
#else
    (void)gpu;
#endif
    if (ib <= 0) {   /* auto: 8 images per forward at 640 x 640, scaled by the input area */
        int w = 0, h = 0;
        cfg_net_size(cfgfile, &w, &h);
        ib = (w > 0 && h > 0) ? (int)(8.0 * 640 * 640 / ((double)w * h)) : 8;
        if (ib < 1) ib = 1;
    }
    network en = parse_network_cfg_custom(cfgfile, ib, 1);
    load_weights(&en, weightfile);
    fuse_conv_batchnorm(en);
    calculate_binary_weights(en);
    layer l = en.layers[en.n - 1];
    for (k = 0; k < en.n; ++k) if ((en.layers[k].type == YOLO || en.layers[k].type == YOLO_AF) && !en.layers[k].yolo_aux) l = en.layers[k];
    const int metric_v9 = g_v7t_metric >= 0 ? g_v7t_metric : en.v7aug.v9;
    v7test_set_v9(g_v7t_ctx, metric_v9);
    const int sv_greedy = g_valid_greedy_nms, sv_maxdet = g_valid_max_det;
    g_valid_greedy_nms = 1; g_valid_max_det = 300;
    if (verbose) fprintf(stderr, "v7test: %d images, batch shapes %d, inference batch %d, NMS IoU %g, %s metrics\n", g_v7t_m, bs, ib, nms,
                         metric_v9 ? "YOLOv9 val.py" : "YOLOv7 test.py");
    validate_detector_rect(&en, g_v7t_paths, g_v7t_m, NULL, l.classes, .001f, nms, l, NULL, bs, ib, g_v7t_ctx);
    g_valid_greedy_nms = sv_greedy; g_valid_max_det = sv_maxdet;
    free_network(en);
    const v7test_result r = v7test_compute(g_v7t_ctx);
    v7test_reset(g_v7t_ctx);
    return r;
}
#endif

void validate_detector(char *datacfg, char *cfgfile, char *weightfile, char *outfile)
{
    int j;
    list *options = read_data_cfg(datacfg);
    char *valid_images = option_find_str(options, "valid", "data/train.list");
    char *name_list = option_find_str(options, "names", "data/names.list");
    char *prefix = option_find_str(options, "results", "results");
    char **names = get_labels(name_list);
    char *mapf = option_find_str(options, "map", 0);
    int *map = 0;
    if (mapf) map = read_map(mapf);

    network net = parse_network_cfg_custom(cfgfile, 1, 1);    // set batch=1
    if (weightfile) {
        load_weights(&net, weightfile);
    }
    //set_batch_network(&net, 1);
    fuse_conv_batchnorm(net);
    calculate_binary_weights(net);
#ifdef XV_TRT
    if (g_valid_trt) xv_trt_load(&net, g_valid_trt);   /* TensorRT engine (darknet trt build) */
#endif
    fprintf(stderr, "Learning Rate: %g, Momentum: %g, Decay: %g\n", net.learning_rate, net.momentum, net.decay);
    srand(time(0));

    list *plist = get_paths(valid_images);
    char **paths = (char **)list_to_array(plist);

    layer l = net.layers[net.n - 1];
    int k;
    for (k = 0; k < net.n; ++k) {
        layer lk = net.layers[k];
        if (lk.type == YOLO || lk.type == YOLO_AF || lk.type == GAUSSIAN_YOLO || lk.type == REGION) {
            l = lk;
            printf(" Detection layer: %d - type = %d \n", k, l.type);
        }
    }
    int classes = l.classes;

    char buff[1024];
    char *type = option_find_str(options, "eval", "voc");
    FILE *fp = 0;
    FILE **fps = 0;
    int coco = 0;
    int imagenet = 0;
    int bdd = 0;
    int kitti = 0;

    if (0 == strcmp(type, "coco")) {
        if (!outfile) outfile = "coco_results";
        snprintf(buff, 1024, "%s/%s.json", prefix, outfile);
        fp = fopen(buff, "w");
        if (!fp) file_error(buff);
        fprintf(fp, "[\n");
        coco = 1;
    }
    else if (0 == strcmp(type, "bdd")) {
        if (!outfile) outfile = "bdd_results";
        snprintf(buff, 1024, "%s/%s.json", prefix, outfile);
        fp = fopen(buff, "w");
        if (!fp) file_error(buff);
        fprintf(fp, "[\n");
        bdd = 1;
    }
    else if (0 == strcmp(type, "kitti")) {
        char buff2[1024];
        if (!outfile) outfile = "kitti_results";
        printf("%s\n", outfile);
        snprintf(buff, 1024, "%s/%s", prefix, outfile);
        int mkd = make_directory(buff, 0777);
        (void)mkd;   /* -Wunused */
        snprintf(buff2, 1024, "%s/%s/data", prefix, outfile);
        int mkd2 = make_directory(buff2, 0777);
        (void)mkd2;   /* -Wunused */
        kitti = 1;
    }
    else if (0 == strcmp(type, "imagenet")) {
        if (!outfile) outfile = "imagenet-detection";
        snprintf(buff, 1024, "%s/%s.txt", prefix, outfile);
        fp = fopen(buff, "w");
        if (!fp) file_error(buff);
        imagenet = 1;
        classes = 200;
    }
    else {
        if (!outfile) outfile = "comp4_det_test_";
        fps = (FILE**) xcalloc(classes, sizeof(FILE *));
        for (j = 0; j < classes; ++j) {
            snprintf(buff, 1024, "%s/%s%s.txt", prefix, outfile, names[j]);
            fps[j] = fopen(buff, "w");
            if (!fps[j]) file_error(buff);
        }
    }


    int m = plist->size;
    int i = 0;
    int t;

    float thresh = g_valid_thresh;   /* -thresh (YOLOv6 eval: 0.03); default 0.001 */
    float nms = g_valid_nms;

    if (g_valid_rect > 0) {
#ifdef OPENCV
        if (!coco) error("-rect supports only eval=coco", DARKNET_LOC);
        time_t rstart = time(0);
        validate_detector_rect(&net, paths, m, fp, classes, thresh, nms, l, map, g_valid_rect, 0, NULL);
#ifdef _WIN32
        fseek(fp, -3, SEEK_CUR);
#else
        fseek(fp, -2, SEEK_CUR);
#endif
        fprintf(fp, "\n]\n");
        fclose(fp);
        fprintf(stderr, "Total Detection Time: %f Seconds\n", (double)time(0) - rstart);
        return;
#else
        error("-rect needs an OpenCV build", DARKNET_LOC);
#endif
    }

    /* DARKNET_VALID_BATCH=k (COCO, the non-rect protocol of the native cfgs): the same resize / letterbox, boxes and
       NMS, inferred in network batches of k (the TensorRT engine's max batch caps k) */
    if (coco && getenv("DARKNET_VALID_BATCH") && atoi(getenv("DARKNET_VALID_BATCH")) >= 1) {
        int ib = atoi(getenv("DARKNET_VALID_BATCH"));
#ifdef XV_TRT
        if (net.xv_trt && ib > xv_trt_max_batch(&net)) ib = xv_trt_max_batch(&net);
#endif
        fprintf(stderr, "valid batch: %d images, inference batch %d\n", m, ib);
        if (net.batch != ib) { set_batch_network(&net, ib); resize_network(&net, net.w, net.h); }
        const size_t per = (size_t)net.c * net.w * net.h;
        float *X = (float *)xcalloc(per * ib, sizeof(float));
        int *w0 = (int *)xcalloc(ib, sizeof(int)), *h0 = (int *)xcalloc(ib, sizeof(int));
        double t_load = 0, t_pred = 0, t_post = 0, t00 = what_time_is_it_now();
        int b0;
        for (b0 = 0; b0 < m; b0 += ib) {
            const int n = (b0 + ib < m) ? ib : m - b0;
            double t1 = what_time_is_it_now();
            int q;
            #pragma omp parallel for schedule(dynamic, 1)
            for (q = 0; q < n; ++q) {
                image im = load_image_color(paths[b0 + q], 0, 0);
                image rs = net.letter_box ? letterbox_image(im, net.w, net.h) : resize_image(im, net.w, net.h);
                w0[q] = im.w; h0[q] = im.h;
                memcpy(X + per * q, rs.data, per * sizeof(float));
                free_image(im); free_image(rs);
            }
            if (n < ib) memset(X + per * n, 0, per * (ib - n) * sizeof(float));
            double t2 = what_time_is_it_now(); t_load += t2 - t1;
            network_predict(net, X);
            double t3 = what_time_is_it_now(); t_pred += t3 - t2;
            for (q = 0; q < n; ++q) {
                int nboxes = 0;
                detection *dets = make_network_boxes_batch(&net, thresh, &nboxes, q);
                fill_network_boxes_batch(&net, w0[q], h0[q], thresh, .5, map, 0, dets, net.letter_box, q);
                if (nms) {
                    if (l.nms_kind == DEFAULT_NMS || g_valid_greedy_nms) do_nms_sort(dets, nboxes, l.classes, nms);
                    else diounms_sort(dets, nboxes, l.classes, nms, l.nms_kind, l.beta_nms);
                }
                print_cocos(fp, paths[b0 + q], dets, nboxes, classes, w0[q], h0[q]);
                free_detections(dets, nboxes);
            }
            t_post += what_time_is_it_now() - t3;
        }
        free(X); free(w0); free(h0);
        fprintf(stderr, "valid time per image (ms): resize 0.00, load %.2f, predict %.2f, boxes+nms+json %.2f, write 0.00; total %.2f (%.1f img/s)\n",
                1e3 * t_load / m, 1e3 * t_pred / m, 1e3 * t_post / m, 1e3 * (what_time_is_it_now() - t00) / m, m / (what_time_is_it_now() - t00));
#ifdef _WIN32
        fseek(fp, -3, SEEK_CUR);
#else
        fseek(fp, -2, SEEK_CUR);
#endif
        fprintf(fp, "\n]\n");
        fclose(fp);
        return;
    }

    int nthreads = 4;
    if (m < 4) nthreads = m;
    image* val = (image*)xcalloc(nthreads, sizeof(image));
    image* val_resized = (image*)xcalloc(nthreads, sizeof(image));
    image* buf = (image*)xcalloc(nthreads, sizeof(image));
    image* buf_resized = (image*)xcalloc(nthreads, sizeof(image));
    pthread_t* thr = (pthread_t*)xcalloc(nthreads, sizeof(pthread_t));

    load_args args = { 0 };
    args.w = net.w;
    args.h = net.h;
    args.c = net.c;
    args.type = IMAGE_DATA;
    const int letter_box = net.letter_box;
    if (letter_box) args.type = LETTERBOX_DATA;

    for (t = 0; t < nthreads; ++t) {
        args.path = paths[i + t];
        args.im = &buf[t];
        args.resized = &buf_resized[t];
        thr[t] = load_data_in_thread(args);
    }
    time_t start = time(0);
    for (i = nthreads; i < m + nthreads; i += nthreads) {
        fprintf(stderr, "%d\n", i);
        for (t = 0; t < nthreads && i + t - nthreads < m; ++t) {
            pthread_join(thr[t], 0);
            val[t] = buf[t];
            val_resized[t] = buf_resized[t];
        }
        for (t = 0; t < nthreads && i + t < m; ++t) {
            args.path = paths[i + t];
            args.im = &buf[t];
            args.resized = &buf_resized[t];
            thr[t] = load_data_in_thread(args);
        }
        for (t = 0; t < nthreads && i + t - nthreads < m; ++t) {
            char *path = paths[i + t - nthreads];
            char *id = basecfg(path);
            float *X = val_resized[t].data;
            network_predict(net, X);
            int w = val[t].w;
            int h = val[t].h;
            int nboxes = 0;
            detection *dets = get_network_boxes(&net, w, h, thresh, .5, map, 0, &nboxes, letter_box);
            if (nms) {
                if (l.nms_kind == DEFAULT_NMS || g_valid_greedy_nms) do_nms_sort(dets, nboxes, l.classes, nms);
                else diounms_sort(dets, nboxes, l.classes, nms, l.nms_kind, l.beta_nms);
            }

            if (coco) {
                print_cocos(fp, path, dets, nboxes, classes, w, h);
            }
            else if (imagenet) {
                print_imagenet_detections(fp, i + t - nthreads + 1, dets, nboxes, classes, w, h);
            }
            else if (bdd) {
                print_bdd_detections(fp, path, dets, nboxes, classes, w, h);
            }
            else if (kitti) {
                print_kitti_detections(fps, id, dets, nboxes, classes, w, h, outfile, prefix);
            }
            else {
                print_detector_detections(fps, id, dets, nboxes, classes, w, h);
            }

            free_detections(dets, nboxes);
            free(id);
            free_image(val[t]);
            free_image(val_resized[t]);
        }
    }
    if (fps) {
        for (j = 0; j < classes; ++j) {
            fclose(fps[j]);
        }
        free(fps);
    }
    if (coco) {
#ifdef _WIN32
        fseek(fp, -3, SEEK_CUR);
#else
        fseek(fp, -2, SEEK_CUR);
#endif
        fprintf(fp, "\n]\n");
    }

    if (bdd) {
#ifdef _WIN32
        fseek(fp, -3, SEEK_CUR);
#else
        fseek(fp, -2, SEEK_CUR);
#endif
        fprintf(fp, "\n]\n");
        fclose(fp);
    }

    if (fp) fclose(fp);

    if (val) free(val);
    if (val_resized) free(val_resized);
    if (thr) free(thr);
    if (buf) free(buf);
    if (buf_resized) free(buf_resized);

    fprintf(stderr, "Total Detection Time: %f Seconds\n", (double)time(0) - start);
}

void validate_detector_recall(char *datacfg, char *cfgfile, char *weightfile)
{
    network net = parse_network_cfg_custom(cfgfile, 1, 1);    // set batch=1
    if (weightfile) {
        load_weights(&net, weightfile);
    }
    //set_batch_network(&net, 1);
    fuse_conv_batchnorm(net);
    srand(time(0));

    //list *plist = get_paths("data/coco_val_5k.list");
    list *options = read_data_cfg(datacfg);
    char *valid_images = option_find_str(options, "valid", "data/train.txt");
    list *plist = get_paths(valid_images);
    char **paths = (char **)list_to_array(plist);

    //layer l = net.layers[net.n - 1];

    int j, k;

    int m = plist->size;
    int i = 0;

    float thresh = .001;
    float iou_thresh = .5;
    float nms = .4;

    int total = 0;
    int correct = 0;
    int proposals = 0;
    float avg_iou = 0;

    for (i = 0; i < m; ++i) {
        char *path = paths[i];
        image orig = load_image(path, 0, 0, net.c);
        image sized = resize_image(orig, net.w, net.h);
        char *id = basecfg(path);
        network_predict(net, sized.data);
        int nboxes = 0;
        int letterbox = 0;
        detection *dets = get_network_boxes(&net, sized.w, sized.h, thresh, .5, 0, 1, &nboxes, letterbox);
        if (nms) do_nms_obj(dets, nboxes, 1, nms);

        char labelpath[4096];
        replace_image_to_label(path, labelpath);

        int num_labels = 0;
        box_label *truth = read_boxes(labelpath, &num_labels);
        for (k = 0; k < nboxes; ++k) {
            if (dets[k].objectness > thresh) {
                ++proposals;
            }
        }
        for (j = 0; j < num_labels; ++j) {
            ++total;
            box t = { truth[j].x, truth[j].y, truth[j].w, truth[j].h };
            float best_iou = 0;
            for (k = 0; k < nboxes; ++k) {
                float iou = box_iou(dets[k].bbox, t);
                if (dets[k].objectness > thresh && iou > best_iou) {
                    best_iou = iou;
                }
            }
            avg_iou += best_iou;
            if (best_iou > iou_thresh) {
                ++correct;
            }
        }
        //fprintf(stderr, " %s - %s - ", paths[i], labelpath);
        fprintf(stderr, "%5d %5d %5d\tRPs/Img: %.2f\tIOU: %.2f%%\tRecall:%.2f%%\n", i, correct, total, (float)proposals / (i + 1), avg_iou * 100 / total, 100.*correct / total);
        free(truth);
        free(id);
        free_image(orig);
        free_image(sized);
    }
}

typedef struct {
    box b;
    float p;
    int class_id;
    int image_index;
    int truth_flag;
    int unique_truth_index;
} box_prob;

int detections_comparator(const void *pa, const void *pb)
{
    box_prob a = *(const box_prob *)pa;
    box_prob b = *(const box_prob *)pb;
    float diff = a.p - b.p;
    if (diff < 0) return 1;
    else if (diff > 0) return -1;
    return 0;
}

float validate_detector_map(char *datacfg, char *cfgfile, char *weightfile, float thresh_calc_avg_iou, const float iou_thresh, const int map_points, int letter_box, network *existing_net)
{
    int j;
    list *options = read_data_cfg(datacfg);
    char *valid_images = option_find_str(options, "valid", "data/train.txt");
    char *difficult_valid_images = option_find_str(options, "difficult", NULL);
    char *name_list = option_find_str(options, "names", "data/names.list");
    int names_size = 0;
    char **names = get_labels_custom(name_list, &names_size); //get_labels(name_list);
    //char *mapf = option_find_str(options, "map", 0);
    //int *map = 0;
    //if (mapf) map = read_map(mapf);
    FILE* reinforcement_fd = NULL;

    network net;
    //int initial_batch;
    if (existing_net) {
        char *train_images = option_find_str(options, "train", "data/train.txt");
        valid_images = option_find_str(options, "valid", train_images);
        net = *existing_net;
        remember_network_recurrent_state(*existing_net);
        free_network_recurrent_state(*existing_net);
    }
    else {
        net = parse_network_cfg_custom(cfgfile, 1, 1);    // set batch=1
        if (weightfile) {
            load_weights(&net, weightfile);
        }
        //set_batch_network(&net, 1);
        fuse_conv_batchnorm(net);
        calculate_binary_weights(net);
    }
    if (net.layers[net.n - 1].classes != names_size) {
        printf("\n Error: in the file %s number of names %d that isn't equal to classes=%d in the file %s \n",
            name_list, names_size, net.layers[net.n - 1].classes, cfgfile);
        error("Error!", DARKNET_LOC);
    }
    srand(time(0));
    printf("\n calculation mAP (mean average precision)...\n");

    list *plist = get_paths(valid_images);
    char **paths = (char **)list_to_array(plist);

    list *plist_dif = NULL;
    char **paths_dif = NULL;
    if (difficult_valid_images) {
        plist_dif = get_paths(difficult_valid_images);
        paths_dif = (char **)list_to_array(plist_dif);
    }

    layer l = net.layers[net.n - 1];
    int k;
    for (k = 0; k < net.n; ++k) {
        layer lk = net.layers[k];
        if (lk.type == YOLO || lk.type == YOLO_AF || lk.type == GAUSSIAN_YOLO || lk.type == REGION) {
            l = lk;
            printf(" Detection layer: %d - type = %d \n", k, l.type);
        }
    }
    int classes = l.classes;

    int m = plist->size;
    int i = 0;
    int t;

    const float thresh = .005;
    const float nms = .45;
    //const float iou_thresh = 0.5;

    int nthreads = 4;
    if (m < 4) nthreads = m;
    image* val = (image*)xcalloc(nthreads, sizeof(image));
    image* val_resized = (image*)xcalloc(nthreads, sizeof(image));
    image* buf = (image*)xcalloc(nthreads, sizeof(image));
    image* buf_resized = (image*)xcalloc(nthreads, sizeof(image));
    pthread_t* thr = (pthread_t*)xcalloc(nthreads, sizeof(pthread_t));

    load_args args = { 0 };
    args.w = net.w;
    args.h = net.h;
    args.c = net.c;
    letter_box = net.letter_box;
    if (letter_box) args.type = LETTERBOX_DATA;
    else args.type = IMAGE_DATA;

    //const float thresh_calc_avg_iou = 0.24;
    float avg_iou = 0;
    int tp_for_thresh = 0;
    int fp_for_thresh = 0;

    box_prob* detections = (box_prob*)xcalloc(1, sizeof(box_prob));
    int detections_count = 0;
    int unique_truth_count = 0;

    int* truth_classes_count = (int*)xcalloc(classes, sizeof(int));

    // For multi-class precision and recall computation
    float *avg_iou_per_class = (float*)xcalloc(classes, sizeof(float));
    int *tp_for_thresh_per_class = (int*)xcalloc(classes, sizeof(int));
    int *fp_for_thresh_per_class = (int*)xcalloc(classes, sizeof(int));

    for (t = 0; t < nthreads; ++t) {
        args.path = paths[i + t];
        args.im = &buf[t];
        args.resized = &buf_resized[t];
        thr[t] = load_data_in_thread(args);
    }
    time_t start = time(0);
    for (i = nthreads; i < m + nthreads; i += nthreads) {
        fprintf(stderr, "\r%d", i);
        for (t = 0; t < nthreads && (i + t - nthreads) < m; ++t) {
            pthread_join(thr[t], 0);
            val[t] = buf[t];
            val_resized[t] = buf_resized[t];
        }
        for (t = 0; t < nthreads && (i + t) < m; ++t) {
            args.path = paths[i + t];
            args.im = &buf[t];
            args.resized = &buf_resized[t];
            thr[t] = load_data_in_thread(args);
        }
        for (t = 0; t < nthreads && i + t - nthreads < m; ++t) {
            const int image_index = i + t - nthreads;
            char *path = paths[image_index];
            char *id = basecfg(path);
            float *X = val_resized[t].data;
            network_predict(net, X);

            int nboxes = 0;
            float hier_thresh = 0;
            detection *dets;
            if (args.type == LETTERBOX_DATA) {
                dets = get_network_boxes(&net, val[t].w, val[t].h, thresh, hier_thresh, 0, 1, &nboxes, letter_box);
            }
            else {
                dets = get_network_boxes(&net, 1, 1, thresh, hier_thresh, 0, 0, &nboxes, letter_box);
            }
            //detection *dets = get_network_boxes(&net, val[t].w, val[t].h, thresh, hier_thresh, 0, 1, &nboxes, letter_box); // for letter_box=1
            if (nms) {
                if (l.nms_kind == DEFAULT_NMS) do_nms_sort(dets, nboxes, l.classes, nms);
                else diounms_sort(dets, nboxes, l.classes, nms, l.nms_kind, l.beta_nms);
            }

            //if (l.embedding_size) set_track_id(dets, nboxes, thresh, l.sim_thresh, l.track_ciou_norm, l.track_history_size, l.dets_for_track, l.dets_for_show);

            char labelpath[4096];
            replace_image_to_label(path, labelpath);
            int num_labels = 0;
            box_label *truth = read_boxes(labelpath, &num_labels);
            int j;
            for (j = 0; j < num_labels; ++j) {
                truth_classes_count[truth[j].id]++;
            }

            // difficult
            box_label *truth_dif = NULL;
            int num_labels_dif = 0;
            if (paths_dif)
            {
                char *path_dif = paths_dif[image_index];

                char labelpath_dif[4096];
                replace_image_to_label(path_dif, labelpath_dif);

                truth_dif = read_boxes(labelpath_dif, &num_labels_dif);
            }

            const int checkpoint_detections_count = detections_count;

            int i;
            for (i = 0; i < nboxes; ++i) {

                int class_id;
                for (class_id = 0; class_id < classes; ++class_id) {
                    float prob = dets[i].prob[class_id];
                    if (prob > 0) {
                        detections_count++;
                        detections = (box_prob*)xrealloc(detections, detections_count * sizeof(box_prob));
                        detections[detections_count - 1].b = dets[i].bbox;
                        detections[detections_count - 1].p = prob;
                        detections[detections_count - 1].image_index = image_index;
                        detections[detections_count - 1].class_id = class_id;
                        detections[detections_count - 1].truth_flag = 0;
                        detections[detections_count - 1].unique_truth_index = -1;

                        int truth_index = -1;
                        float max_iou = 0;
                        for (j = 0; j < num_labels; ++j)
                        {
                            box t = { truth[j].x, truth[j].y, truth[j].w, truth[j].h };
                            //printf(" IoU = %f, prob = %f, class_id = %d, truth[j].id = %d \n",
                            //    box_iou(dets[i].bbox, t), prob, class_id, truth[j].id);
                            float current_iou = box_iou(dets[i].bbox, t);
                            if (current_iou > iou_thresh && class_id == truth[j].id) {
                                if (current_iou > max_iou) {
                                    max_iou = current_iou;
                                    truth_index = unique_truth_count + j;
                                }
                            }
                        }

                        // best IoU
                        if (truth_index > -1) {
                            detections[detections_count - 1].truth_flag = 1;
                            detections[detections_count - 1].unique_truth_index = truth_index;
                        }
                        else {
                            // if object is difficult then remove detection
                            for (j = 0; j < num_labels_dif; ++j) {
                                box t = { truth_dif[j].x, truth_dif[j].y, truth_dif[j].w, truth_dif[j].h };
                                float current_iou = box_iou(dets[i].bbox, t);
                                if (current_iou > iou_thresh && class_id == truth_dif[j].id) {
                                    --detections_count;
                                    break;
                                }
                            }
                        }

                        // calc avg IoU, true-positives, false-positives for required Threshold
                        if (prob > thresh_calc_avg_iou) {
                            int z, found = 0;
                            for (z = checkpoint_detections_count; z < detections_count - 1; ++z) {
                                if (detections[z].unique_truth_index == truth_index) {
                                    found = 1; break;
                                }
                            }

                            if (truth_index > -1 && found == 0) {
                                avg_iou += max_iou;
                                ++tp_for_thresh;
                                avg_iou_per_class[class_id] += max_iou;
                                tp_for_thresh_per_class[class_id]++;
                            }
                            else{
                                fp_for_thresh++;
                                fp_for_thresh_per_class[class_id]++;
                            }
                        }
                    }
                }
            }

            unique_truth_count += num_labels;

            //static int previous_errors = 0;
            //int total_errors = fp_for_thresh + (unique_truth_count - tp_for_thresh);
            //int errors_in_this_image = total_errors - previous_errors;
            //previous_errors = total_errors;
            //if(reinforcement_fd == NULL) reinforcement_fd = fopen("reinforcement.txt", "wb");
            //char buff[1000];
            //sprintf(buff, "%s\n", path);
            //if(errors_in_this_image > 0) fwrite(buff, sizeof(char), strlen(buff), reinforcement_fd);

            free_detections(dets, nboxes);
            free(truth);
            free(truth_dif);
            free(id);
            free_image(val[t]);
            free_image(val_resized[t]);
        }
    }

    //for (t = 0; t < nthreads; ++t) {
    //    pthread_join(thr[t], 0);
    //}

    if ((tp_for_thresh + fp_for_thresh) > 0)
        avg_iou = avg_iou / (tp_for_thresh + fp_for_thresh);

    int class_id;
    for(class_id = 0; class_id < classes; class_id++){
        if ((tp_for_thresh_per_class[class_id] + fp_for_thresh_per_class[class_id]) > 0)
            avg_iou_per_class[class_id] = avg_iou_per_class[class_id] / (tp_for_thresh_per_class[class_id] + fp_for_thresh_per_class[class_id]);
    }

    // SORT(detections)
    qsort(detections, detections_count, sizeof(box_prob), detections_comparator);

    typedef struct {
        double prob;
        double precision;
        double recall;
        int tp, fp, fn;
    } pr_t;

    // for PR-curve
    pr_t** pr = (pr_t**)xcalloc(classes, sizeof(pr_t*));
    for (i = 0; i < classes; ++i) {
        pr[i] = (pr_t*)xcalloc(detections_count, sizeof(pr_t));
    }
    printf("\n detections_count = %d, unique_truth_count = %d  \n", detections_count, unique_truth_count);


    int* detection_per_class_count = (int*)xcalloc(classes, sizeof(int));
    for (j = 0; j < detections_count; ++j) {
        detection_per_class_count[detections[j].class_id]++;
    }

    int* truth_flags = (int*)xcalloc(unique_truth_count, sizeof(int));

    int rank;
    for (rank = 0; rank < detections_count; ++rank) {
        if (rank % 100 == 0)
            printf(" rank = %d of ranks = %d \r", rank, detections_count);

        if (rank > 0) {
            int class_id;
            for (class_id = 0; class_id < classes; ++class_id) {
                pr[class_id][rank].tp = pr[class_id][rank - 1].tp;
                pr[class_id][rank].fp = pr[class_id][rank - 1].fp;
            }
        }

        box_prob d = detections[rank];
        pr[d.class_id][rank].prob = d.p;
        // if (detected && isn't detected before)
        if (d.truth_flag == 1) {
            if (truth_flags[d.unique_truth_index] == 0)
            {
                truth_flags[d.unique_truth_index] = 1;
                pr[d.class_id][rank].tp++;    // true-positive
            } else
                pr[d.class_id][rank].fp++;
        }
        else {
            pr[d.class_id][rank].fp++;    // false-positive
        }

        for (i = 0; i < classes; ++i)
        {
            const int tp = pr[i][rank].tp;
            const int fp = pr[i][rank].fp;
            const int fn = truth_classes_count[i] - tp;    // false-negative = objects - true-positive
            pr[i][rank].fn = fn;

            if ((tp + fp) > 0) pr[i][rank].precision = (double)tp / (double)(tp + fp);
            else pr[i][rank].precision = 0;

            if ((tp + fn) > 0) pr[i][rank].recall = (double)tp / (double)(tp + fn);
            else pr[i][rank].recall = 0;

            if (rank == (detections_count - 1) && detection_per_class_count[i] != (tp + fp)) {    // check for last rank
                    printf(" class_id: %d - detections = %d, tp+fp = %d, tp = %d, fp = %d \n", i, detection_per_class_count[i], tp+fp, tp, fp);
            }
        }
    }

    free(truth_flags);

    double mean_average_precision = 0;

    for (i = 0; i < classes; ++i) {
        double avg_precision = 0;

        // MS COCO - uses 101-Recall-points on PR-chart.
        // PascalVOC2007 - uses 11-Recall-points on PR-chart.
        // PascalVOC2010-2012 - uses Area-Under-Curve on PR-chart.
        // ImageNet - uses Area-Under-Curve on PR-chart.

        // correct mAP calculation: ImageNet, PascalVOC 2010-2012
        /* with no detections at all pr[i][-1] would be read (out of bounds) */
        if (map_points == 0 && detections_count > 0)
        {
            double last_recall = pr[i][detections_count - 1].recall;
            double last_precision = pr[i][detections_count - 1].precision;
            for (rank = detections_count - 2; rank >= 0; --rank)
            {
                double delta_recall = last_recall - pr[i][rank].recall;
                last_recall = pr[i][rank].recall;

                if (pr[i][rank].precision > last_precision) {
                    last_precision = pr[i][rank].precision;
                }

                avg_precision += delta_recall * last_precision;
            }
            //add remaining area of PR curve when recall isn't 0 at rank-1
            double delta_recall = last_recall - 0;
            avg_precision += delta_recall * last_precision;
        }
        // MSCOCO - 101 Recall-points, PascalVOC - 11 Recall-points
        else if (map_points > 0)
        {
            int point;
            for (point = 0; point < map_points; ++point) {
                double cur_recall = point * 1.0 / (map_points-1);
                double cur_precision = 0;
                double cur_prob = 0;
                (void)cur_prob;   /* -Wunused */
                for (rank = 0; rank < detections_count; ++rank)
                {
                    if (pr[i][rank].recall >= cur_recall) {    // > or >=
                        if (pr[i][rank].precision > cur_precision) {
                            cur_precision = pr[i][rank].precision;
                            cur_prob = pr[i][rank].prob;
                        }
                    }
                }
                //printf("class_id = %d, point = %d, cur_prob = %.4f, cur_recall = %.4f, cur_precision = %.4f \n", i, point, cur_prob, cur_recall, cur_precision);

                avg_precision += cur_precision;
            }
            avg_precision = avg_precision / map_points;
        }

        printf("class_id = %d, name = %s, ap = %2.2f%%   \t (TP = %d, FP = %d) \n",
            i, names[i], avg_precision * 100, tp_for_thresh_per_class[i], fp_for_thresh_per_class[i]);

        float class_precision = (float)tp_for_thresh_per_class[i] / ((float)tp_for_thresh_per_class[i] + (float)fp_for_thresh_per_class[i]);
        (void)class_precision;   /* -Wunused */
        float class_recall = (float)tp_for_thresh_per_class[i] / ((float)tp_for_thresh_per_class[i] + (float)(truth_classes_count[i] - tp_for_thresh_per_class[i]));
        (void)class_recall;   /* -Wunused */
        //printf("Precision = %1.2f, Recall = %1.2f, avg IOU = %2.2f%% \n\n", class_precision, class_recall, avg_iou_per_class[i]);

        mean_average_precision += avg_precision;
    }

    const float cur_precision = (tp_for_thresh + fp_for_thresh) > 0 ? (float)tp_for_thresh / ((float)tp_for_thresh + (float)fp_for_thresh) : 0.f;   /* 0/0 */
    const float cur_recall = unique_truth_count > 0 ? (float)tp_for_thresh / ((float)tp_for_thresh + (float)(unique_truth_count - tp_for_thresh)) : 0.f;
    const float f1_score = (cur_precision + cur_recall) > 0 ? 2.F * cur_precision * cur_recall / (cur_precision + cur_recall) : 0.f;
    printf("\n for conf_thresh = %1.2f, precision = %1.2f, recall = %1.2f, F1-score = %1.2f \n",
        thresh_calc_avg_iou, cur_precision, cur_recall, f1_score);

    printf(" for conf_thresh = %0.2f, TP = %d, FP = %d, FN = %d, average IoU = %2.2f %% \n",
        thresh_calc_avg_iou, tp_for_thresh, fp_for_thresh, unique_truth_count - tp_for_thresh, avg_iou * 100);

    mean_average_precision = mean_average_precision / classes;
    printf("\n IoU threshold = %2.0f %%, ", iou_thresh * 100);
    if (map_points) printf("used %d Recall-points \n", map_points);
    else printf("used Area-Under-Curve for each unique Recall \n");

    printf(" mean average precision (mAP@%0.2f) = %f, or %2.2f %% \n", iou_thresh, mean_average_precision, mean_average_precision * 100);

    for (i = 0; i < classes; ++i) {
        free(pr[i]);
    }
    free(pr);
    free(detections);
    free(truth_classes_count);
    free(detection_per_class_count);
    free(paths);
    free(paths_dif);
    free_list_contents(plist);
    free_list(plist);
    if (plist_dif) {
        free_list_contents(plist_dif);
        free_list(plist_dif);
    }
    free(avg_iou_per_class);
    free(tp_for_thresh_per_class);
    free(fp_for_thresh_per_class);

    fprintf(stderr, "Total Detection Time: %d Seconds\n", (int)(time(0) - start));
    printf("\nSet -points flag:\n");
    printf(" `-points 101` for MS COCO \n");
    printf(" `-points 11` for PascalVOC 2007 (uncomment `difficult` in voc.data) \n");
    printf(" `-points 0` (AUC) for ImageNet, PascalVOC 2010-2012, your custom dataset\n");
    if (reinforcement_fd != NULL) fclose(reinforcement_fd);

    // free memory
    free_ptrs((void**)names, net.layers[net.n - 1].classes);
    free_list_contents_kvp(options);
    free_list(options);

    if (existing_net) {
        //set_batch_network(&net, initial_batch);
        //free_network_recurrent_state(*existing_net);
        restore_network_recurrent_state(*existing_net);
        //randomize_network_recurrent_state(*existing_net);
    }
    else {
        free_network(net);
    }
    if (val) free(val);
    if (val_resized) free(val_resized);
    if (thr) free(thr);
    if (buf) free(buf);
    if (buf_resized) free(buf_resized);

    return mean_average_precision;
}

typedef struct {
    float w, h;
} anchors_t;

int anchors_comparator(const void *pa, const void *pb)
{
    anchors_t a = *(const anchors_t *)pa;
    anchors_t b = *(const anchors_t *)pb;
    float diff = b.w*b.h - a.w*a.h;
    if (diff < 0) return 1;
    else if (diff > 0) return -1;
    return 0;
}

int anchors_data_comparator(const float **pa, const float **pb)
{
    float *a = (float *)*pa;
    float *b = (float *)*pb;
    float diff = b[0] * b[1] - a[0] * a[1];
    if (diff < 0) return 1;
    else if (diff > 0) return -1;
    return 0;
}


void calc_anchors(char *datacfg, int num_of_clusters, int width, int height, int show)
{
    printf("\n num_of_clusters = %d, width = %d, height = %d \n", num_of_clusters, width, height);
    if (width < 0 || height < 0) {
        printf("Usage: darknet detector calc_anchors data/voc.data -num_of_clusters 9 -width 416 -height 416 \n");
        printf("Error: set width and height \n");
        return;
    }

    //float pointsdata[] = { 1,1, 2,2, 6,6, 5,5, 10,10 };
    float* rel_width_height_array = (float*)xcalloc(1000, sizeof(float));


    list *options = read_data_cfg(datacfg);
    char *train_images = option_find_str(options, "train", "data/train.list");
    list *plist = get_paths(train_images);
    int number_of_images = plist->size;
    char **paths = (char **)list_to_array(plist);

    int classes = option_find_int(options, "classes", 1);
    int* counter_per_class = (int*)xcalloc(classes, sizeof(int));

    srand(time(0));
    int number_of_boxes = 0;
    printf(" read labels from %d images \n", number_of_images);

    int i, j;
    for (i = 0; i < number_of_images; ++i) {
        char *path = paths[i];
        char labelpath[4096];
        replace_image_to_label(path, labelpath);

        int num_labels = 0;
        box_label *truth = read_boxes(labelpath, &num_labels);
        //printf(" new path: %s \n", labelpath);
        char *buff = (char*)xcalloc(6144, sizeof(char));
        for (j = 0; j < num_labels; ++j)
        {
            if (truth[j].x > 1 || truth[j].x <= 0 || truth[j].y > 1 || truth[j].y <= 0 ||
                truth[j].w > 1 || truth[j].w <= 0 || truth[j].h > 1 || truth[j].h <= 0)
            {
                printf("\n\nWrong label: %s - j = %d, x = %f, y = %f, width = %f, height = %f \n",
                    labelpath, j, truth[j].x, truth[j].y, truth[j].w, truth[j].h);
                dn_bad_label("Wrong label: %s - j = %d, x = %f, y = %f, width = %f, height = %f\n", labelpath, j, truth[j].x, truth[j].y, truth[j].w, truth[j].h);
            }
            if (truth[j].id >= classes) {
                classes = truth[j].id + 1;
                counter_per_class = (int*)xrealloc(counter_per_class, classes * sizeof(int));
            }
            counter_per_class[truth[j].id]++;

            number_of_boxes++;
            rel_width_height_array = (float*)xrealloc(rel_width_height_array, 2 * number_of_boxes * sizeof(float));

            rel_width_height_array[number_of_boxes * 2 - 2] = truth[j].w * width;
            rel_width_height_array[number_of_boxes * 2 - 1] = truth[j].h * height;
            printf("\r loaded \t image: %d \t box: %d", i + 1, number_of_boxes);
        }
        free(buff);
        free(truth);
    }
    printf("\n all loaded. \n");
    printf("\n calculating k-means++ ...");

    matrix boxes_data;
    model anchors_data;
    boxes_data = make_matrix(number_of_boxes, 2);

    printf("\n");
    for (i = 0; i < number_of_boxes; ++i) {
        boxes_data.vals[i][0] = rel_width_height_array[i * 2];
        boxes_data.vals[i][1] = rel_width_height_array[i * 2 + 1];
        //if (w > 410 || h > 410) printf("i:%d,  w = %f, h = %f \n", i, w, h);
    }

    // Is used: distance(box, centroid) = 1 - IoU(box, centroid)

    // K-means
    anchors_data = do_kmeans(boxes_data, num_of_clusters);

    qsort((void*)anchors_data.centers.vals, num_of_clusters, 2 * sizeof(float), (__compar_fn_t)anchors_data_comparator);

    //gen_anchors.py = 1.19, 1.99, 2.79, 4.60, 4.53, 8.92, 8.06, 5.29, 10.32, 10.66
    //float orig_anch[] = { 1.19, 1.99, 2.79, 4.60, 4.53, 8.92, 8.06, 5.29, 10.32, 10.66 };

    printf("\n");
    float avg_iou = 0;
    for (i = 0; i < number_of_boxes; ++i) {
        float box_w = rel_width_height_array[i * 2]; //points->data.fl[i * 2];
        float box_h = rel_width_height_array[i * 2 + 1]; //points->data.fl[i * 2 + 1];
                                                         //int cluster_idx = labels->data.i[i];
        int cluster_idx = 0;
        float min_dist = FLT_MAX;
        float best_iou = 0;
        for (j = 0; j < num_of_clusters; ++j) {
            float anchor_w = anchors_data.centers.vals[j][0];   // centers->data.fl[j * 2];
            float anchor_h = anchors_data.centers.vals[j][1];   // centers->data.fl[j * 2 + 1];
            float min_w = (box_w < anchor_w) ? box_w : anchor_w;
            float min_h = (box_h < anchor_h) ? box_h : anchor_h;
            float box_intersect = min_w*min_h;
            float box_union = box_w*box_h + anchor_w*anchor_h - box_intersect;
            float iou = box_intersect / box_union;
            float distance = 1 - iou;
            if (distance < min_dist) {
              min_dist = distance;
              cluster_idx = j;
              best_iou = iou;
            }
        }

        float anchor_w = anchors_data.centers.vals[cluster_idx][0]; //centers->data.fl[cluster_idx * 2];
        float anchor_h = anchors_data.centers.vals[cluster_idx][1]; //centers->data.fl[cluster_idx * 2 + 1];
        if (best_iou > 1 || best_iou < 0) { // || box_w > width || box_h > height) {
            printf(" Wrong label: i = %d, box_w = %f, box_h = %f, anchor_w = %f, anchor_h = %f, iou = %f \n",
                i, box_w, box_h, anchor_w, anchor_h, best_iou);
        }
        else avg_iou += best_iou;
    }

    char buff[1024];
    FILE* fwc = fopen("counters_per_class.txt", "wb");
    if (fwc) {
        sprintf(buff, "counters_per_class = ");
        printf("\n%s", buff);
        fwrite(buff, sizeof(char), strlen(buff), fwc);
        for (i = 0; i < classes; ++i) {
            sprintf(buff, "%d", counter_per_class[i]);
            printf("%s", buff);
            fwrite(buff, sizeof(char), strlen(buff), fwc);
            if (i < classes - 1) {
                fwrite(", ", sizeof(char), 2, fwc);
                printf(", ");
            }
        }
        printf("\n");
        fclose(fwc);
    }
    else {
        printf(" Error: file counters_per_class.txt can't be open \n");
    }

    avg_iou = 100 * avg_iou / number_of_boxes;
    printf("\n avg IoU = %2.2f %% \n", avg_iou);


    FILE* fw = fopen("anchors.txt", "wb");
    if (fw) {
        printf("\nSaving anchors to the file: anchors.txt \n");
        printf("anchors = ");
        for (i = 0; i < num_of_clusters; ++i) {
            float anchor_w = anchors_data.centers.vals[i][0]; //centers->data.fl[i * 2];
            float anchor_h = anchors_data.centers.vals[i][1]; //centers->data.fl[i * 2 + 1];
            if (width > 32) sprintf(buff, "%3.0f,%3.0f", anchor_w, anchor_h);
            else sprintf(buff, "%2.4f,%2.4f", anchor_w, anchor_h);
            printf("%s", buff);
            fwrite(buff, sizeof(char), strlen(buff), fw);
            if (i + 1 < num_of_clusters) {
                fwrite(", ", sizeof(char), 2, fw);
                printf(", ");
            }
        }
        printf("\n");
        fclose(fw);
    }
    else {
        printf(" Error: file anchors.txt can't be open \n");
    }

    if (show) {
#ifdef OPENCV
        show_acnhors(number_of_boxes, num_of_clusters, rel_width_height_array, anchors_data, width, height);
#endif // OPENCV
    }
    free(rel_width_height_array);
    free(counter_per_class);
}


void test_detector(char *datacfg, char *cfgfile, char *weightfile, char *filename, float thresh,
    float hier_thresh, int dont_show, int ext_output, int save_labels, char *outfile, int letter_box, int benchmark_layers)
{
    list *options = read_data_cfg(datacfg);
    char *name_list = option_find_str(options, "names", "data/names.list");
    int names_size = 0;
    char **names = get_labels_custom(name_list, &names_size); //get_labels(name_list);

    image **alphabet = load_alphabet();
    network net = parse_network_cfg_custom(cfgfile, 1, 1); // set batch=1
    if (weightfile) {
        load_weights(&net, weightfile);
    }
    if (net.letter_box) letter_box = 1;
    net.benchmark_layers = benchmark_layers;
    fuse_conv_batchnorm(net);
    calculate_binary_weights(net);
#ifdef XV_TRT
    if (g_valid_trt) xv_trt_load(&net, g_valid_trt);   /* detector test -trt <engine> */
#endif
    if (net.layers[net.n - 1].classes != names_size) {
        printf("\n Error: in the file %s number of names %d that isn't equal to classes=%d in the file %s \n",
            name_list, names_size, net.layers[net.n - 1].classes, cfgfile);
    }
    srand(2222222);
    char buff[256];
    char *input = buff;
    char *json_buf = NULL;
    int json_image_id = 0;
    FILE* json_file = NULL;
    if (outfile) {
        json_file = fopen(outfile, "wb");
        if(!json_file) {
            error("fopen failed", DARKNET_LOC);
        }
        char *tmp = "[\n";
        fwrite(tmp, sizeof(char), strlen(tmp), json_file);
    }
    int j;
    float nms = .45;    // 0.4F
    while (1) {
        if (filename) {
            snprintf(input, 256, "%s", filename);   /* NUL-terminated even for long names (unlike strncpy) */
            if (strlen(input) > 0)
                if (input[strlen(input) - 1] == 0x0d) input[strlen(input) - 1] = 0;
        }
        else {
            printf("Enter Image Path: ");
            fflush(stdout);
            input = fgets(input, 256, stdin);
            if (!input) break;
            strtok(input, "\n");
        }
        //image im;
        //image sized = load_image_resize(input, net.w, net.h, net.c, &im);
        image im = load_image(input, 0, 0, net.c);
        image sized;
        if(letter_box) sized = letterbox_image(im, net.w, net.h);
        else sized = resize_image(im, net.w, net.h);

        layer l = net.layers[net.n - 1];
        int k;
        for (k = 0; k < net.n; ++k) {
            layer lk = net.layers[k];
            if (lk.type == YOLO || lk.type == YOLO_AF || lk.type == GAUSSIAN_YOLO || lk.type == REGION) {
                l = lk;
                printf(" Detection layer: %d - type = %d \n", k, l.type);
            }
        }

        //box *boxes = calloc(l.w*l.h*l.n, sizeof(box));
        //float **probs = calloc(l.w*l.h*l.n, sizeof(float*));
        //for(j = 0; j < l.w*l.h*l.n; ++j) probs[j] = (float*)xcalloc(l.classes, sizeof(float));

        float *X = sized.data;

        //time= what_time_is_it_now();
        double time = get_time_point();
        network_predict(net, X);
        //network_predict_image(&net, im); letterbox = 1;
        printf("%s: Predicted in %lf milli-seconds.\n", input, ((double)get_time_point() - time) / 1000);
        //printf("%s: Predicted in %f seconds.\n", input, (what_time_is_it_now()-time));

        int nboxes = 0;
        detection *dets = get_network_boxes(&net, im.w, im.h, thresh, hier_thresh, 0, 1, &nboxes, letter_box);
        if (nms) {
            if (l.nms_kind == DEFAULT_NMS) do_nms_sort(dets, nboxes, l.classes, nms);
            else diounms_sort(dets, nboxes, l.classes, nms, l.nms_kind, l.beta_nms);
        }
        draw_detections_v3(im, dets, nboxes, thresh, names, alphabet, l.classes, ext_output);
        save_image(im, "predictions");
        if (!dont_show) {
            show_image(im, "predictions");
        }

        if (json_file) {
            if (json_buf) {
                char *tmp = ", \n";
                fwrite(tmp, sizeof(char), strlen(tmp), json_file);
            }
            ++json_image_id;
            json_buf = detection_to_json(dets, nboxes, l.classes, names, json_image_id, input);

            fwrite(json_buf, sizeof(char), strlen(json_buf), json_file);
            free(json_buf);
        }

        // pseudo labeling concept - fast.ai
        if (save_labels)
        {
            char labelpath[4096];
            replace_image_to_label(input, labelpath);

            FILE* fw = fopen(labelpath, "wb");
            int i;
            for (i = 0; i < nboxes; ++i) {
                char buff[1024];
                int class_id = -1;
                float prob = 0;
                for (j = 0; j < l.classes; ++j) {
                    if (dets[i].prob[j] > thresh && dets[i].prob[j] > prob) {
                        prob = dets[i].prob[j];
                        class_id = j;
                    }
                }
                if (class_id >= 0) {
                    sprintf(buff, "%d %2.4f %2.4f %2.4f %2.4f\n", class_id, dets[i].bbox.x, dets[i].bbox.y, dets[i].bbox.w, dets[i].bbox.h);
                    fwrite(buff, sizeof(char), strlen(buff), fw);
                }
            }
            fclose(fw);
        }

        free_detections(dets, nboxes);
        free_image(im);
        free_image(sized);

        if (!dont_show) {
            wait_until_press_key_cv();
            destroy_all_windows_cv();
        }

        if (filename) break;
    }

    if (json_file) {
        char *tmp = "\n]";
        fwrite(tmp, sizeof(char), strlen(tmp), json_file);
        fclose(json_file);
    }

    // free memory
    free_ptrs((void**)names, net.layers[net.n - 1].classes);
    free_list_contents_kvp(options);
    free_list(options);
    free_alphabet(alphabet);
    free_network(net);
}

#if defined(OPENCV) && defined(GPU)

// adversarial attack dnn
void draw_object(char *datacfg, char *cfgfile, char *weightfile, char *filename, float thresh, int dont_show, int it_num,
    int letter_box, int benchmark_layers)
{
    list *options = read_data_cfg(datacfg);
    char *name_list = option_find_str(options, "names", "data/names.list");
    int names_size = 0;
    char **names = get_labels_custom(name_list, &names_size); //get_labels(name_list);

    image **alphabet = load_alphabet();
    network net = parse_network_cfg(cfgfile);// parse_network_cfg_custom(cfgfile, 1, 1); // set batch=1
    net.adversarial = 1;
    set_batch_network(&net, 1);
    if (weightfile) {
        load_weights(&net, weightfile);
    }
    net.benchmark_layers = benchmark_layers;
    //fuse_conv_batchnorm(net);
    //calculate_binary_weights(net);
    if (net.layers[net.n - 1].classes != names_size) {
        printf("\n Error: in the file %s number of names %d that isn't equal to classes=%d in the file %s \n",
            name_list, names_size, net.layers[net.n - 1].classes, cfgfile);
    }

    srand(2222222);
    char buff[256];
    char *input = buff;

    int j;
    float nms = .45;    // 0.4F
    while (1) {
        if (filename) {
            snprintf(input, 256, "%s", filename);   /* NUL-terminated even for long names (unlike strncpy) */
            if (strlen(input) > 0)
                if (input[strlen(input) - 1] == 0x0d) input[strlen(input) - 1] = 0;
        }
        else {
            printf("Enter Image Path: ");
            fflush(stdout);
            input = fgets(input, 256, stdin);
            if (!input) break;
            strtok(input, "\n");
        }
        //image im;
        //image sized = load_image_resize(input, net.w, net.h, net.c, &im);
        image im = load_image(input, 0, 0, net.c);
        image sized;
        if (letter_box) sized = letterbox_image(im, net.w, net.h);
        else sized = resize_image(im, net.w, net.h);

        image src_sized = copy_image(sized);

        layer l = net.layers[net.n - 1];
        int k;
        for (k = 0; k < net.n; ++k) {
            layer lk = net.layers[k];
            if (lk.type == YOLO || lk.type == YOLO_AF || lk.type == GAUSSIAN_YOLO || lk.type == REGION) {
                l = lk;
                printf(" Detection layer: %d - type = %d \n", k, l.type);
            }
        }

        net.num_boxes = l.max_boxes;
        int num_truth = l.truths;
        float *truth_cpu = (float *)xcalloc(num_truth, sizeof(float));

        int *it_num_set = (int *)xcalloc(1, sizeof(int));
        float *lr_set = (float *)xcalloc(1, sizeof(float));
        int *boxonly = (int *)xcalloc(1, sizeof(int));

        cv_draw_object(sized, truth_cpu, net.num_boxes, num_truth, it_num_set, lr_set, boxonly, l.classes, names);

        net.learning_rate = *lr_set;
        it_num = *it_num_set;

        float *X = sized.data;

        mat_cv* img = NULL;
        float max_img_loss = 5;
        int number_of_lines = 100;
        int img_size = 1000;
        char windows_name[100];
        char *base = basecfg(cfgfile);
        sprintf(windows_name, "chart_%s.png", base);
        img = draw_train_chart(windows_name, max_img_loss, it_num, number_of_lines, img_size, dont_show, NULL);

        int iteration;
        for (iteration = 0; iteration < it_num; ++iteration)
        {
            forward_backward_network_gpu(net, X, truth_cpu);

            float avg_loss = get_network_cost(net);
            draw_train_loss(windows_name, img, img_size, avg_loss, max_img_loss, iteration, it_num, 0, 0, "mAP%", 0, dont_show, 0, 0);

            float inv_loss = 1.0 / max_val_cmp(0.01, avg_loss);
            (void)inv_loss;   /* -Wunused */
            //net.learning_rate = *lr_set * inv_loss;

            if (*boxonly) {
                int dw = truth_cpu[2] * sized.w, dh = truth_cpu[3] * sized.h;
                int dx = truth_cpu[0] * sized.w - dw / 2, dy = truth_cpu[1] * sized.h - dh / 2;
                image crop = crop_image(sized, dx, dy, dw, dh);
                copy_image_inplace(src_sized, sized);
                embed_image(crop, sized, dx, dy);
            }

            show_image_cv(sized, "image_optimization");
            wait_key_cv(20);
        }

        net.train = 0;
        quantize_image(sized);
        network_predict(net, X);

        save_image_png(sized, "drawn");
        //sized = load_image("drawn.png", 0, 0, net.c);

        int nboxes = 0;
        detection *dets = get_network_boxes(&net, sized.w, sized.h, thresh, 0, 0, 1, &nboxes, letter_box);
        if (nms) {
            if (l.nms_kind == DEFAULT_NMS) do_nms_sort(dets, nboxes, l.classes, nms);
            else diounms_sort(dets, nboxes, l.classes, nms, l.nms_kind, l.beta_nms);
        }
        draw_detections_v3(sized, dets, nboxes, thresh, names, alphabet, l.classes, 1);
        save_image(sized, "pre_predictions");
        if (!dont_show) {
            show_image(sized, "pre_predictions");
        }

        free_detections(dets, nboxes);
        free_image(im);
        free_image(sized);
        free_image(src_sized);

        if (!dont_show) {
            wait_until_press_key_cv();
            destroy_all_windows_cv();
        }

        free(lr_set);
        free(it_num_set);

        if (filename) break;
    }

    // free memory
    free_ptrs((void**)names, net.layers[net.n - 1].classes);
    free_list_contents_kvp(options);
    free_list(options);

    int i;
    const int nsize = 8;
    for (j = 0; j < nsize; ++j) {
        for (i = 32; i < 127; ++i) {
            free_image(alphabet[j][i]);
        }
        free(alphabet[j]);
    }
    free(alphabet);

    free_network(net);
}
#else // defined(OPENCV) && defined(GPU)
void draw_object(char *datacfg, char *cfgfile, char *weightfile, char *filename, float thresh, int dont_show, int it_num,
    int letter_box, int benchmark_layers)
{
    error("darknet detector draw ... can't be used without OpenCV and CUDA", DARKNET_LOC);
}
#endif // defined(OPENCV) && defined(GPU)

/* inference speed options (src/infer_kernels.cu, validate_detector_rect): each flag sets the environment
   variable that selects it (the variable alone works too); `-flag v` with v as for the variable */
static void dn_set_env(const char *k, const char *v)
{
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
static void dn_infer_args(int argc, char **argv)
{
    static const char *opt[][2] = {
        { "-fp16_conv", "DARKNET_FP16_CONV" },            /* all | default */
        { "-fused_epilogue", "DARKNET_FUSED_EPILOGUE" },  /* 1 | 0 */
        { "-fp16_share", "DARKNET_FP16_SHARE" },          /* 1 | 0 */
        { "-cuda_graph", "DARKNET_CUDA_GRAPH" },          /* 1 | 0 */
        { "-valid_pipeline", "DARKNET_VALID_PIPELINE" },  /* 1 | 0 */
        { "-rect_fixed", "DARKNET_RECT_FIXED" },          /* S (pixels) | 0 */
        { "-rect_infer_batch", "DARKNET_RECT_INFER_BATCH" } /* 1 = image by image */
    };
    size_t k;
    for (k = 0; k < sizeof(opt) / sizeof(opt[0]); ++k) {
        char *v = find_char_arg(argc, argv, (char *)opt[k][0], NULL);
        if (v) dn_set_env(opt[k][1], v);
    }
}

void run_detector(int argc, char **argv)
{
    dn_infer_args(argc, argv);
    int dont_show = find_arg(argc, argv, "-dont_show");
    int benchmark = find_arg(argc, argv, "-benchmark");
    int benchmark_layers = find_arg(argc, argv, "-benchmark_layers");
    //if (benchmark_layers) benchmark = 1;
    if (benchmark) dont_show = 1;
    int show = find_arg(argc, argv, "-show");
    int letter_box = find_arg(argc, argv, "-letter_box");
    int calc_map = find_arg(argc, argv, "-map");
    int map_points = find_int_arg(argc, argv, "-points", 0);
    int show_imgs = find_arg(argc, argv, "-show_imgs");
    int mjpeg_port = find_int_arg(argc, argv, "-mjpeg_port", -1);
    int avgframes = find_int_arg(argc, argv, "-avgframes", 3);
    int dontdraw_bbox = find_arg(argc, argv, "-dontdraw_bbox");
    int json_port = find_int_arg(argc, argv, "-json_port", -1);
    char *http_post_host = find_char_arg(argc, argv, "-http_post_host", 0);
    int time_limit_sec = find_int_arg(argc, argv, "-time_limit_sec", 0);
    char *out_filename = find_char_arg(argc, argv, "-out_filename", 0);
    char *json_file_output = find_char_arg(argc, argv, "-json_file_output", 0);
    char *outfile = find_char_arg(argc, argv, "-out", 0);
    char *prefix = find_char_arg(argc, argv, "-prefix", 0);
    int i_thresh, has_thresh = 0;   /* whether -thresh was given (find_float_arg removes it from argv) */
    for (i_thresh = 0; i_thresh < argc; ++i_thresh) if (argv[i_thresh] && !strcmp(argv[i_thresh], "-thresh")) has_thresh = 1;
    float thresh = find_float_arg(argc, argv, "-thresh", .25);    // 0.24
    float iou_thresh = find_float_arg(argc, argv, "-iou_thresh", .5);    // 0.5 for mAP
    float hier_thresh = find_float_arg(argc, argv, "-hier", .5);
    int cam_index = find_int_arg(argc, argv, "-c", 0);
    int frame_skip = find_int_arg(argc, argv, "-s", 0);
    int num_of_clusters = find_int_arg(argc, argv, "-num_of_clusters", 5);
    int width = find_int_arg(argc, argv, "-width", -1);
    int height = find_int_arg(argc, argv, "-height", -1);
    // extended output in test mode (output of rect bound coords)
    // and for recall mode (extended output table-like format with results for best_class fit)
    int ext_output = find_arg(argc, argv, "-ext_output");
    int save_labels = find_arg(argc, argv, "-save_labels");
    char* chart_path = find_char_arg(argc, argv, "-chart", 0);
    // While training, decide after how many epochs mAP will be calculated. Default value is 4 which means the mAP will be calculated after each 4 epochs
    int mAP_epochs = find_int_arg(argc, argv, "-mAP_epochs", 4);
    if (argc < 4) {
        fprintf(stderr, "usage: %s %s [train/test/valid/demo/map] [data] [cfg] [weights (optional)]\n", argv[0], argv[1]);
        return;
    }
    char *gpu_list = find_char_arg(argc, argv, "-gpus", 0);
    int *gpus = 0;
    int gpu = 0;
    int ngpus = 0;
    if (gpu_list) {
        printf("%s\n", gpu_list);
        int len = (int)strlen(gpu_list);
        ngpus = 1;
        int i;
        for (i = 0; i < len; ++i) {
            if (gpu_list[i] == ',') ++ngpus;
        }
        gpus = (int*)xcalloc(ngpus, sizeof(int));
        for (i = 0; i < ngpus; ++i) {
            gpus[i] = atoi(gpu_list);
            gpu_list = strchr(gpu_list, ',') + 1;
        }
    }
    else {
        gpu = gpu_index;
        gpus = &gpu;
        ngpus = 1;
    }

    int clear = find_arg(argc, argv, "-clear");

    char *datacfg = argv[3];
    char *cfg = argv[4];
    char *weights = (argc > 5) ? argv[5] : 0;
    if (weights)
        if (strlen(weights) > 0)
            if (weights[strlen(weights) - 1] == 0x0d) weights[strlen(weights) - 1] = 0;
    char *filename = (argc > 6) ? argv[6] : 0;
    if (0 == strcmp(argv[2], "test")) g_valid_trt = find_char_arg(argc, argv, "-trt", 0);   /* TensorRT engine for test too */
    if (0 == strcmp(argv[2], "test")) test_detector(datacfg, cfg, weights, filename, thresh, hier_thresh, dont_show, ext_output, save_labels, outfile, letter_box, benchmark_layers);
    else if (0 == strcmp(argv[2], "train")) train_detector(datacfg, cfg, weights, gpus, ngpus, clear, dont_show, calc_map, thresh, iou_thresh, mjpeg_port, show_imgs, benchmark_layers, chart_path, mAP_epochs);
    else if (0 == strcmp(argv[2], "valid")) {
        g_valid_nms = find_float_arg(argc, argv, "-nms", .6f);
        g_valid_greedy_nms = find_arg(argc, argv, "-greedy_nms");
        g_valid_max_det = find_int_arg(argc, argv, "-max_det", 0);
        g_valid_thresh = has_thresh ? thresh : .001f;   /* -thresh (parsed above with the other options) */
        g_valid_rect = find_int_arg(argc, argv, "-rect", 0);
        g_valid_trt = find_char_arg(argc, argv, "-trt", 0);
        validate_detector(datacfg, cfg, weights, outfile);
    }
    else if (0 == strcmp(argv[2], "v7test")) {   /* the per-epoch test of v7 training, standalone */
#ifdef OPENCV
        list *options = read_data_cfg(datacfg);
        char *valid_images = option_find_str(options, "valid", "data/valid.txt");
        const int bs = find_int_arg(argc, argv, "-rect", 32), ib = find_int_arg(argc, argv, "-infer_batch", 0);
        const float nms = find_float_arg(argc, argv, "-nms", .6f);
        {
            const char *mt = find_char_arg(argc, argv, "-metric", "auto");   /* auto (cfg aug_style) | v7 | v9 */
            g_v7t_metric = !strcmp(mt, "v9") ? 1 : !strcmp(mt, "v7") ? 0 : -1;
        }
        const double t0 = what_time_is_it_now();
        const v7test_result r = v7_epoch_test(cfg, weights, valid_images, bs, ib, nms, gpu_index, 1);
        printf("v7test: %d images, %d labels: P %.5f R %.5f mAP@.5 %.5f mAP@.5:.95 %.5f fitness %.5f (%.1f s)\n",
               r.images, r.labels, r.p, r.r, r.map50, r.map, r.fitness, what_time_is_it_now() - t0);
#else
        error("v7test needs an OpenCV build", DARKNET_LOC);
#endif
    }
    else if (0 == strcmp(argv[2], "recall")) validate_detector_recall(datacfg, cfg, weights);
    else if (0 == strcmp(argv[2], "map")) validate_detector_map(datacfg, cfg, weights, thresh, iou_thresh, map_points, letter_box, NULL);
    else if (0 == strcmp(argv[2], "calc_anchors")) calc_anchors(datacfg, num_of_clusters, width, height, show);
    else if (0 == strcmp(argv[2], "draw")) {
        int it_num = 100;
        draw_object(datacfg, cfg, weights, filename, thresh, dont_show, it_num, letter_box, benchmark_layers);
    }
    else if (0 == strcmp(argv[2], "demo")) {
        list *options = read_data_cfg(datacfg);
        int classes = option_find_int(options, "classes", 20);
        char *name_list = option_find_str(options, "names", "data/names.list");
        char **names = get_labels(name_list);
        if (filename)
            if (strlen(filename) > 0)
                if (filename[strlen(filename) - 1] == 0x0d) filename[strlen(filename) - 1] = 0;
        demo(cfg, weights, thresh, hier_thresh, cam_index, filename, names, classes, avgframes, frame_skip, prefix, out_filename,
            mjpeg_port, dontdraw_bbox, json_port, dont_show, ext_output, letter_box, time_limit_sec, http_post_host, benchmark, benchmark_layers, json_file_output);

        free_list_contents_kvp(options);
        free_list(options);
    }
    else printf(" There isn't such command: %s", argv[2]);

    if (gpus && gpu_list && ngpus > 1) free(gpus);
}
