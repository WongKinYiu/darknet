/* CPU ports of the weight-deformation kernels used by deform convolutions
   ([convolutional] rotate=1 / sway=1 / stretch=1 / stretch_sway=1, reverse=...). Each CUDA thread
   is one loop iteration with the same index -> identical results to the GPU. */
#include "dn_float.h"
#include <math.h>
#include <stdlib.h>
#include "blas.h"

#ifndef BLOCK
#define BLOCK 512
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
static int get_number_of_blocks_cpu(int array_size, int block_size)
{
    return array_size / block_size + ((array_size % block_size > 0) ? 1 : 0);
}
#define get_number_of_blocks get_number_of_blocks_cpu

static void stretch_weights_kernel_cpu(const float *src_weight_gpu, float *weight_deform_gpu, int nweights, int n, int kernel_size, float scale, int reverse, const int index)
{
    const int kernel_area = kernel_size * kernel_size;
    const int i = index * kernel_area;

    const int stage_step = (nweights / kernel_area) / 4;  // 4 stages
    const int stage_id = index / stage_step;

    // nweights = (c / groups) * n * size * size;
    // kernel_area = size*size

    if (i < nweights)
    {

        if (stage_id == 0) {
            // simple copy
            for (int x = 0; x < kernel_size; ++x) {
                for (int y = 0; y < kernel_size; ++y) {
                    weight_deform_gpu[x + y*kernel_size + i] = src_weight_gpu[x + y*kernel_size + i];
                }
            }
        }
        else if (stage_id > 0)
        {
            if (stage_id == 1) scale = 0.65;
            else if (stage_id == 2) scale = 0.8;
            else if (stage_id == 3) scale = 1.3;

            if (reverse) scale = 1 / scale;

            const int x_c = kernel_size / 2;
            const int y_c = kernel_size / 2;

            float dropout_sum = 0;
            (void)dropout_sum;   /* -Wunused */

            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    // Xsource = x_c + (x_d - x_c) / scale
                    // Ysource = y_c + (y_d - y_c) / scale

                    float x_s = x_c + (x - x_c) / scale;
                    float y_s = y_c + (y - y_c) / scale;

                    int x_0 = floorf(x_s);   // round down
                    int x_1 = ceilf(x_s);    // round up
                    if (x_0 == x_1) x_1 = x_0 + 1;
                    int y_0 = floorf(y_s);
                    int y_1 = ceilf(y_s);
                    if (y_0 == y_1) y_1 = y_0 + 1;

                    float c_x_0 = x_1 - x_s;
                    float c_x_1 = x_s - x_0;
                    float c_y_0 = y_1 - y_s;
                    float c_y_1 = y_s - y_0;

                    float val = 0;
                    if (x_0 >= 0 && x_0 < kernel_size && y_0 >= 0 && y_0 < kernel_size) val += src_weight_gpu[x_0 + y_0*kernel_size + i] * c_x_0 * c_y_0;
                    else dropout_sum += c_x_0 * c_y_0;

                    if (x_1 >= 0 && x_1 < kernel_size && y_0 >= 0 && y_0 < kernel_size) val += src_weight_gpu[x_1 + y_0*kernel_size + i] * c_x_1 * c_y_0;
                    else dropout_sum += c_x_1 * c_y_0;

                    if (x_0 >= 0 && x_0 < kernel_size && y_1 >= 0 && y_1 < kernel_size) val += src_weight_gpu[x_0 + y_1*kernel_size + i] * c_x_0 * c_y_1;
                    else dropout_sum += c_x_0 * c_y_1;

                    if (x_1 >= 0 && x_1 < kernel_size && y_1 >= 0 && y_1 < kernel_size) val += src_weight_gpu[x_1 + y_1*kernel_size + i] * c_x_1 * c_y_1;
                    else dropout_sum += c_x_1 * c_y_1;

                    weight_deform_gpu[x + y*kernel_size + i] = val;
                }
            }

            // compensate for dropped items
            //const float coef = (kernel_size*kernel_size) / (kernel_size*kernel_size - dropout_sum);
            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    weight_deform_gpu[x + y*kernel_size + i] /= scale;// *= coef;
                }
            }
        }
    }
}


void stretch_weights_cpu(const float *src_weight_gpu, float *weight_deform_gpu, int nweights, int n, int size, float scale, int reverse)
{
    const int kernel_area = size*size;
    const int block_size = BLOCK;
    const int num_blocks = get_number_of_blocks(nweights / kernel_area, block_size);
    { int index; for (index = 0; index < num_blocks*block_size; ++index) stretch_weights_kernel_cpu(src_weight_gpu, weight_deform_gpu, nweights, n, size, scale, reverse, index); }

    
}



static void sway_and_flip_weights_kernel_cpu(const float *src_weight_gpu, float *weight_deform_gpu, int nweights, int n, int kernel_size, int angle, int reverse, const int index)
{
    const int kernel_area = kernel_size * kernel_size;
    const int i = index * kernel_area;

    const int stage_step = (nweights / kernel_area) / 4;  // 4 stages
    const int stage_id = index / stage_step;

    // nweights = (c / groups) * n * size * size;
    // kernel_area = size*size

    if (i < nweights)
    {

        if (stage_id == 0) {
            // simple copy
            for (int x = 0; x < kernel_size; ++x) {
                for (int y = 0; y < kernel_size; ++y) {
                    weight_deform_gpu[x + y*kernel_size + i] = src_weight_gpu[x + y*kernel_size + i];
                }
            }
        }
        else if (stage_id == 1 || stage_id == 2)
        {
            // rotate left or right
            if (stage_id == 2) angle = -angle;
            if (reverse) angle = -angle;

            const float cos_a = cosf(angle * 3.14159265 / 180);
            const float sin_a = sinf(angle * 3.14159265 / 180);
            const int x_c = kernel_size / 2;
            const int y_c = kernel_size / 2;

            float dropout_sum = 0;

            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    // Xsource = x*cos(alpha) + y*sin(alpha)
                    // Ysource = -x*sin(alpha) + y*cos(alpha)

                    float x_s = x_c + (x - x_c)*cos_a + (y - y_c)*sin_a;
                    float y_s = y_c - (x - x_c)*sin_a + (y - y_c)*cos_a;

                    int x_0 = floorf(x_s);   // round down
                    int x_1 = ceilf(x_s);    // round up
                    if (x_0 == x_1) x_1 = x_0 + 1;
                    int y_0 = floorf(y_s);
                    int y_1 = ceilf(y_s);
                    if (y_0 == y_1) y_1 = y_0 + 1;

                    float c_x_0 = x_1 - x_s;
                    float c_x_1 = x_s - x_0;
                    float c_y_0 = y_1 - y_s;
                    float c_y_1 = y_s - y_0;

                    float val = 0;
                    if (x_0 >= 0 && x_0 < kernel_size && y_0 >= 0 && y_0 < kernel_size) val += src_weight_gpu[x_0 + y_0*kernel_size + i] * c_x_0 * c_y_0;
                    else dropout_sum += c_x_0 * c_y_0;

                    if (x_1 >= 0 && x_1 < kernel_size && y_0 >= 0 && y_0 < kernel_size) val += src_weight_gpu[x_1 + y_0*kernel_size + i] * c_x_1 * c_y_0;
                    else dropout_sum += c_x_1 * c_y_0;

                    if (x_0 >= 0 && x_0 < kernel_size && y_1 >= 0 && y_1 < kernel_size) val += src_weight_gpu[x_0 + y_1*kernel_size + i] * c_x_0 * c_y_1;
                    else dropout_sum += c_x_0 * c_y_1;

                    if (x_1 >= 0 && x_1 < kernel_size && y_1 >= 0 && y_1 < kernel_size) val += src_weight_gpu[x_1 + y_1*kernel_size + i] * c_x_1 * c_y_1;
                    else dropout_sum += c_x_1 * c_y_1;

                    weight_deform_gpu[x + y*kernel_size + i] = val;
                }
            }

            // compensate for dropped items
            const float coef = (kernel_size*kernel_size) / (kernel_size*kernel_size - dropout_sum);
            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    weight_deform_gpu[x + y*kernel_size + i] *= coef;
                }
            }
        }
        else if (stage_id == 3)
        {
            // flip
            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    weight_deform_gpu[(kernel_size - x - 1) + y*kernel_size + i] = src_weight_gpu[x + y*kernel_size + i];
                }
            }
        }
    }
}


void sway_and_flip_weights_cpu(const float *src_weight_gpu, float *weight_deform_gpu, int nweights, int n, int size, int angle, int reverse)
{
    const int kernel_area = size*size;
    const int block_size = BLOCK;
    const int num_blocks = get_number_of_blocks(nweights / kernel_area, block_size);
    { int index; for (index = 0; index < num_blocks*block_size; ++index) sway_and_flip_weights_kernel_cpu(src_weight_gpu, weight_deform_gpu, nweights, n, size, angle, reverse, index); }

    
}







static void rotate_weights_kernel_cpu(const float *src_weight_gpu, float *weight_deform_gpu, int nweights, int n, int kernel_size, int reverse, const int index)
{
    const int kernel_area = kernel_size * kernel_size;
    const int i = index * kernel_area;

    const int stage_step = (nweights / kernel_area) / 4;  // 4 stages
    const int stage_id = index / stage_step;

    // nweights = (c / groups) * n * size * size;
    // kernel_area = size*size

    if (i < nweights)
    {

        if (stage_id == 0) {
            // simple copy
            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    const int src_i = x + y*kernel_size + i;
                    const int dst_i = x + y*kernel_size + i;
                    if (reverse) weight_deform_gpu[src_i] = src_weight_gpu[dst_i];
                    else weight_deform_gpu[dst_i] = src_weight_gpu[src_i];
                }
            }
        }
        else if (stage_id == 1)
        {
            // 90 degree clockwise rotation - 1
            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    const int src_i = x + y*kernel_size + i;
                    const int dst_i = (kernel_size - 1 - y) + x*kernel_size + i;
                    if (reverse) weight_deform_gpu[src_i] = src_weight_gpu[dst_i];
                    else weight_deform_gpu[dst_i] = src_weight_gpu[src_i];
                }
            }
        }
        else if (stage_id == 2)
        {
            // 180 degree clockwise rotation - 2
            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    const int src_i = x + y*kernel_size + i;
                    const int dst_i = (kernel_size - 1 - x) + (kernel_size - 1 - y)*kernel_size + i;
                    if (reverse) weight_deform_gpu[src_i] = src_weight_gpu[dst_i];
                    else weight_deform_gpu[dst_i] = src_weight_gpu[src_i];
                }
            }
        }
        else if (stage_id == 3)
        {
            // 270 degree clockwise rotation - 3
            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    const int src_i = x + y*kernel_size + i;
                    const int dst_i = y + (kernel_size - 1 - x)*kernel_size + i;
                    if (reverse) weight_deform_gpu[src_i] = src_weight_gpu[dst_i];
                    else weight_deform_gpu[dst_i] = src_weight_gpu[src_i];
                }
            }
        }
    }
}


void rotate_weights_cpu(const float *src_weight_gpu, float *weight_deform_gpu, int nweights, int n, int size, int reverse)
{
    const int kernel_area = size*size;
    const int block_size = BLOCK;
    const int num_blocks = get_number_of_blocks(nweights / kernel_area, block_size);
    { int index; for (index = 0; index < num_blocks*block_size; ++index) rotate_weights_kernel_cpu(src_weight_gpu, weight_deform_gpu, nweights, n, size, reverse, index); }

    
}



static void stretch_sway_flip_weights_kernel_cpu(const float *src_weight_gpu, float *weight_deform_gpu, int nweights, int n, int kernel_size, float angle, int reverse, const int index)
{
    const int kernel_area = kernel_size * kernel_size;
    const int i = index * kernel_area;

    const int stage_step = (nweights / kernel_area) / 8;  // 8 stages
    const int stage_id = index / stage_step;

    // nweights = (c / groups) * n * size * size;
    // kernel_area = size*size

    if (i < nweights)
    {

        if (stage_id == 0) {
            // simple copy
            for (int x = 0; x < kernel_size; ++x) {
                for (int y = 0; y < kernel_size; ++y) {
                    weight_deform_gpu[x + y*kernel_size + i] = src_weight_gpu[x + y*kernel_size + i];
                }
            }
        }
        else if (stage_id == 1 || stage_id == 2 || stage_id == 3 || stage_id == 4)
        {
            float scale = 0.5;
            if (stage_id == 1) scale = 0.65;
            else if (stage_id == 2) scale = 0.8;
            else if (stage_id == 3) scale = 1.2;
            else if (stage_id == 4) scale = 1.4;

            if (reverse) scale = 1 / scale;

            const int x_c = kernel_size / 2;
            const int y_c = kernel_size / 2;

            float dropout_sum = 0;
            (void)dropout_sum;   /* -Wunused */

            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    // Xsource = x_c + (x_d - x_c) / scale
                    // Ysource = y_c + (y_d - y_c) / scale

                    float x_s = x_c + (x - x_c) / scale;
                    float y_s = y_c + (y - y_c) / scale;

                    int x_0 = floorf(x_s);   // round down
                    int x_1 = ceilf(x_s);    // round up
                    if (x_0 == x_1) x_1 = x_0 + 1;
                    int y_0 = floorf(y_s);
                    int y_1 = ceilf(y_s);
                    if (y_0 == y_1) y_1 = y_0 + 1;

                    float c_x_0 = x_1 - x_s;
                    float c_x_1 = x_s - x_0;
                    float c_y_0 = y_1 - y_s;
                    float c_y_1 = y_s - y_0;

                    float val = 0;
                    if (x_0 >= 0 && x_0 < kernel_size && y_0 >= 0 && y_0 < kernel_size) val += src_weight_gpu[x_0 + y_0*kernel_size + i] * c_x_0 * c_y_0;
                    else dropout_sum += c_x_0 * c_y_0;

                    if (x_1 >= 0 && x_1 < kernel_size && y_0 >= 0 && y_0 < kernel_size) val += src_weight_gpu[x_1 + y_0*kernel_size + i] * c_x_1 * c_y_0;
                    else dropout_sum += c_x_1 * c_y_0;

                    if (x_0 >= 0 && x_0 < kernel_size && y_1 >= 0 && y_1 < kernel_size) val += src_weight_gpu[x_0 + y_1*kernel_size + i] * c_x_0 * c_y_1;
                    else dropout_sum += c_x_0 * c_y_1;

                    if (x_1 >= 0 && x_1 < kernel_size && y_1 >= 0 && y_1 < kernel_size) val += src_weight_gpu[x_1 + y_1*kernel_size + i] * c_x_1 * c_y_1;
                    else dropout_sum += c_x_1 * c_y_1;

                    weight_deform_gpu[x + y*kernel_size + i] = val;
                }
            }

            // compensate for dropped items
            //const float coef = (kernel_size*kernel_size) / (kernel_size*kernel_size - dropout_sum);
            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    if(scale > 1)
                        weight_deform_gpu[x + y*kernel_size + i] /= scale;// *= coef;
                }
            }
        }
        else if (stage_id == 5 || stage_id == 6)
        {
            // rotate left or right
            if (stage_id == 6) angle = -angle;
            if (reverse) angle = -angle;

            const float cos_a = cosf(angle * 3.14159265 / 180);
            const float sin_a = sinf(angle * 3.14159265 / 180);
            const int x_c = kernel_size / 2;
            const int y_c = kernel_size / 2;

            float dropout_sum = 0;

            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    // Xsource = x*cos(alpha) + y*sin(alpha)
                    // Ysource = -x*sin(alpha) + y*cos(alpha)

                    float x_s = x_c + (x - x_c)*cos_a + (y - y_c)*sin_a;
                    float y_s = y_c - (x - x_c)*sin_a + (y - y_c)*cos_a;

                    int x_0 = floorf(x_s);   // round down
                    int x_1 = ceilf(x_s);    // round up
                    if (x_0 == x_1) x_1 = x_0 + 1;
                    int y_0 = floorf(y_s);
                    int y_1 = ceilf(y_s);
                    if (y_0 == y_1) y_1 = y_0 + 1;

                    float c_x_0 = x_1 - x_s;
                    float c_x_1 = x_s - x_0;
                    float c_y_0 = y_1 - y_s;
                    float c_y_1 = y_s - y_0;

                    float val = 0;
                    if (x_0 >= 0 && x_0 < kernel_size && y_0 >= 0 && y_0 < kernel_size) val += src_weight_gpu[x_0 + y_0*kernel_size + i] * c_x_0 * c_y_0;
                    else dropout_sum += c_x_0 * c_y_0;

                    if (x_1 >= 0 && x_1 < kernel_size && y_0 >= 0 && y_0 < kernel_size) val += src_weight_gpu[x_1 + y_0*kernel_size + i] * c_x_1 * c_y_0;
                    else dropout_sum += c_x_1 * c_y_0;

                    if (x_0 >= 0 && x_0 < kernel_size && y_1 >= 0 && y_1 < kernel_size) val += src_weight_gpu[x_0 + y_1*kernel_size + i] * c_x_0 * c_y_1;
                    else dropout_sum += c_x_0 * c_y_1;

                    if (x_1 >= 0 && x_1 < kernel_size && y_1 >= 0 && y_1 < kernel_size) val += src_weight_gpu[x_1 + y_1*kernel_size + i] * c_x_1 * c_y_1;
                    else dropout_sum += c_x_1 * c_y_1;

                    weight_deform_gpu[x + y*kernel_size + i] = val;
                }
            }

            // compensate for dropped items
            const float coef = (kernel_size*kernel_size) / (kernel_size*kernel_size - dropout_sum);
            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    weight_deform_gpu[x + y*kernel_size + i] *= coef;
                }
            }
        }
        else if (stage_id == 7)
        {
            // flip
            for (int y = 0; y < kernel_size; ++y) {
                for (int x = 0; x < kernel_size; ++x) {
                    weight_deform_gpu[(kernel_size - x - 1) + y*kernel_size + i] = src_weight_gpu[x + y*kernel_size + i];
                }
            }
        }
    }
}


void stretch_sway_flip_weights_cpu(const float *src_weight_gpu, float *weight_deform_gpu, int nweights, int n, int size, int angle, int reverse)
{
    const int kernel_area = size*size;
    const int block_size = BLOCK;
    const int num_blocks = get_number_of_blocks(nweights / kernel_area, block_size);
    { int index; for (index = 0; index < num_blocks*block_size; ++index) stretch_sway_flip_weights_kernel_cpu(src_weight_gpu, weight_deform_gpu, nweights, n, size, angle, reverse, index); }

    
}



static void reduce_and_expand_array_kernel_cpu(const float *src_gpu, float *dst_gpu, int current_size, int groups, const int index)
{

    if (index < current_size) {
        float val = 0;
        for (int i = 0; i < groups; ++i) {
            val += src_gpu[index + i*current_size];
        }
        for (int i = 0; i < groups; ++i) {
            dst_gpu[index + i*current_size] = val / groups;
        }
    }
}

void reduce_and_expand_array_cpu(const float *src_gpu, float *dst_gpu, int size, int groups)
{
    const int current_size = size / groups;
    const int block_size = BLOCK;
    const int num_blocks = get_number_of_blocks(current_size, block_size);
    { int index; for (index = 0; index < num_blocks*block_size; ++index) reduce_and_expand_array_kernel_cpu(src_gpu, dst_gpu, current_size, groups, index); }

    
}



static void expand_array_kernel_cpu(const float *src_gpu, float *dst_gpu, int current_size, int groups, const int index)
{

    if (index < current_size) {
        for (int i = 0; i < groups; ++i) {
            dst_gpu[index + i*current_size] = src_gpu[index];
        }
    }
}

void expand_array_cpu(const float *src_gpu, float *dst_gpu, int size, int groups)
{
    const int current_size = size / groups;
    const int block_size = BLOCK;
    const int num_blocks = get_number_of_blocks(current_size, block_size);
    { int index; for (index = 0; index < num_blocks*block_size; ++index) expand_array_kernel_cpu(src_gpu, dst_gpu, current_size, groups, index); }

    
}



static void mult_inverse_array_kernel_cpu(const float *src_gpu, float *dst_gpu, int size, const float eps,
    float divider, const float clip, const float abs_add, const int index)
{

    if (index < size) {
        float val = src_gpu[index];
        float sign = (val < 0) ? -1 : 1;
        // eps = 1 by default
        // eps = 2 - lower delta
        // eps = 0 - higher delta (linear)
        // eps = -1 - high delta (inverse number)
        // = (abs(x)*10+1)^(-1)
        float unsigned_val = powf(fabs(val)*10 + abs_add, eps);
        unsigned_val = unsigned_val / divider;
        if (unsigned_val > clip && clip != 0.0) unsigned_val = clip;
        if (dn_isnan(unsigned_val) || dn_isinf(unsigned_val)) unsigned_val = 0;
        dst_gpu[index] = unsigned_val * sign;
    }
}

void mult_inverse_array_cpu(const float *src_gpu, float *dst_gpu, int size, float eps, float divider, float clip, float abs_add)
{
    const int block_size = BLOCK;
    const int num_blocks = get_number_of_blocks(size, block_size);
    { int index; for (index = 0; index < num_blocks*block_size; ++index) mult_inverse_array_kernel_cpu(src_gpu, dst_gpu, size, eps, divider, clip, abs_add, index); }

    
}



