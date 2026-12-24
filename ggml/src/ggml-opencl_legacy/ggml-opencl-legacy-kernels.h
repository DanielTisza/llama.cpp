#pragma once

static const char * OCL_LEGACY_KERNELS_SRC = R"CLC(
#pragma OPENCL EXTENSION cl_khr_byte_addressable_store : enable

inline float f16_to_f32(ushort h) {
    uint sign = ((uint)(h & 0x8000u)) << 16;
    uint exp  = (h >> 10) & 0x1Fu;
    uint mant = h & 0x03FFu;
    uint f;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return as_float(f);
}

__kernel void mul_mat_q4_0_f32_gemv(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02,
    ulong nb01, ulong nb02, ulong nb03,
    ulong nb12, ulong nb13,
    ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m   = get_group_id(0);
    int i12 = get_group_id(1);
    int i13 = get_group_id(2);
    int lid = get_local_id(0);

    if (m >= ne01) return;

    int i02 = i12 / r2;
    int i03 = i13 / r3;

    __global const uchar * row_ptr = src0_base + src0_off + (ulong)m * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03;
    __global const float * x_ptr   = (__global const float *)(src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    int num_blocks = ne00 >> 5;
    float sum = 0.0f;

    for (int b = lid; b < num_blocks; b += 64) {
        __global const uchar * blk = row_ptr + (ulong)b * 18ul;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_to_f32(d_bits);

        __global const uchar * qs = blk + 2;
        __global const float * xb = x_ptr + (b << 5);

        float4 acc = (float4)(0.0f);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int off = j << 2;
            uchar4 qv = vload4(0, qs + off);

            float4 q_lo = convert_float4(qv & (uchar4)(0x0Fu)) - (float4)(8.0f);
            float4 q_hi = convert_float4(qv >> 4)              - (float4)(8.0f);

            float4 x_lo = vload4(0, xb + off);
            float4 x_hi = vload4(0, xb + 16 + off);

            acc = fma(q_lo, x_lo, acc);
            acc = fma(q_hi, x_hi, acc);
        }

        sum += d * (acc.x + acc.y + acc.z + acc.w);
    }

    __local float lsum[64];
    lsum[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < 32) lsum[lid] += lsum[lid + 32];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) lsum[lid] += lsum[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 8)  lsum[lid] += lsum[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 4)  lsum[lid] += lsum[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 2)  lsum[lid] += lsum[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        __global float * dst_ptr = (__global float *)(dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3);
        dst_ptr[m] = lsum[0] + lsum[1];
    }
}

__kernel void mul_mat_q4_0_f32_gemm(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02, int ne11, int ne12,
    ulong nb01, ulong nb02, ulong nb03,
    ulong nb11, ulong nb12, ulong nb13,
    ulong nb1,  ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m = get_global_id(0);
    int n = get_global_id(1);
    int z = get_global_id(2);

    if (m >= ne01 || n >= ne11) return;

    int i12 = z % ne12;
    int i13 = z / ne12;
    int i02 = i12 / r2;
    int i03 = i13 / r3;

    __global const uchar * row_ptr = src0_base + src0_off + (ulong)m * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03;
    __global const float * col_ptr = (__global const float *)(src1_base + src1_off + (ulong)n * nb11 + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    int num_blocks = ne00 >> 5;
    float sum = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
        __global const uchar * blk = row_ptr + (ulong)b * 18ul;
        ushort d_bits = (ushort)blk[0] | ((ushort)blk[1] << 8);
        float d = f16_to_f32(d_bits);

        __global const uchar * qs = blk + 2;
        __global const float * xb = col_ptr + (b << 5);

        float4 acc = (float4)(0.0f);

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int off = j << 2;
            uchar4 qv = vload4(0, qs + off);

            float4 q_lo = convert_float4(qv & (uchar4)(0x0Fu)) - (float4)(8.0f);
            float4 q_hi = convert_float4(qv >> 4)              - (float4)(8.0f);

            float4 x_lo = vload4(0, xb + off);
            float4 x_hi = vload4(0, xb + 16 + off);

            acc = fma(q_lo, x_lo, acc);
            acc = fma(q_hi, x_hi, acc);
        }

        sum += d * (acc.x + acc.y + acc.z + acc.w);
    }

    __global float * dst_ptr = (__global float *)(dst_base + dst_off + (ulong)n * nb1 + (ulong)i12 * nb2 + (ulong)i13 * nb3);
    dst_ptr[m] = sum;
}

__kernel void mul_mat_f32_f32_gemv(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02,
    ulong nb01, ulong nb02, ulong nb03,
    ulong nb12, ulong nb13,
    ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m   = get_group_id(0);
    int i12 = get_group_id(1);
    int i13 = get_group_id(2);
    int lid = get_local_id(0);

    if (m >= ne01) return;

    int i02 = i12 / r2;
    int i03 = i13 / r3;

    __global const float * row_ptr = (__global const float *)(src0_base + src0_off + (ulong)m * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03);
    __global const float * x_ptr   = (__global const float *)(src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    int k4 = ne00 >> 2;
    float4 acc = (float4)(0.0f);

    for (int k = lid; k < k4; k += 64) {
        float4 a = vload4(k, row_ptr);
        float4 b = vload4(k, x_ptr);
        acc = fma(a, b, acc);
    }

    float sum = acc.x + acc.y + acc.z + acc.w;

    for (int k = (k4 << 2) + lid; k < ne00; k += 64) {
        sum += row_ptr[k] * x_ptr[k];
    }

    __local float lsum[64];
    lsum[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < 32) lsum[lid] += lsum[lid + 32];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) lsum[lid] += lsum[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 8)  lsum[lid] += lsum[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 4)  lsum[lid] += lsum[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 2)  lsum[lid] += lsum[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0) {
        __global float * dst_ptr = (__global float *)(dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3);
        dst_ptr[m] = lsum[0] + lsum[1];
    }
}

__kernel void mul_mat_f32_f32_gemm(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02, int ne11, int ne12,
    ulong nb01, ulong nb02, ulong nb03,
    ulong nb11, ulong nb12, ulong nb13,
    ulong nb1,  ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m = get_global_id(0);
    int n = get_global_id(1);
    int z = get_global_id(2);

    if (m >= ne01 || n >= ne11) return;

    int i12 = z % ne12;
    int i13 = z / ne12;
    int i02 = i12 / r2;
    int i03 = i13 / r3;

    __global const float * row_ptr = (__global const float *)(src0_base + src0_off + (ulong)m * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03);
    __global const float * col_ptr = (__global const float *)(src1_base + src1_off + (ulong)n * nb11 + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    int k4 = ne00 >> 2;
    float4 acc = (float4)(0.0f);

    for (int k = 0; k < k4; k++) {
        float4 a = vload4(k, row_ptr);
        float4 b = vload4(k, col_ptr);
        acc = fma(a, b, acc);
    }

    float sum = acc.x + acc.y + acc.z + acc.w;

    for (int k = (k4 << 2); k < ne00; k++) {
        sum += row_ptr[k] * col_ptr[k];
    }

    __global float * dst_ptr = (__global float *)(dst_base + dst_off + (ulong)n * nb1 + (ulong)i12 * nb2 + (ulong)i13 * nb3);
    dst_ptr[m] = sum;
}

__kernel void op_add_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02, int ne03,
    ulong nb00, ulong nb01, ulong nb02, ulong nb03,
    int ne10, int ne11, int ne12, int ne13,
    ulong nb10, ulong nb11, ulong nb12, ulong nb13,
    ulong nb0,  ulong nb1,  ulong nb2,  ulong nb3)
{
    int idx = get_global_id(0);
    int total = ne00 * ne01 * ne02 * ne03;
    if (idx >= total) return;

    int i0 = idx % ne00;
    int t1 = idx / ne00;
    int i1 = t1 % ne01;
    int t2 = t1 / ne01;
    int i2 = t2 % ne02;
    int i3 = t2 / ne02;

    int j0 = i0 % ne10;
    int j1 = i1 % ne11;
    int j2 = i2 % ne12;
    int j3 = i3 % ne13;

    float a = *(__global const float *)(src0_base + src0_off + (ulong)i0*nb00 + (ulong)i1*nb01 + (ulong)i2*nb02 + (ulong)i3*nb03);
    float b = *(__global const float *)(src1_base + src1_off + (ulong)j0*nb10 + (ulong)j1*nb11 + (ulong)j2*nb12 + (ulong)j3*nb13);
    *(__global float *)(dst_base + dst_off + (ulong)i0*nb0 + (ulong)i1*nb1 + (ulong)i2*nb2 + (ulong)i3*nb3) = a + b;
}

__kernel void op_mul_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02, int ne03,
    ulong nb00, ulong nb01, ulong nb02, ulong nb03,
    int ne10, int ne11, int ne12, int ne13,
    ulong nb10, ulong nb11, ulong nb12, ulong nb13,
    ulong nb0,  ulong nb1,  ulong nb2,  ulong nb3)
{
    int idx = get_global_id(0);
    int total = ne00 * ne01 * ne02 * ne03;
    if (idx >= total) return;

    int i0 = idx % ne00;
    int t1 = idx / ne00;
    int i1 = t1 % ne01;
    int t2 = t1 / ne01;
    int i2 = t2 % ne02;
    int i3 = t2 / ne02;

    int j0 = i0 % ne10;
    int j1 = i1 % ne11;
    int j2 = i2 % ne12;
    int j3 = i3 % ne13;

    float a = *(__global const float *)(src0_base + src0_off + (ulong)i0*nb00 + (ulong)i1*nb01 + (ulong)i2*nb02 + (ulong)i3*nb03);
    float b = *(__global const float *)(src1_base + src1_off + (ulong)j0*nb10 + (ulong)j1*nb11 + (ulong)j2*nb12 + (ulong)j3*nb13);
    *(__global float *)(dst_base + dst_off + (ulong)i0*nb0 + (ulong)i1*nb1 + (ulong)i2*nb2 + (ulong)i3*nb3) = a * b;
}

__kernel void op_scale_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global       uchar * dst_base,  ulong dst_off,
    int total, float scale)
{
    int idx = get_global_id(0);
    if (idx >= total) return;
    __global const float * sp = (__global const float *)(src0_base + src0_off);
    __global       float * dp = (__global       float *)(dst_base  + dst_off);
    dp[idx] = sp[idx] * scale;
}

__kernel void op_gelu_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global       uchar * dst_base,  ulong dst_off,
    int total)
{
    int idx = get_global_id(0);
    if (idx >= total) return;
    __global const float * sp = (__global const float *)(src0_base + src0_off);
    __global       float * dp = (__global       float *)(dst_base  + dst_off);
    float x = sp[idx];
    float inner = 0.7978845608028654f * x * (1.0f + 0.044715f * x * x);
    dp[idx] = 0.5f * x * (1.0f + tanh(inner));
}

__kernel void op_rms_norm_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global       uchar * dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02,
    ulong nb01, ulong nb02, ulong nb03,
    ulong nb1,  ulong nb2,  ulong nb3,
    float eps)
{
    int row = get_global_id(0);
    int i1 = row % ne01;
    int t2 = row / ne01;
    int i2 = t2 % ne02;
    int i3 = t2 / ne02;

    __global const float * sp = (__global const float *)(src0_base + src0_off + (ulong)i1*nb01 + (ulong)i2*nb02 + (ulong)i3*nb03);
    __global       float * dp = (__global       float *)(dst_base  + dst_off  + (ulong)i1*nb1  + (ulong)i2*nb2  + (ulong)i3*nb3);

    float sum_sq = 0.0f;
    for (int i = 0; i < ne00; i++) {
        float v = sp[i];
        sum_sq = fma(v, v, sum_sq);
    }
    float scale = rsqrt(sum_sq / (float)ne00 + eps);
    for (int i = 0; i < ne00; i++) {
        dp[i] = sp[i] * scale;
    }
}

__kernel void op_rope_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02, int ne03,
    ulong nb01, ulong nb02, ulong nb03,
    ulong nb1,  ulong nb2,  ulong nb3,
    int n_dims, int is_neox, float freq_base, float freq_scale)
{
    int pair = get_global_id(0);
    int row  = get_global_id(1);
    int half_dims = n_dims >> 1;
    if (pair >= half_dims) return;

    int i1 = row % ne01;
    int t2 = row / ne01;
    int i2 = t2 % ne02;
    int i3 = t2 / ne02;
    if (i3 >= ne03) return;

    __global const int * pos_ptr = (__global const int *)(src1_base + src1_off);
    float pos = (float)pos_ptr[i2];

    float exponent = -2.0f * (float)pair / (float)n_dims;
    float theta = pos * freq_scale * pow(freq_base, exponent);
    float cos_t = cos(theta);
    float sin_t = sin(theta);

    __global const float * sp = (__global const float *)(src0_base + src0_off + (ulong)i1*nb01 + (ulong)i2*nb02 + (ulong)i3*nb03);
    __global       float * dp = (__global       float *)(dst_base  + dst_off  + (ulong)i1*nb1  + (ulong)i2*nb2  + (ulong)i3*nb3);

    int idx0 = is_neox ? pair : (pair << 1);
    int idx1 = is_neox ? (pair + half_dims) : (idx0 + 1);

    float x0 = sp[idx0];
    float x1 = sp[idx1];
    dp[idx0] = x0 * cos_t - x1 * sin_t;
    dp[idx1] = x0 * sin_t + x1 * cos_t;

    if (pair == 0 && n_dims < ne00) {
        for (int k = n_dims; k < ne00; k++) {
            dp[k] = sp[k];
        }
    }
}

__kernel void op_soft_max_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int has_mask, int mask_is_f16,
    int ne00, int ne01, int ne02, int ne03,
    ulong nb01, ulong nb02, ulong nb03,
    int ne12, int ne13,
    ulong nb11, ulong nb12, ulong nb13,
    ulong nb1,  ulong nb2,  ulong nb3,
    float scale)
{
    int row = get_global_id(0);
    int i01 = row % ne01;
    int t2  = row / ne01;
    int i02 = t2 % ne02;
    int i03 = t2 / ne02;
    if (i03 >= ne03) return;

    __global const float * sp = (__global const float *)(src0_base + src0_off + (ulong)i01*nb01 + (ulong)i02*nb02 + (ulong)i03*nb03);
    __global       float * dp = (__global       float *)(dst_base  + dst_off  + (ulong)i01*nb1  + (ulong)i02*nb2  + (ulong)i03*nb3);

    int i12 = i02 % ne12;
    int i13 = i03 % ne13;
    __global const uchar * mp_raw = has_mask ? (src1_base + src1_off + (ulong)i01*nb11 + (ulong)i12*nb12 + (ulong)i13*nb13) : 0;

    float max_val = -INFINITY;
    for (int i = 0; i < ne00; i++) {
        float v = sp[i] * scale;
        if (has_mask) {
            if (mask_is_f16) {
                __global const ushort * mp16 = (__global const ushort *)mp_raw;
                v += f16_to_f32(mp16[i]);
            } else {
                __global const float * mp32 = (__global const float *)mp_raw;
                v += mp32[i];
            }
        }
        dp[i] = v;
        if (v > max_val) max_val = v;
    }

    float sum = 0.0f;
    for (int i = 0; i < ne00; i++) {
        float e = exp(dp[i] - max_val);
        dp[i] = e;
        sum += e;
    }

    float inv_sum = 1.0f / sum;
    for (int i = 0; i < ne00; i++) {
        dp[i] *= inv_sum;
    }
}

)CLC";
