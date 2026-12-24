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
)CLC";
