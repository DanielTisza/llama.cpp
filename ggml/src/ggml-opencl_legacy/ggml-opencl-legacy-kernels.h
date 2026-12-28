#pragma once

static const char * OCL_LEGACY_KERNELS_SRC = R"CLC(
#pragma OPENCL EXTENSION cl_khr_byte_addressable_store : enable

inline ushort f32_to_f16(float val) {
    uint x = as_uint(val);
    uint sign = (x >> 16) & 0x8000u;
    int  exp  = ((int)((x >> 23) & 0xFFu)) - 127 + 15;
    uint mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) {
        if (exp < -10) return (ushort)sign;
        mant = (mant | 0x0400u) >> (1 - exp);
        return (ushort)(sign | mant);
    } else if (exp >= 31) {
        return (ushort)(sign | 0x7C00u | (mant ? 1u : 0u));
    }
    return (ushort)(sign | ((uint)exp << 10) | mant);
}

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



__kernel void mul_mat_q4_0_f32_gemm(
    __global const uchar * restrict src0_base, ulong src0_off,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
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

    __global const uchar * restrict row_ptr = src0_base + src0_off + (ulong)m * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03;
    __global const float * restrict x_ptr   = (__global const float * restrict)(src1_base + src1_off + (ulong)n * nb11 + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    int num_blocks = ne00 >> 5;
    float sum = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
        __global const uchar * restrict blk = row_ptr + (ulong)b * 18ul;
        float d = vload_half(0, (__global const half *)blk);
        __global const float * restrict xb = x_ptr + (b << 5);

        uchar16 q = vload16(0, blk + 2);
        uchar16 q_lo = q & (uchar16)(0x0Fu);
        uchar16 q_hi = q >> 4;

        float4 x0 = vload4(0, xb);
        float4 x1 = vload4(1, xb);
        float4 x2 = vload4(2, xb);
        float4 x3 = vload4(3, xb);
        float4 x4 = vload4(4, xb);
        float4 x5 = vload4(5, xb);
        float4 x6 = vload4(6, xb);
        float4 x7 = vload4(7, xb);

        float4 sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
        float sum_x = (sx.x + sx.y) + (sx.z + sx.w);

        float4 acc = (float4)(0.0f);
        acc = fma(convert_float4(q_lo.s0123), x0, acc);
        acc = fma(convert_float4(q_lo.s4567), x1, acc);
        acc = fma(convert_float4(q_lo.s89ab), x2, acc);
        acc = fma(convert_float4(q_lo.scdef), x3, acc);
        acc = fma(convert_float4(q_hi.s0123), x4, acc);
        acc = fma(convert_float4(q_hi.s4567), x5, acc);
        acc = fma(convert_float4(q_hi.s89ab), x6, acc);
        acc = fma(convert_float4(q_hi.scdef), x7, acc);

        float dot_qx = (acc.x + acc.y) + (acc.z + acc.w);
        sum = fma(d, dot_qx - 8.0f * sum_x, sum);
    }

    __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off + (ulong)n * nb1 + (ulong)i12 * nb2 + (ulong)i13 * nb3);
    dst_ptr[m] = sum;
}




inline float dot_q4_0_4uint(float d, uint q0, uint q1, uint q2, uint q3, __global const float * restrict xb) {
    uchar4 b0 = as_uchar4(q0);
    uchar4 b1 = as_uchar4(q1);
    uchar4 b2 = as_uchar4(q2);
    uchar4 b3 = as_uchar4(q3);

    float4 acc = (float4)(0.0f);
    acc = fma(convert_float4(b0 & (uchar4)(0x0Fu)) - (float4)(8.0f), vload4(0, xb),      acc);
    acc = fma(convert_float4(b0 >> 4)              - (float4)(8.0f), vload4(0, xb + 16), acc);
    acc = fma(convert_float4(b1 & (uchar4)(0x0Fu)) - (float4)(8.0f), vload4(0, xb + 4),  acc);
    acc = fma(convert_float4(b1 >> 4)              - (float4)(8.0f), vload4(0, xb + 20), acc);
    acc = fma(convert_float4(b2 & (uchar4)(0x0Fu)) - (float4)(8.0f), vload4(0, xb + 8),  acc);
    acc = fma(convert_float4(b2 >> 4)              - (float4)(8.0f), vload4(0, xb + 24), acc);
    acc = fma(convert_float4(b3 & (uchar4)(0x0Fu)) - (float4)(8.0f), vload4(0, xb + 12), acc);
    acc = fma(convert_float4(b3 >> 4)              - (float4)(8.0f), vload4(0, xb + 28), acc);
    return d * (acc.x + acc.y + acc.z + acc.w);
}





__kernel void mul_mat_q4_0_f32_gemv(
    __global const uchar * restrict src0_base, ulong src0_off,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02,
    ulong nb01, ulong nb02, ulong nb03,
    ulong nb12, ulong nb13,
    ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m   = get_global_id(0);
    int i12 = get_global_id(1);
    int i13 = get_global_id(2);
    if (m >= ne01) return;

    int i02 = i12 / r2;
    int i03 = i13 / r3;

    __global const uchar * restrict row_ptr = src0_base + src0_off + (ulong)m * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03;
    __global const float * restrict x_ptr   = (__global const float * restrict)(src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    int num_blocks = ne00 >> 5;
    float sum = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
        __global const uchar * restrict blk = row_ptr + (ulong)b * 18ul;
        float d = vload_half(0, (__global const half *)blk);
        __global const float * restrict xb = x_ptr + (b << 5);

        uchar16 q = vload16(0, blk + 2);
        uchar16 q_lo = q & (uchar16)(0x0Fu);
        uchar16 q_hi = q >> 4;

        float4 x0 = vload4(0, xb);
        float4 x1 = vload4(1, xb);
        float4 x2 = vload4(2, xb);
        float4 x3 = vload4(3, xb);
        float4 x4 = vload4(4, xb);
        float4 x5 = vload4(5, xb);
        float4 x6 = vload4(6, xb);
        float4 x7 = vload4(7, xb);

        float4 sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
        float sum_x = (sx.x + sx.y) + (sx.z + sx.w);

        float4 acc = (float4)(0.0f);
        acc = fma(convert_float4(q_lo.s0123), x0, acc);
        acc = fma(convert_float4(q_lo.s4567), x1, acc);
        acc = fma(convert_float4(q_lo.s89ab), x2, acc);
        acc = fma(convert_float4(q_lo.scdef), x3, acc);
        acc = fma(convert_float4(q_hi.s0123), x4, acc);
        acc = fma(convert_float4(q_hi.s4567), x5, acc);
        acc = fma(convert_float4(q_hi.s89ab), x6, acc);
        acc = fma(convert_float4(q_hi.scdef), x7, acc);

        float dot_qx = (acc.x + acc.y) + (acc.z + acc.w);
        sum = fma(d, dot_qx - 8.0f * sum_x, sum);
    }

    __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3);
    dst_ptr[m] = sum;
}



__kernel void mul_mat_q4_0_f32_gemv_1t_per_row(
    __global const uchar * restrict src0_base, ulong src0_off,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02,
    ulong nb01, ulong nb02, ulong nb03,
    ulong nb12, ulong nb13,
    ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m   = get_global_id(0);
    int i12 = get_global_id(1);
    int i13 = get_global_id(2);
    if (m >= ne01) return;

    int i02 = i12 / r2;
    int i03 = i13 / r3;

    __global const uchar * restrict row_ptr = src0_base + src0_off + (ulong)m * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03;
    __global const float * restrict x_ptr   = (__global const float * restrict)(src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    int num_blocks = ne00 >> 5;
    float sum = 0.0f;

    // All 64 threads in a wavefront process the SAME block b at the SAME time -> x_ptr is broadcast once!
    for (int b = 0; b < num_blocks; b++) {
        __global const uchar * restrict blk = row_ptr + (ulong)b * 18ul;
        float d = vload_half(0, (__global const half *)blk);
        __global const float * restrict xb = x_ptr + (b << 5);

        uchar16 q = vload16(0, blk + 2);
        uchar16 q_lo = q & (uchar16)(0x0Fu);
        uchar16 q_hi = q >> 4;

        float4 x0 = vload4(0, xb);
        float4 x1 = vload4(1, xb);
        float4 x2 = vload4(2, xb);
        float4 x3 = vload4(3, xb);
        float4 x4 = vload4(4, xb);
        float4 x5 = vload4(5, xb);
        float4 x6 = vload4(6, xb);
        float4 x7 = vload4(7, xb);

        float4 sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
        float sum_x = (sx.x + sx.y) + (sx.z + sx.w);

        float4 acc = (float4)(0.0f);
        acc = fma(convert_float4(q_lo.s0123), x0, acc);
        acc = fma(convert_float4(q_lo.s4567), x1, acc);
        acc = fma(convert_float4(q_lo.s89ab), x2, acc);
        acc = fma(convert_float4(q_lo.scdef), x3, acc);
        acc = fma(convert_float4(q_hi.s0123), x4, acc);
        acc = fma(convert_float4(q_hi.s4567), x5, acc);
        acc = fma(convert_float4(q_hi.s89ab), x6, acc);
        acc = fma(convert_float4(q_hi.scdef), x7, acc);

        float dot_qx = (acc.x + acc.y) + (acc.z + acc.w);
        sum = fma(d, dot_qx - 8.0f * sum_x, sum);
    }

    __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3);
    dst_ptr[m] = sum;
}




__kernel void mul_mat_q4_0_f32_gemv_coalesced(
    __global const uchar * restrict src0_base, ulong src0_off,
    ulong q_off, ulong slice_bytes,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01,
    ulong nb12, ulong nb13,
    ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m   = get_global_id(0);
    int i12 = get_global_id(1);
    int i13 = get_global_id(2);
    if (m >= ne01) return;

    int i02 = i12 / r2;
    __global const uchar  * restrict slice  = src0_base + src0_off + (ulong)i02 * slice_bytes;
    __global const ushort * restrict scales = (__global const ushort * restrict)(slice);
    __global const uint   * restrict quants = (__global const uint   * restrict)(slice + q_off);
    __global const float  * restrict x_ptr  = (__global const float  * restrict)(src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    const uint4 magic = (uint4)(0x4B000000u);
    const float4 bias = (float4)(8388616.0f); // 8388608.0f + 8.0f

    int num_blocks = ne00 >> 5;
    float sum = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
        int idx = b * ne01 + m;

        // Branchless FP16 -> FP32 scale unpack
        uint h = (uint)scales[idx];
        uint f = ((h & 0x8000u) << 16) | (((h & 0x7C00u) + 0x1C000u) << 13) | ((h & 0x03FFu) << 13);
        float d = (h & 0x7C00u) ? as_float(f) : 0.0f;

        uint4 q4 = vload4((size_t)idx, quants);

        // Expand 16 bytes (32 nibbles) into 8x uint4 without uchar4/convert_float4!
        uint4 q_lo = (uint4)(q4.x, q4.x >> 8, q4.x >> 16, q4.x >> 24) & (uint4)(0x0Fu);
        uint4 q_hi = (uint4)(q4.y, q4.y >> 8, q4.y >> 16, q4.y >> 24) & (uint4)(0x0Fu);
        uint4 q2_lo = (uint4)(q4.z, q4.z >> 8, q4.z >> 16, q4.z >> 24) & (uint4)(0x0Fu);
        uint4 q2_hi = (uint4)(q4.w, q4.w >> 8, q4.w >> 16, q4.w >> 24) & (uint4)(0x0Fu);

        uint4 u_lo = (uint4)(q4.x >> 4, q4.x >> 12, q4.x >> 20, q4.x >> 28) & (uint4)(0x0Fu);
        uint4 u_hi = (uint4)(q4.y >> 4, q4.y >> 12, q4.y >> 20, q4.y >> 28) & (uint4)(0x0Fu);
        uint4 u2_lo = (uint4)(q4.z >> 4, q4.z >> 12, q4.z >> 20, q4.z >> 28) & (uint4)(0x0Fu);
        uint4 u2_hi = (uint4)(q4.w >> 4, q4.w >> 12, q4.w >> 20, q4.w >> 28) & (uint4)(0x0Fu);

        __global const float * restrict xb = x_ptr + (b << 5);
        float4 acc = (float4)(0.0f);
        acc = fma(as_float4(magic | q_lo)  - bias, vload4(0, xb), acc);
        acc = fma(as_float4(magic | q_hi)  - bias, vload4(1, xb), acc);
        acc = fma(as_float4(magic | q2_lo) - bias, vload4(2, xb), acc);
        acc = fma(as_float4(magic | q2_hi) - bias, vload4(3, xb), acc);
        acc = fma(as_float4(magic | u_lo)  - bias, vload4(4, xb), acc);
        acc = fma(as_float4(magic | u_hi)  - bias, vload4(5, xb), acc);
        acc = fma(as_float4(magic | u2_lo) - bias, vload4(6, xb), acc);
        acc = fma(as_float4(magic | u2_hi) - bias, vload4(7, xb), acc);

        sum = fma(d, (acc.x + acc.y) + (acc.z + acc.w), sum);
    }

    __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3);
    dst_ptr[m] = sum;
}



inline float fast_f16_to_f32(ushort h) {
    uint s = ((uint)(h & 0x8000u)) << 16;
    uint e = (h >> 10) & 0x1Fu;
    uint m = h & 0x03FFu;
    if (e == 0u) return 0.0f; // subnormal scales in Q4_0 weights round to 0
    uint f = s | ((e + 112u) << 23) | (m << 13);
    return as_float(f);
}

__kernel void mul_mat_q4_0_f32_gemv_lds(
    __global const uchar * restrict src0_base, ulong src0_off,
    ulong q_off, ulong slice_bytes,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01,
    ulong nb12, ulong nb13,
    ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m   = get_global_id(0);
    int lid = get_local_id(0); // 0..255
    int i12 = get_global_id(1);
    int i13 = get_global_id(2);

    int i02 = i12 / r2;
    __global const uchar  * restrict slice  = src0_base + src0_off + (ulong)i02 * slice_bytes;
    __global const ushort * restrict scales = (__global const ushort * restrict)(slice);
    __global const uint   * restrict quants = (__global const uint   * restrict)(slice + q_off);
    __global const float  * restrict x_ptr  = (__global const float  * restrict)(src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    // Cache 256 floats (8 Q4_0 blocks = 1 KB) of x_ptr in fast on-chip LDS!
    __local float lx[256];

    int num_blocks = ne00 >> 5;
    float sum = 0.0f;

    for (int b_base = 0; b_base < num_blocks; b_base += 8) {
        int x_start = b_base << 5;
        int remain  = ne00 - x_start;

        // Cooperative coalesced load of up to 256 floats from global x_ptr into LDS
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < remain) {
            lx[lid] = x_ptr[x_start + lid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (m < ne01) {
            int b_end = min(b_base + 8, num_blocks);
            for (int b = b_base; b < b_end; b++) {
                int idx = b * ne01 + m;
                float d  = fast_f16_to_f32(scales[idx]);
                uint4 q4 = vload4((size_t)idx, quants);

                __local const float * xb = lx + ((b - b_base) << 5);
                float4 x0 = vload4(0, xb);
                float4 x1 = vload4(1, xb);
                float4 x2 = vload4(2, xb);
                float4 x3 = vload4(3, xb);
                float4 x4 = vload4(4, xb);
                float4 x5 = vload4(5, xb);
                float4 x6 = vload4(6, xb);
                float4 x7 = vload4(7, xb);

                float4 sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
                float sum_x = (sx.x + sx.y) + (sx.z + sx.w);

                uchar4 c0 = as_uchar4(q4.x);
                uchar4 c1 = as_uchar4(q4.y);
                uchar4 c2 = as_uchar4(q4.z);
                uchar4 c3 = as_uchar4(q4.w);

                float4 acc = (float4)(0.0f);
                acc = fma(convert_float4(c0 & (uchar4)(0x0Fu)), x0, acc);
                acc = fma(convert_float4(c1 & (uchar4)(0x0Fu)), x1, acc);
                acc = fma(convert_float4(c2 & (uchar4)(0x0Fu)), x2, acc);
                acc = fma(convert_float4(c3 & (uchar4)(0x0Fu)), x3, acc);
                acc = fma(convert_float4(c0 >> 4),              x4, acc);
                acc = fma(convert_float4(c1 >> 4),              x5, acc);
                acc = fma(convert_float4(c2 >> 4),              x6, acc);
                acc = fma(convert_float4(c3 >> 4),              x7, acc);

                float dot_qx = (acc.x + acc.y) + (acc.z + acc.w);
                sum = fma(d, dot_qx - 8.0f * sum_x, sum);
            }
        }
    }

    if (m < ne01) {
        __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3);
        dst_ptr[m] = sum;
    }
}


__kernel void mul_mat_q4_0_f32_gemm_coalesced(
    __global const uchar * restrict src0_base, ulong src0_off,
    ulong q_off, ulong slice_bytes,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01, int ne11, int ne12,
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

    __global const uchar * restrict slice  = src0_base + src0_off + (ulong)i02 * slice_bytes;
    __global const half  * restrict scales = (__global const half  * restrict)(slice);
    __global const uint  * restrict quants = (__global const uint  * restrict)(slice + q_off);
    __global const float * restrict x_ptr  = (__global const float * restrict)(src1_base + src1_off + (ulong)n * nb11 + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    int num_blocks = ne00 >> 5;
    float sum = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
        int idx = b * ne01 + m;
        float d  = vload_half(idx, scales);
        uint4 q4 = vload4((size_t)idx, quants);

        __global const float * restrict xb = x_ptr + (b << 5);
        float4 x0 = vload4(0, xb);
        float4 x1 = vload4(1, xb);
        float4 x2 = vload4(2, xb);
        float4 x3 = vload4(3, xb);
        float4 x4 = vload4(4, xb);
        float4 x5 = vload4(5, xb);
        float4 x6 = vload4(6, xb);
        float4 x7 = vload4(7, xb);

        float4 sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
        float sum_x = (sx.x + sx.y) + (sx.z + sx.w);

        uchar4 c0 = as_uchar4(q4.x);
        uchar4 c1 = as_uchar4(q4.y);
        uchar4 c2 = as_uchar4(q4.z);
        uchar4 c3 = as_uchar4(q4.w);

        float4 acc = (float4)(0.0f);
        acc = fma(convert_float4(c0 & (uchar4)(0x0Fu)), x0, acc);
        acc = fma(convert_float4(c1 & (uchar4)(0x0Fu)), x1, acc);
        acc = fma(convert_float4(c2 & (uchar4)(0x0Fu)), x2, acc);
        acc = fma(convert_float4(c3 & (uchar4)(0x0Fu)), x3, acc);
        acc = fma(convert_float4(c0 >> 4),              x4, acc);
        acc = fma(convert_float4(c1 >> 4),              x5, acc);
        acc = fma(convert_float4(c2 >> 4),              x6, acc);
        acc = fma(convert_float4(c3 >> 4),              x7, acc);

        float dot_qx = (acc.x + acc.y) + (acc.z + acc.w);
        sum = fma(d, dot_qx - 8.0f * sum_x, sum);
    }

    __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off + (ulong)n * nb1 + (ulong)i12 * nb2 + (ulong)i13 * nb3);
    dst_ptr[m] = sum;
}


__constant sampler_t q4_sampler = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;



__kernel void mul_mat_q4_0_f32_gemv_tex(
    __read_only image2d_t scales_img,
    __read_only image2d_t quants_img,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01,
    ulong nb12, ulong nb13,
    ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m   = get_global_id(0);
    int i12 = get_global_id(1);
    int i13 = get_global_id(2);
    if (m >= ne01) return;

    int i02 = i12 / r2;
    int num_blocks = ne00 >> 5;
    int y_base = i02 * num_blocks;

    __global const float * restrict x_ptr = (__global const float * restrict)(src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    const uint4 magic     = (uint4)(0x4B000000u);
    const uint4 shifts_lo = (uint4)(0u, 8u, 16u, 24u);
    const uint4 shifts_hi = (uint4)(4u, 12u, 20u, 28u);
    const uint4 mask0f    = (uint4)(0x0Fu);

    float sum = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
        int2 coord = (int2)(m, y_base + b);
        float d  = read_imagef(scales_img, q4_sampler, coord).x;
        uint4 q4 = read_imageui(quants_img, q4_sampler, coord);

        __global const float * restrict xb = x_ptr + (b << 5);
        float4 acc = (float4)(0.0f);
        float4 sx  = (float4)(0.0f);
        float4 xv;

        xv = vload4(0, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.x) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(1, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.y) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(2, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.z) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(3, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.w) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(4, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.x) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(5, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.y) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(6, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.z) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(7, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.w) >> shifts_hi) & mask0f)), xv, acc);

        float dot_q = (acc.x + acc.y) + (acc.z + acc.w);
        float sum_x = (sx.x  + sx.y)  + (sx.z  + sx.w);
        sum = fma(d, fma(-8388616.0f, sum_x, dot_q), sum);
    }

    __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3);
    dst_ptr[m] = sum;
}


__kernel void mul_mat_q4_0_f32_gemv_tex_dual(
    __read_only image2d_t scales_img0,
    __read_only image2d_t quants_img0,
    __read_only image2d_t scales_img1,
    __read_only image2d_t quants_img1,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst0_base, ulong dst0_off,
    __global       uchar * restrict dst1_base, ulong dst1_off,
    int ne00, int ne01)
{
    int m     = get_global_id(0);
    int which = get_global_id(1); // 0 = ffn_gate, 1 = ffn_up
    if (m >= ne01) return;

    int num_blocks = ne00 >> 5;
    __global const float * restrict x_ptr = (__global const float * restrict)(src1_base + src1_off);

    const uint4 magic     = (uint4)(0x4B000000u);
    const uint4 shifts_lo = (uint4)(0u, 8u, 16u, 24u);
    const uint4 shifts_hi = (uint4)(4u, 12u, 20u, 28u);
    const uint4 mask0f    = (uint4)(0x0Fu);

    float sum = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
        int2 coord = (int2)(m, b);
        float d  = (which == 0)
            ? read_imagef(scales_img0, q4_sampler, coord).x
            : read_imagef(scales_img1, q4_sampler, coord).x;
        uint4 q4 = (which == 0)
            ? read_imageui(quants_img0, q4_sampler, coord)
            : read_imageui(quants_img1, q4_sampler, coord);

        __global const float * restrict xb = x_ptr + (b << 5);
        float4 acc = (float4)(0.0f);
        float4 sx  = (float4)(0.0f);
        float4 xv;

        xv = vload4(0, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.x) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(1, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.y) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(2, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.z) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(3, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.w) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(4, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.x) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(5, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.y) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(6, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.z) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(7, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.w) >> shifts_hi) & mask0f)), xv, acc);

        float dot_q = (acc.x + acc.y) + (acc.z + acc.w);
        float sum_x = (sx.x  + sx.y)  + (sx.z  + sx.w);
        sum = fma(d, fma(-8388616.0f, sum_x, dot_q), sum);
    }

    __global float * restrict dst_ptr = (which == 0)
        ? (__global float * restrict)(dst0_base + dst0_off)
        : (__global float * restrict)(dst1_base + dst1_off);
    dst_ptr[m] = sum;
}


__kernel void mul_mat_q4_0_f32_gemv_tex_triple(
    __read_only image2d_t scales_img0, __read_only image2d_t quants_img0,
    __read_only image2d_t scales_img1, __read_only image2d_t quants_img1,
    __read_only image2d_t scales_img2, __read_only image2d_t quants_img2,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst0_base, ulong dst0_off,
    __global       uchar * restrict dst1_base, ulong dst1_off,
    __global       uchar * restrict dst2_base, ulong dst2_off,
    int ne00, int ne01_0, int ne01_1, int ne01_2)
{
    int gid = get_global_id(0);
    int total_rows = ne01_0 + ne01_1 + ne01_2;
    if (gid >= total_rows) return;

    int which;
    int m;
    if (gid < ne01_0) {
        which = 0;
        m = gid;
    } else if (gid < ne01_0 + ne01_1) {
        which = 1;
        m = gid - ne01_0;
    } else {
        which = 2;
        m = gid - (ne01_0 + ne01_1);
    }

    int num_blocks = ne00 >> 5;
    __global const float * restrict x_ptr = (__global const float * restrict)(src1_base + src1_off);

    const uint4 magic     = (uint4)(0x4B000000u);
    const uint4 shifts_lo = (uint4)(0u, 8u, 16u, 24u);
    const uint4 shifts_hi = (uint4)(4u, 12u, 20u, 28u);
    const uint4 mask0f    = (uint4)(0x0Fu);

    float sum = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
        int2 coord = (int2)(m, b);
        float d  = (which == 0) ? read_imagef(scales_img0, q4_sampler, coord).x
                 : (which == 1) ? read_imagef(scales_img1, q4_sampler, coord).x
                                : read_imagef(scales_img2, q4_sampler, coord).x;
        uint4 q4 = (which == 0) ? read_imageui(quants_img0, q4_sampler, coord)
                 : (which == 1) ? read_imageui(quants_img1, q4_sampler, coord)
                                : read_imageui(quants_img2, q4_sampler, coord);

        __global const float * restrict xb = x_ptr + (b << 5);
        float4 acc = (float4)(0.0f);
        float4 sx  = (float4)(0.0f);
        float4 xv;

        xv = vload4(0, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.x) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(1, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.y) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(2, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.z) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(3, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.w) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(4, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.x) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(5, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.y) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(6, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.z) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(7, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.w) >> shifts_hi) & mask0f)), xv, acc);

        float dot_q = (acc.x + acc.y) + (acc.z + acc.w);
        float sum_x = (sx.x  + sx.y)  + (sx.z  + sx.w);
        sum = fma(d, fma(-8388616.0f, sum_x, dot_q), sum);
    }

    __global float * restrict dst_ptr = (which == 0) ? (__global float * restrict)(dst0_base + dst0_off)
                                      : (which == 1) ? (__global float * restrict)(dst1_base + dst1_off)
                                                     : (__global float * restrict)(dst2_base + dst2_off);
    dst_ptr[m] = sum;
}


__kernel void mul_mat_q4_0_f32_gemv_tex_glu(
    __read_only image2d_t scales_gate, __read_only image2d_t quants_gate,
    __read_only image2d_t scales_up,   __read_only image2d_t quants_up,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01, int glu_op)
{
    int m = get_global_id(0);
    if (m >= ne01) return;

    int num_blocks = ne00 >> 5;
    __global const float * restrict x_ptr = (__global const float * restrict)(src1_base + src1_off);

    const uint4 magic     = (uint4)(0x4B000000u);
    const uint4 shifts_lo = (uint4)(0u, 8u, 16u, 24u);
    const uint4 shifts_hi = (uint4)(4u, 12u, 20u, 28u);
    const uint4 mask0f    = (uint4)(0x0Fu);

    // 1. Compute gate dot product
    float sum_gate = 0.0f;
    for (int b = 0; b < num_blocks; b++) {
        int2 coord = (int2)(m, b);
        float d  = read_imagef(scales_gate, q4_sampler, coord).x;
        uint4 q4 = read_imageui(quants_gate, q4_sampler, coord);

        __global const float * restrict xb = x_ptr + (b << 5);
        float4 acc = (float4)(0.0f);
        float4 sx  = (float4)(0.0f);
        float4 xv;

        xv = vload4(0, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.x) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(1, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.y) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(2, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.z) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(3, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.w) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(4, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.x) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(5, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.y) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(6, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.z) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(7, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.w) >> shifts_hi) & mask0f)), xv, acc);

        float dot_q = (acc.x + acc.y) + (acc.z + acc.w);
        float sum_x = (sx.x  + sx.y)  + (sx.z  + sx.w);
        sum_gate = fma(d, fma(-8388616.0f, sum_x, dot_q), sum_gate);
    }

    // 2. Compute up dot product (reuses the exact same acc/sx/xv registers -> zero VGPR increase!)
    float sum_up = 0.0f;
    for (int b = 0; b < num_blocks; b++) {
        int2 coord = (int2)(m, b);
        float d  = read_imagef(scales_up, q4_sampler, coord).x;
        uint4 q4 = read_imageui(quants_up, q4_sampler, coord);

        __global const float * restrict xb = x_ptr + (b << 5);
        float4 acc = (float4)(0.0f);
        float4 sx  = (float4)(0.0f);
        float4 xv;

        xv = vload4(0, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.x) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(1, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.y) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(2, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.z) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(3, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.w) >> shifts_lo) & mask0f)), xv, acc);
        xv = vload4(4, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.x) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(5, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.y) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(6, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.z) >> shifts_hi) & mask0f)), xv, acc);
        xv = vload4(7, xb); sx += xv; acc = fma(as_float4(magic | (((uint4)(q4.w) >> shifts_hi) & mask0f)), xv, acc);

        float dot_q = (acc.x + acc.y) + (acc.z + acc.w);
        float sum_x = (sx.x  + sx.y)  + (sx.z  + sx.w);
        sum_up = fma(d, fma(-8388616.0f, sum_x, dot_q), sum_up);
    }

    // 3. Apply GLU activation in-register and write final FFN hidden state
    float act;
    if (glu_op == 2) { // SWIGLU
        act = sum_gate / (1.0f + exp(-sum_gate));
    } else if (glu_op == 0) { // REGLU
        act = max(0.0f, sum_gate);
    } else if (glu_op == 3) { // GEGLU_ERF (used by Gemma 3)
        act = 0.5f * sum_gate * (1.0f + erf(sum_gate * 0.7071067811865475f));
    } else { // GEGLU / GEGLU_QUICK
        float inner = 0.7978845608028654f * sum_gate * (1.0f + 0.044715f * sum_gate * sum_gate);
        act = 0.5f * sum_gate * (1.0f + tanh(inner));
    }

    __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off);
    dst_ptr[m] = act * sum_up;
}





__kernel void mul_mat_q4_0_f32_gemm_tex(
    __read_only image2d_t scales_img,
    __read_only image2d_t quants_img,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01, int ne11, int ne12,
    ulong nb11, ulong nb12, ulong nb13,
    ulong nb1,  ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m      = get_global_id(0);
    int n_tile = get_global_id(1);
    int z      = get_global_id(2);
    int n0     = n_tile << 2;
    if (m >= ne01 || n0 >= ne11) return;

    int i12 = z % ne12;
    int i13 = z / ne12;
    int i02 = i12 / r2;
    int num_blocks = ne00 >> 5;
    int y_base = i02 * num_blocks;

    int rem = ne11 - n0;

	__global const uchar * restrict base_x = src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13;

    __global const float * restrict x_ptr0 = (__global const float * restrict)(base_x + (ulong)(n0 + 0) * nb11);
    __global const float * restrict x_ptr1 = (rem > 1) ? (__global const float * restrict)(base_x + (ulong)(n0 + 1) * nb11) : x_ptr0;
    __global const float * restrict x_ptr2 = (rem > 2) ? (__global const float * restrict)(base_x + (ulong)(n0 + 2) * nb11) : x_ptr0;
    __global const float * restrict x_ptr3 = (rem > 3) ? (__global const float * restrict)(base_x + (ulong)(n0 + 3) * nb11) : x_ptr0;

    const uint4 magic     = (uint4)(0x4B000000u);
    const uint4 shifts_lo = (uint4)(0u, 8u, 16u, 24u);
    const uint4 shifts_hi = (uint4)(4u, 12u, 20u, 28u);
    const uint4 mask0f    = (uint4)(0x0Fu);

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
        int2 coord = (int2)(m, y_base + b);
        float d  = read_imagef(scales_img, q4_sampler, coord).x;
        uint4 q4 = read_imageui(quants_img, q4_sampler, coord);

        int b_off = b << 5;
        __global const float * restrict xb0 = x_ptr0 + b_off;
        __global const float * restrict xb1 = x_ptr1 + b_off;
        __global const float * restrict xb2 = x_ptr2 + b_off;
        __global const float * restrict xb3 = x_ptr3 + b_off;

        float4 acc0 = (float4)(0.0f), acc1 = (float4)(0.0f), acc2 = (float4)(0.0f), acc3 = (float4)(0.0f);
        float4 sx0  = (float4)(0.0f), sx1  = (float4)(0.0f), sx2  = (float4)(0.0f), sx3  = (float4)(0.0f);

        {
            float4 w0 = as_float4(magic | (((uint4)(q4.x) >> shifts_lo) & mask0f));
            float4 w1 = as_float4(magic | (((uint4)(q4.y) >> shifts_lo) & mask0f));
            float4 w2 = as_float4(magic | (((uint4)(q4.z) >> shifts_lo) & mask0f));
            float4 w3 = as_float4(magic | (((uint4)(q4.w) >> shifts_lo) & mask0f));
            float4 xv;

            xv = vload4(0, xb0); sx0 += xv; acc0 = fma(w0, xv, acc0);
            xv = vload4(1, xb0); sx0 += xv; acc0 = fma(w1, xv, acc0);
            xv = vload4(2, xb0); sx0 += xv; acc0 = fma(w2, xv, acc0);
            xv = vload4(3, xb0); sx0 += xv; acc0 = fma(w3, xv, acc0);

            xv = vload4(0, xb1); sx1 += xv; acc1 = fma(w0, xv, acc1);
            xv = vload4(1, xb1); sx1 += xv; acc1 = fma(w1, xv, acc1);
            xv = vload4(2, xb1); sx1 += xv; acc1 = fma(w2, xv, acc1);
            xv = vload4(3, xb1); sx1 += xv; acc1 = fma(w3, xv, acc1);

            xv = vload4(0, xb2); sx2 += xv; acc2 = fma(w0, xv, acc2);
            xv = vload4(1, xb2); sx2 += xv; acc2 = fma(w1, xv, acc2);
            xv = vload4(2, xb2); sx2 += xv; acc2 = fma(w2, xv, acc2);
            xv = vload4(3, xb2); sx2 += xv; acc2 = fma(w3, xv, acc2);

            xv = vload4(0, xb3); sx3 += xv; acc3 = fma(w0, xv, acc3);
            xv = vload4(1, xb3); sx3 += xv; acc3 = fma(w1, xv, acc3);
            xv = vload4(2, xb3); sx3 += xv; acc3 = fma(w2, xv, acc3);
            xv = vload4(3, xb3); sx3 += xv; acc3 = fma(w3, xv, acc3);
        }
        {
            float4 w0 = as_float4(magic | (((uint4)(q4.x) >> shifts_hi) & mask0f));
            float4 w1 = as_float4(magic | (((uint4)(q4.y) >> shifts_hi) & mask0f));
            float4 w2 = as_float4(magic | (((uint4)(q4.z) >> shifts_hi) & mask0f));
            float4 w3 = as_float4(magic | (((uint4)(q4.w) >> shifts_hi) & mask0f));
            float4 xv;

            xv = vload4(4, xb0); sx0 += xv; acc0 = fma(w0, xv, acc0);
            xv = vload4(5, xb0); sx0 += xv; acc0 = fma(w1, xv, acc0);
            xv = vload4(6, xb0); sx0 += xv; acc0 = fma(w2, xv, acc0);
            xv = vload4(7, xb0); sx0 += xv; acc0 = fma(w3, xv, acc0);

            xv = vload4(4, xb1); sx1 += xv; acc1 = fma(w0, xv, acc1);
            xv = vload4(5, xb1); sx1 += xv; acc1 = fma(w1, xv, acc1);
            xv = vload4(6, xb1); sx1 += xv; acc1 = fma(w2, xv, acc1);
            xv = vload4(7, xb1); sx1 += xv; acc1 = fma(w3, xv, acc1);

            xv = vload4(4, xb2); sx2 += xv; acc2 = fma(w0, xv, acc2);
            xv = vload4(5, xb2); sx2 += xv; acc2 = fma(w1, xv, acc2);
            xv = vload4(6, xb2); sx2 += xv; acc2 = fma(w2, xv, acc2);
            xv = vload4(7, xb2); sx2 += xv; acc2 = fma(w3, xv, acc2);

            xv = vload4(4, xb3); sx3 += xv; acc3 = fma(w0, xv, acc3);
            xv = vload4(5, xb3); sx3 += xv; acc3 = fma(w1, xv, acc3);
            xv = vload4(6, xb3); sx3 += xv; acc3 = fma(w2, xv, acc3);
            xv = vload4(7, xb3); sx3 += xv; acc3 = fma(w3, xv, acc3);
        }

        sum0 = fma(d, fma(-8388616.0f, (sx0.x + sx0.y) + (sx0.z + sx0.w), (acc0.x + acc0.y) + (acc0.z + acc0.w)), sum0);
        sum1 = fma(d, fma(-8388616.0f, (sx1.x + sx1.y) + (sx1.z + sx1.w), (acc1.x + acc1.y) + (acc1.z + acc1.w)), sum1);
        sum2 = fma(d, fma(-8388616.0f, (sx2.x + sx2.y) + (sx2.z + sx2.w), (acc2.x + acc2.y) + (acc2.z + acc2.w)), sum2);
        sum3 = fma(d, fma(-8388616.0f, (sx3.x + sx3.y) + (sx3.z + sx3.w), (acc3.x + acc3.y) + (acc3.z + acc3.w)), sum3);
    }

	__global uchar * restrict dst_slice = dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3;

    ((__global float * restrict)(dst_slice + (ulong)(n0 + 0) * nb1))[m] = sum0;
    if (rem > 1) ((__global float * restrict)(dst_slice + (ulong)(n0 + 1) * nb1))[m] = sum1;
    if (rem > 2) ((__global float * restrict)(dst_slice + (ulong)(n0 + 2) * nb1))[m] = sum2;
    if (rem > 3) ((__global float * restrict)(dst_slice + (ulong)(n0 + 3) * nb1))[m] = sum3;
}




// ============================================================================
// Hardware CL_SNORM_INT8 Texture-Cached Q8_0 Fast Paths (Zero VLIW5 ALU Unpack!)
// ============================================================================

__kernel void mul_mat_q8_0_f32_gemv_tex(
    __read_only image2d_t scales_img,
    __read_only image2d_t quants_img,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01,
    ulong nb12, ulong nb13,
    ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m   = get_global_id(0);
    int i12 = get_global_id(1);
    int i13 = get_global_id(2);
    if (m >= ne01) return;

    int i02 = i12 / r2;
    int num_blocks = ne00 >> 5;
    int y = i02 * ne01 + m;
	int sy_base = i02 * num_blocks;

    __global const float * restrict x_ptr = (__global const float * restrict)(src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13);
    float sum = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
		float d127 = read_imagef(scales_img, q4_sampler, (int2)(m, sy_base + b)).x;

        int tx = b << 3;

        float4 acc = (float4)(0.0f);
        __global const float * restrict xb = x_ptr + (b << 5);

        acc = fma(read_imagef(quants_img, q4_sampler, (int2)(tx + 0, y)), vload4(0, xb), acc);
        acc = fma(read_imagef(quants_img, q4_sampler, (int2)(tx + 1, y)), vload4(1, xb), acc);
        acc = fma(read_imagef(quants_img, q4_sampler, (int2)(tx + 2, y)), vload4(2, xb), acc);
        acc = fma(read_imagef(quants_img, q4_sampler, (int2)(tx + 3, y)), vload4(3, xb), acc);
        acc = fma(read_imagef(quants_img, q4_sampler, (int2)(tx + 4, y)), vload4(4, xb), acc);
        acc = fma(read_imagef(quants_img, q4_sampler, (int2)(tx + 5, y)), vload4(5, xb), acc);
        acc = fma(read_imagef(quants_img, q4_sampler, (int2)(tx + 6, y)), vload4(6, xb), acc);
        acc = fma(read_imagef(quants_img, q4_sampler, (int2)(tx + 7, y)), vload4(7, xb), acc);

        sum = fma(d127, (acc.x + acc.y) + (acc.z + acc.w), sum);
    }

    __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3);
    dst_ptr[m] = sum;
}

__kernel void mul_mat_q8_0_f32_gemv_tex_triple(
    __read_only image2d_t scales_img0, __read_only image2d_t quants_img0,
    __read_only image2d_t scales_img1, __read_only image2d_t quants_img1,
    __read_only image2d_t scales_img2, __read_only image2d_t quants_img2,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst0_base, ulong dst0_off,
    __global       uchar * restrict dst1_base, ulong dst1_off,
    __global       uchar * restrict dst2_base, ulong dst2_off,
    int ne00, int ne01_0, int ne01_1, int ne01_2)
{
    int gid = get_global_id(0);
    int total_rows = ne01_0 + ne01_1 + ne01_2;
    if (gid >= total_rows) return;

    int which, m;
    if (gid < ne01_0) {
        which = 0; m = gid;
    } else if (gid < ne01_0 + ne01_1) {
        which = 1; m = gid - ne01_0;
    } else {
        which = 2; m = gid - (ne01_0 + ne01_1);
    }

    int num_blocks = ne00 >> 5;
    __global const float * restrict x_ptr = (__global const float * restrict)(src1_base + src1_off);
    float sum = 0.0f;

    for (int b = 0; b < num_blocks; b++) {

		float d127 = (which == 0) ? read_imagef(scales_img0, q4_sampler, (int2)(m, b)).x
           : (which == 1) ? read_imagef(scales_img1, q4_sampler, (int2)(m, b)).x
                          : read_imagef(scales_img2, q4_sampler, (int2)(m, b)).x;

        int tx = b << 3;
        float4 acc = (float4)(0.0f);
        __global const float * restrict xb = x_ptr + (b << 5);

        if (which == 0) {
            acc = fma(read_imagef(quants_img0, q4_sampler, (int2)(tx + 0, m)), vload4(0, xb), acc);
            acc = fma(read_imagef(quants_img0, q4_sampler, (int2)(tx + 1, m)), vload4(1, xb), acc);
            acc = fma(read_imagef(quants_img0, q4_sampler, (int2)(tx + 2, m)), vload4(2, xb), acc);
            acc = fma(read_imagef(quants_img0, q4_sampler, (int2)(tx + 3, m)), vload4(3, xb), acc);
            acc = fma(read_imagef(quants_img0, q4_sampler, (int2)(tx + 4, m)), vload4(4, xb), acc);
            acc = fma(read_imagef(quants_img0, q4_sampler, (int2)(tx + 5, m)), vload4(5, xb), acc);
            acc = fma(read_imagef(quants_img0, q4_sampler, (int2)(tx + 6, m)), vload4(6, xb), acc);
            acc = fma(read_imagef(quants_img0, q4_sampler, (int2)(tx + 7, m)), vload4(7, xb), acc);
        } else if (which == 1) {
            acc = fma(read_imagef(quants_img1, q4_sampler, (int2)(tx + 0, m)), vload4(0, xb), acc);
            acc = fma(read_imagef(quants_img1, q4_sampler, (int2)(tx + 1, m)), vload4(1, xb), acc);
            acc = fma(read_imagef(quants_img1, q4_sampler, (int2)(tx + 2, m)), vload4(2, xb), acc);
            acc = fma(read_imagef(quants_img1, q4_sampler, (int2)(tx + 3, m)), vload4(3, xb), acc);
            acc = fma(read_imagef(quants_img1, q4_sampler, (int2)(tx + 4, m)), vload4(4, xb), acc);
            acc = fma(read_imagef(quants_img1, q4_sampler, (int2)(tx + 5, m)), vload4(5, xb), acc);
            acc = fma(read_imagef(quants_img1, q4_sampler, (int2)(tx + 6, m)), vload4(6, xb), acc);
            acc = fma(read_imagef(quants_img1, q4_sampler, (int2)(tx + 7, m)), vload4(7, xb), acc);
        } else {
            acc = fma(read_imagef(quants_img2, q4_sampler, (int2)(tx + 0, m)), vload4(0, xb), acc);
            acc = fma(read_imagef(quants_img2, q4_sampler, (int2)(tx + 1, m)), vload4(1, xb), acc);
            acc = fma(read_imagef(quants_img2, q4_sampler, (int2)(tx + 2, m)), vload4(2, xb), acc);
            acc = fma(read_imagef(quants_img2, q4_sampler, (int2)(tx + 3, m)), vload4(3, xb), acc);
            acc = fma(read_imagef(quants_img2, q4_sampler, (int2)(tx + 4, m)), vload4(4, xb), acc);
            acc = fma(read_imagef(quants_img2, q4_sampler, (int2)(tx + 5, m)), vload4(5, xb), acc);
            acc = fma(read_imagef(quants_img2, q4_sampler, (int2)(tx + 6, m)), vload4(6, xb), acc);
            acc = fma(read_imagef(quants_img2, q4_sampler, (int2)(tx + 7, m)), vload4(7, xb), acc);
        }

        sum = fma(d127, (acc.x + acc.y) + (acc.z + acc.w), sum);
    }

    __global float * restrict dst_ptr = (which == 0) ? (__global float * restrict)(dst0_base + dst0_off)
                                      : (which == 1) ? (__global float * restrict)(dst1_base + dst1_off)
                                                     : (__global float * restrict)(dst2_base + dst2_off);
    dst_ptr[m] = sum;
}

__kernel void mul_mat_q8_0_f32_gemv_tex_glu(
    __read_only image2d_t scales_gate, __read_only image2d_t quants_gate,
    __read_only image2d_t scales_up,   __read_only image2d_t quants_up,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01, int glu_op)
{
    int m = get_global_id(0);
    if (m >= ne01) return;

    int num_blocks = ne00 >> 5;
    __global const float * restrict x_ptr = (__global const float * restrict)(src1_base + src1_off);

    float sum_gate = 0.0f;
    for (int b = 0; b < num_blocks; b++) {

		float d127 = read_imagef(scales_gate, q4_sampler, (int2)(m, b)).x;

        int tx = b << 3;
        float4 acc = (float4)(0.0f);
        __global const float * restrict xb = x_ptr + (b << 5);

        acc = fma(read_imagef(quants_gate, q4_sampler, (int2)(tx + 0, m)), vload4(0, xb), acc);
        acc = fma(read_imagef(quants_gate, q4_sampler, (int2)(tx + 1, m)), vload4(1, xb), acc);
        acc = fma(read_imagef(quants_gate, q4_sampler, (int2)(tx + 2, m)), vload4(2, xb), acc);
        acc = fma(read_imagef(quants_gate, q4_sampler, (int2)(tx + 3, m)), vload4(3, xb), acc);
        acc = fma(read_imagef(quants_gate, q4_sampler, (int2)(tx + 4, m)), vload4(4, xb), acc);
        acc = fma(read_imagef(quants_gate, q4_sampler, (int2)(tx + 5, m)), vload4(5, xb), acc);
        acc = fma(read_imagef(quants_gate, q4_sampler, (int2)(tx + 6, m)), vload4(6, xb), acc);
        acc = fma(read_imagef(quants_gate, q4_sampler, (int2)(tx + 7, m)), vload4(7, xb), acc);

        sum_gate = fma(d127, (acc.x + acc.y) + (acc.z + acc.w), sum_gate);
    }

    float sum_up = 0.0f;
    for (int b = 0; b < num_blocks; b++) {

		float d127 = read_imagef(scales_up, q4_sampler, (int2)(m, b)).x;


        int tx = b << 3;
        float4 acc = (float4)(0.0f);
        __global const float * restrict xb = x_ptr + (b << 5);

        acc = fma(read_imagef(quants_up, q4_sampler, (int2)(tx + 0, m)), vload4(0, xb), acc);
        acc = fma(read_imagef(quants_up, q4_sampler, (int2)(tx + 1, m)), vload4(1, xb), acc);
        acc = fma(read_imagef(quants_up, q4_sampler, (int2)(tx + 2, m)), vload4(2, xb), acc);
        acc = fma(read_imagef(quants_up, q4_sampler, (int2)(tx + 3, m)), vload4(3, xb), acc);
        acc = fma(read_imagef(quants_up, q4_sampler, (int2)(tx + 4, m)), vload4(4, xb), acc);
        acc = fma(read_imagef(quants_up, q4_sampler, (int2)(tx + 5, m)), vload4(5, xb), acc);
        acc = fma(read_imagef(quants_up, q4_sampler, (int2)(tx + 6, m)), vload4(6, xb), acc);
        acc = fma(read_imagef(quants_up, q4_sampler, (int2)(tx + 7, m)), vload4(7, xb), acc);

        sum_up = fma(d127, (acc.x + acc.y) + (acc.z + acc.w), sum_up);
    }

    float act;
    if (glu_op == 2) {
        act = sum_gate / (1.0f + exp(-sum_gate));
    } else if (glu_op == 0) {
        act = max(0.0f, sum_gate);
    } else if (glu_op == 3) {
        act = 0.5f * sum_gate * (1.0f + erf(sum_gate * 0.7071067811865475f));
    } else {
        float inner = 0.7978845608028654f * sum_gate * (1.0f + 0.044715f * sum_gate * sum_gate);
        act = 0.5f * sum_gate * (1.0f + tanh(inner));
    }

    __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off);
    dst_ptr[m] = act * sum_up;
}




__kernel void mul_mat_q8_0_f32_gemm_tex(
    __read_only image2d_t scales_img,
    __read_only image2d_t quants_img,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01, int ne11, int ne12,
    ulong nb11, ulong nb12, ulong nb13,
    ulong nb1,  ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int m      = get_global_id(0);
    int n_tile = get_global_id(1);
    int z      = get_global_id(2);
    int n0     = n_tile << 2;
    if (m >= ne01 || n0 >= ne11) return;

    int i12 = z % ne12;
    int i13 = z / ne12;
    int i02 = i12 / r2;
    int num_blocks = ne00 >> 5;
    int y = i02 * ne01 + m;
    int sy_base = i02 * num_blocks;

    int rem = ne11 - n0;

    __global const uchar * restrict base_x = src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13;

    __global const float * restrict x_ptr0 = (__global const float * restrict)(base_x + (ulong)(n0 + 0) * nb11);
    __global const float * restrict x_ptr1 = (rem > 1) ? (__global const float * restrict)(base_x + (ulong)(n0 + 1) * nb11) : x_ptr0;
    __global const float * restrict x_ptr2 = (rem > 2) ? (__global const float * restrict)(base_x + (ulong)(n0 + 2) * nb11) : x_ptr0;
    __global const float * restrict x_ptr3 = (rem > 3) ? (__global const float * restrict)(base_x + (ulong)(n0 + 3) * nb11) : x_ptr0;

    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    for (int b = 0; b < num_blocks; b++) {
        float d127 = read_imagef(scales_img, q4_sampler, (int2)(m, sy_base + b)).x;
        int tx = b << 3;
        int b_off = b << 5;

        __global const float * restrict xb0 = x_ptr0 + b_off;
        __global const float * restrict xb1 = x_ptr1 + b_off;
        __global const float * restrict xb2 = x_ptr2 + b_off;
        __global const float * restrict xb3 = x_ptr3 + b_off;

        float4 acc0 = (float4)(0.0f), acc1 = (float4)(0.0f), acc2 = (float4)(0.0f), acc3 = (float4)(0.0f);

        {
            float4 q0 = read_imagef(quants_img, q4_sampler, (int2)(tx + 0, y));
            float4 q1 = read_imagef(quants_img, q4_sampler, (int2)(tx + 1, y));
            float4 q2 = read_imagef(quants_img, q4_sampler, (int2)(tx + 2, y));
            float4 q3 = read_imagef(quants_img, q4_sampler, (int2)(tx + 3, y));

            acc0 = fma(q0, vload4(0, xb0), acc0);
            acc0 = fma(q1, vload4(1, xb0), acc0);
            acc0 = fma(q2, vload4(2, xb0), acc0);
            acc0 = fma(q3, vload4(3, xb0), acc0);

            acc1 = fma(q0, vload4(0, xb1), acc1);
            acc1 = fma(q1, vload4(1, xb1), acc1);
            acc1 = fma(q2, vload4(2, xb1), acc1);
            acc1 = fma(q3, vload4(3, xb1), acc1);

            acc2 = fma(q0, vload4(0, xb2), acc2);
            acc2 = fma(q1, vload4(1, xb2), acc2);
            acc2 = fma(q2, vload4(2, xb2), acc2);
            acc2 = fma(q3, vload4(3, xb2), acc2);

            acc3 = fma(q0, vload4(0, xb3), acc3);
            acc3 = fma(q1, vload4(1, xb3), acc3);
            acc3 = fma(q2, vload4(2, xb3), acc3);
            acc3 = fma(q3, vload4(3, xb3), acc3);
        }
        {
            float4 q0 = read_imagef(quants_img, q4_sampler, (int2)(tx + 4, y));
            float4 q1 = read_imagef(quants_img, q4_sampler, (int2)(tx + 5, y));
            float4 q2 = read_imagef(quants_img, q4_sampler, (int2)(tx + 6, y));
            float4 q3 = read_imagef(quants_img, q4_sampler, (int2)(tx + 7, y));

            acc0 = fma(q0, vload4(4, xb0), acc0);
            acc0 = fma(q1, vload4(5, xb0), acc0);
            acc0 = fma(q2, vload4(6, xb0), acc0);
            acc0 = fma(q3, vload4(7, xb0), acc0);

            acc1 = fma(q0, vload4(4, xb1), acc1);
            acc1 = fma(q1, vload4(5, xb1), acc1);
            acc1 = fma(q2, vload4(6, xb1), acc1);
            acc1 = fma(q3, vload4(7, xb1), acc1);

            acc2 = fma(q0, vload4(4, xb2), acc2);
            acc2 = fma(q1, vload4(5, xb2), acc2);
            acc2 = fma(q2, vload4(6, xb2), acc2);
            acc2 = fma(q3, vload4(7, xb2), acc2);

            acc3 = fma(q0, vload4(4, xb3), acc3);
            acc3 = fma(q1, vload4(5, xb3), acc3);
            acc3 = fma(q2, vload4(6, xb3), acc3);
            acc3 = fma(q3, vload4(7, xb3), acc3);
        }

        sum0 = fma(d127, (acc0.x + acc0.y) + (acc0.z + acc0.w), sum0);
        sum1 = fma(d127, (acc1.x + acc1.y) + (acc1.z + acc1.w), sum1);
        sum2 = fma(d127, (acc2.x + acc2.y) + (acc2.z + acc2.w), sum2);
        sum3 = fma(d127, (acc3.x + acc3.y) + (acc3.z + acc3.w), sum3);
    }

	__global uchar * restrict dst_slice = dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3;

    ((__global float * restrict)(dst_slice + (ulong)(n0 + 0) * nb1))[m] = sum0;
    if (rem > 1) ((__global float * restrict)(dst_slice + (ulong)(n0 + 1) * nb1))[m] = sum1;
    if (rem > 2) ((__global float * restrict)(dst_slice + (ulong)(n0 + 2) * nb1))[m] = sum2;
    if (rem > 3) ((__global float * restrict)(dst_slice + (ulong)(n0 + 3) * nb1))[m] = sum3;
}




__kernel void mul_mat_q4_0_f32_gemv_fast(
    __global const uchar * restrict src0_base, ulong src0_off,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02,
    ulong nb01, ulong nb02, ulong nb03,
    ulong nb12, ulong nb13,
    ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int lid     = get_local_id(0);   // 0..63
    int sub_row = lid >> 5;          // 0 or 1
    int lane    = lid & 31;          // 0..31
    int m       = get_group_id(0) * 2 + sub_row;
    int i12     = get_group_id(1);
    int i13     = get_group_id(2);

    int i02 = i12 / r2;
    int i03 = i13 / r3;

    float sum = 0.0f;
    if (m < ne01) {
        __global const uchar * restrict row_ptr = src0_base + src0_off + (ulong)m * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03;
        __global const float * restrict x_ptr   = (__global const float * restrict)(src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13);

        int num_blocks = ne00 >> 5;
        for (int b = lane; b < num_blocks; b += 32) {
            __global const uchar * restrict blk = row_ptr + (ulong)b * 18ul;
            // Hardware 1-cycle FP16 load!
            float d = vload_half(0, (__global const half *)blk);
            __global const float * restrict xb = x_ptr + (b << 5);

            // Read 16 bytes of nibbles in one coalesced vload16
            uchar16 q = vload16(0, blk + 2);
            uchar16 q_lo = q & (uchar16)(0x0Fu);
            uchar16 q_hi = q >> 4;

            // Load 32 floats of x into 8 float4 registers
            float4 x0 = vload4(0, xb);
            float4 x1 = vload4(1, xb);
            float4 x2 = vload4(2, xb);
            float4 x3 = vload4(3, xb);
            float4 x4 = vload4(4, xb);
            float4 x5 = vload4(5, xb);
            float4 x6 = vload4(6, xb);
            float4 x7 = vload4(7, xb);

            // Compute sum(x) once so we don't subtract 8.0f 32 times!
            float4 sx = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            float sum_x = (sx.x + sx.y) + (sx.z + sx.w);

            float4 acc = (float4)(0.0f);
            acc = fma(convert_float4(q_lo.s0123), x0, acc);
            acc = fma(convert_float4(q_lo.s4567), x1, acc);
            acc = fma(convert_float4(q_lo.s89ab), x2, acc);
            acc = fma(convert_float4(q_lo.scdef), x3, acc);
            acc = fma(convert_float4(q_hi.s0123), x4, acc);
            acc = fma(convert_float4(q_hi.s4567), x5, acc);
            acc = fma(convert_float4(q_hi.s89ab), x6, acc);
            acc = fma(convert_float4(q_hi.scdef), x7, acc);

            float dot_qx = (acc.x + acc.y) + (acc.z + acc.w);
            sum = fma(d, dot_qx - 8.0f * sum_x, sum);
        }
    }

    __local float lsum[64];
    lsum[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane < 16) lsum[lid] += lsum[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8)  lsum[lid] += lsum[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4)  lsum[lid] += lsum[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2)  lsum[lid] += lsum[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane == 0 && m < ne01) {
        __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3);
        dst_ptr[m] = lsum[lid] + lsum[lid + 1];
    }
}



__kernel void mul_mat_q8_0_f32_gemv(
    __global const uchar * restrict src0_base, ulong src0_off,
    __global const uchar * restrict src1_base, ulong src1_off,
    __global       uchar * restrict dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02,
    ulong nb01, ulong nb02, ulong nb03,
    ulong nb12, ulong nb13,
    ulong nb2,  ulong nb3,
    int r2, int r3)
{
    int lid     = get_local_id(0);   // 0..63
    int sub_row = lid >> 5;          // 0 or 1
    int lane    = lid & 31;          // 0..31
    int m       = get_group_id(0) * 2 + sub_row;
    int i12     = get_group_id(1);
    int i13     = get_group_id(2);

    int i02 = i12 / r2;
    int i03 = i13 / r3;

    float sum = 0.0f;
    if (m < ne01) {
        __global const uchar * restrict row_ptr = src0_base + src0_off + (ulong)m * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03;
        __global const float * restrict x_ptr   = (__global const float * restrict)(src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13);

        int num_blocks = ne00 >> 5;
        for (int b = lane; b < num_blocks; b += 32) {
            __global const uchar * restrict blk = row_ptr + (ulong)b * 34ul;
            float d = f16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
            __global const uchar * restrict qs = blk + 2;
            __global const float * restrict xb = x_ptr + (b << 5);

            uchar16 q16_0 = vload16(0, qs);
            uchar16 q16_1 = vload16(1, qs);
            char16  c0    = as_char16(q16_0);
            char16  c1    = as_char16(q16_1);

            float4 acc = (float4)(0.0f);
            acc = fma(convert_float4(c0.s0123), vload4(0, xb),      acc);
            acc = fma(convert_float4(c0.s4567), vload4(0, xb + 4),  acc);
            acc = fma(convert_float4(c0.s89ab), vload4(0, xb + 8),  acc);
            acc = fma(convert_float4(c0.scdef), vload4(0, xb + 12), acc);
            acc = fma(convert_float4(c1.s0123), vload4(0, xb + 16), acc);
            acc = fma(convert_float4(c1.s4567), vload4(0, xb + 20), acc);
            acc = fma(convert_float4(c1.s89ab), vload4(0, xb + 24), acc);
            acc = fma(convert_float4(c1.scdef), vload4(0, xb + 28), acc);
            sum += d * (acc.x + acc.y + acc.z + acc.w);
        }
    }

    __local float lsum[64];
    lsum[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane < 16) lsum[lid] += lsum[lid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8)  lsum[lid] += lsum[lid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4)  lsum[lid] += lsum[lid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2)  lsum[lid] += lsum[lid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane == 0 && m < ne01) {
        __global float * restrict dst_ptr = (__global float * restrict)(dst_base + dst_off + (ulong)i12 * nb2 + (ulong)i13 * nb3);
        dst_ptr[m] = lsum[lid] + lsum[lid + 1];
    }
}



__kernel void op_get_rows_f32_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02,
    ulong nb01, ulong nb02, ulong nb03,
    int ne10, int ne11, int ne12,
    ulong nb10, ulong nb11, ulong nb12,
    ulong nb1,  ulong nb2,  ulong nb3)
{
    int i0  = get_global_id(0);
    int row = get_global_id(1);
    if (i0 >= ne00) return;

    int i10 = row % ne10;
    int t1  = row / ne10;
    int i11 = t1 % ne11;
    int i12 = t1 / ne11;
    if (i12 >= ne12) return;

    int src_row = *(__global const int *)(src1_base + src1_off + (ulong)i10*nb10 + (ulong)i11*nb11 + (ulong)i12*nb12);
    __global const float * row_ptr = (__global const float *)(src0_base + src0_off + (ulong)src_row*nb01 + (ulong)i11*nb02 + (ulong)i12*nb03);
    __global float * dst_ptr = (__global float *)(dst_base + dst_off + (ulong)i10*nb1 + (ulong)i11*nb2 + (ulong)i12*nb3);
    dst_ptr[i0] = row_ptr[i0];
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


__kernel void mul_mat_f16_f32_gemv(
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

    __global const ushort * row_ptr = (__global const ushort *)(src0_base + src0_off + (ulong)m * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03);
    __global const float  * x_ptr   = (__global const float  *)(src1_base + src1_off + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    float sum = 0.0f;
    for (int k = lid; k < ne00; k += 64) {
        sum = fma(f16_to_f32(row_ptr[k]), x_ptr[k], sum);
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

__kernel void mul_mat_f16_f32_gemm(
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

    __global const ushort * row_ptr = (__global const ushort *)(src0_base + src0_off + (ulong)m * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03);
    __global const float  * col_ptr = (__global const float  *)(src1_base + src1_off + (ulong)n * nb11 + (ulong)i12 * nb12 + (ulong)i13 * nb13);

    float sum = 0.0f;
    for (int k = 0; k < ne00; k++) {
        sum = fma(f16_to_f32(row_ptr[k]), col_ptr[k], sum);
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



__kernel void op_glu_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int has_src1, int swapped, int glu_op,
    int ne0, int ne1, int ne2, int ne3,
    ulong nb00, ulong nb01, ulong nb02, ulong nb03,
    ulong nb10, ulong nb11, ulong nb12, ulong nb13,
    ulong nb0,  ulong nb1,  ulong nb2,  ulong nb3)
{
    int idx = get_global_id(0);
    int total = ne0 * ne1 * ne2 * ne3;
    if (idx >= total) return;

    int i0 = idx % ne0;
    int t1 = idx / ne0;
    int i1 = t1 % ne1;
    int t2 = t1 / ne1;
    int i2 = t2 % ne2;
    int i3 = t2 / ne2;

    float x, g;
    if (has_src1) {
        x = *(__global const float *)(src0_base + src0_off + (ulong)i0*nb00 + (ulong)i1*nb01 + (ulong)i2*nb02 + (ulong)i3*nb03);
        g = *(__global const float *)(src1_base + src1_off + (ulong)i0*nb10 + (ulong)i1*nb11 + (ulong)i2*nb12 + (ulong)i3*nb13);
    } else {
        int i0_a = swapped ? (i0 + ne0) : i0;
        int i0_b = swapped ? i0 : (i0 + ne0);
        x = *(__global const float *)(src0_base + src0_off + (ulong)i0_a*nb00 + (ulong)i1*nb01 + (ulong)i2*nb02 + (ulong)i3*nb03);
        g = *(__global const float *)(src0_base + src0_off + (ulong)i0_b*nb00 + (ulong)i1*nb01 + (ulong)i2*nb02 + (ulong)i3*nb03);
    }

    // glu_op: 0=REGLU, 1=GEGLU, 2=SWIGLU, 3=GEGLU_ERF, 4=GEGLU_QUICK
    float act;
    if (glu_op == 2) { // SWIGLU
        act = x / (1.0f + exp(-x));
    } else if (glu_op == 0) { // REGLU
        act = max(0.0f, x);
    } else if (glu_op == 3) { // GEGLU_ERF (used by Gemma 3)
        act = 0.5f * x * (1.0f + erf(x * 0.7071067811865475f));
    } else { // GEGLU / GEGLU_QUICK
        float inner = 0.7978845608028654f * x * (1.0f + 0.044715f * x * x);
        act = 0.5f * x * (1.0f + tanh(inner));
    }

    *(__global float *)(dst_base + dst_off + (ulong)i0*nb0 + (ulong)i1*nb1 + (ulong)i2*nb2 + (ulong)i3*nb3) = act * g;
}



__kernel void op_rms_norm_f32(
    __global const uchar * src_base, ulong src_off,
    __global       uchar * dst_base, ulong dst_off,
    int ne00, int ne01, int ne02,
    ulong nb01, ulong nb02, ulong nb03,
    ulong nb1,  ulong nb2,  ulong nb3,
    float eps)
{
    int i01 = get_group_id(0);
    int i02 = get_group_id(1);
    int i03 = get_group_id(2);
    int lid = get_local_id(0);

    __global const float * x = (__global const float *)(src_base + src_off + (ulong)i01 * nb01 + (ulong)i02 * nb02 + (ulong)i03 * nb03);
    __global       float * y = (__global       float *)(dst_base + dst_off + (ulong)i01 * nb1  + (ulong)i02 * nb2  + (ulong)i03 * nb3);

    float sum = 0.0f;
    for (int i = lid; i < ne00; i += 64) {
        float v = x[i];
        sum += v * v;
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

    float mean  = (lsum[0] + lsum[1]) / (float)ne00;
    float scale = rsqrt(mean + eps);

    for (int i = lid; i < ne00; i += 64) {
        y[i] = x[i] * scale;
    }
}

__kernel void op_rope_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02, int ne03, int ne10,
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
    int pos_idx = (ne10 == ne02) ? i2 : i1;
    if (pos_idx >= ne10) pos_idx = 0;
    float pos = (float)pos_ptr[pos_idx];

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

__kernel void op_cpy_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global       uchar * dst_base,  ulong dst_off,
    int src_is_f16, int dst_is_f16,
    int ne00, int ne01, int ne02, int ne03,
    ulong nb00, ulong nb01, ulong nb02, ulong nb03,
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

    __global const uchar * src_addr = src0_base + src0_off + (ulong)i0*nb00 + (ulong)i1*nb01 + (ulong)i2*nb02 + (ulong)i3*nb03;
    __global       uchar * dst_addr = dst_base  + dst_off  + (ulong)i0*nb0  + (ulong)i1*nb1  + (ulong)i2*nb2  + (ulong)i3*nb3;

    float v = src_is_f16
        ? f16_to_f32(*(__global const ushort *)src_addr)
        : *(__global const float *)src_addr;

    if (dst_is_f16) {
        *(__global ushort *)dst_addr = f32_to_f16(v);
    } else {
        *(__global float *)dst_addr = v;
    }
}



__kernel void op_set_rows_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int idx_is_i64, int dst_is_f16,
    int ne00, int ne01, int ne02, int ne03,
    ulong nb00, ulong nb01, ulong nb02, ulong nb03,
    int ne10, int ne11, int ne12,
    ulong nb10, ulong nb11, ulong nb12,
    ulong nb0,  ulong nb1,  ulong nb2,  ulong nb3)
{
    int idx = get_global_id(0);
    int total = ne00 * ne01 * ne02 * ne03;
    if (idx >= total) return;

    int i0  = idx % ne00;
    int t1  = idx / ne00;
    int i01 = t1 % ne01;
    int t2  = t1 / ne01;
    int i02 = t2 % ne02;
    int i03 = t2 / ne02;

    int i10 = i01;
    int i11 = i02 % ne11;
    int i12 = i03 % ne12;

    __global const uchar * idx_addr = src1_base + src1_off + (ulong)i10*nb10 + (ulong)i11*nb11 + (ulong)i12*nb12;
    long dst_row = idx_is_i64 ? *(__global const long *)idx_addr : (long)(*(__global const int *)idx_addr);

    float v = *(__global const float *)(src0_base + src0_off + (ulong)i0*nb00 + (ulong)i01*nb01 + (ulong)i02*nb02 + (ulong)i03*nb03);
    __global uchar * dst_addr = dst_base + dst_off + (ulong)i0*nb0 + (ulong)dst_row*nb1 + (ulong)i02*nb2 + (ulong)i03*nb3;
    
    if (dst_is_f16) {
        *(__global ushort *)dst_addr = f32_to_f16(v);
    } else {
        *(__global float *)dst_addr = v;
    }

}


__kernel void op_get_rows_q8_0_f32(
    __global const uchar * src0_base, ulong src0_off,
    __global const uchar * src1_base, ulong src1_off,
    __global       uchar * dst_base,  ulong dst_off,
    int ne00, int ne01, int ne02,
    ulong nb01, ulong nb02, ulong nb03,
    int ne10, int ne11, int ne12,
    ulong nb10, ulong nb11, ulong nb12,
    ulong nb1,  ulong nb2,  ulong nb3)
{
    int i0  = get_global_id(0);
    int row = get_global_id(1);
    if (i0 >= ne00) return;

    int i10 = row % ne10;
    int t1  = row / ne10;
    int i11 = t1 % ne11;
    int i12 = t1 / ne11;
    if (i12 >= ne12) return;

    int src_row = *(__global const int *)(src1_base + src1_off + (ulong)i10*nb10 + (ulong)i11*nb11 + (ulong)i12*nb12);
    __global const uchar * row_ptr = src0_base + src0_off + (ulong)src_row*nb01 + (ulong)i11*nb02 + (ulong)i12*nb03;

    int blk_idx = i0 >> 5;
    int in_blk  = i0 & 31;
    __global const uchar * blk = row_ptr + (ulong)blk_idx * 34ul;
    float d = f16_to_f32((ushort)blk[0] | ((ushort)blk[1] << 8));
    char q  = ((__global const char *)(blk + 2))[in_blk];

    __global float * dst_ptr = (__global float *)(dst_base + dst_off + (ulong)i10*nb1 + (ulong)i11*nb2 + (ulong)i12*nb3);
    dst_ptr[i0] = d * (float)q;
}


)CLC";
