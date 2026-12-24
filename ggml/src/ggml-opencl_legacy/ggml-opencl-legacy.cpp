#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-opencl-legacy.h"
#include "ggml-opencl-legacy-kernels.h"
#include "ggml-backend-impl.h"

#include <cstring>
#include <vector>
#include <string>

#define CL_CHECK(err)                                                                     \
    do {                                                                                  \
        cl_int err_ = (err);                                                              \
        if (err_ != CL_SUCCESS) {                                                         \
            GGML_ABORT("OpenCL 1.2 error %d at %s:%d\n", err_, __FILE__, __LINE__);       \
        }                                                                                 \
    } while (0)

// ============================================================================
// 1. Global OpenCL 1.2 State (Singleton for Radeon HD 7570M)
// ============================================================================

struct ggml_opencl_legacy_state {
    bool initialized = false;
    cl_platform_id   platform = nullptr;
    cl_device_id     device   = nullptr;
    cl_context       context  = nullptr;
    
	cl_command_queue queue    = nullptr;
	cl_program       program  = nullptr;
	cl_kernel        k_q4_0_gemv = nullptr;
	cl_kernel        k_q4_0_gemm = nullptr;
	cl_kernel        k_f32_gemv  = nullptr;
	cl_kernel        k_f32_gemm  = nullptr;
	cl_kernel        k_add       = nullptr;
	cl_kernel        k_mul       = nullptr;
	cl_kernel        k_scale     = nullptr;
	cl_kernel        k_gelu      = nullptr;
	cl_kernel        k_rms_norm  = nullptr;
	cl_kernel        k_rope      = nullptr;
	cl_kernel        k_soft_max  = nullptr;
	
    std::string      device_name = "OpenCL-Legacy-GPU";
    size_t           vram_total  = 0;
};

static ggml_opencl_legacy_state & get_ocl_state() {
    static ggml_opencl_legacy_state state;
    if (state.initialized) {
        return state;
    }
    state.initialized = true;

    cl_uint num_platforms = 0;
    if (clGetPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS || num_platforms == 0) {
        return state;
    }

    std::vector<cl_platform_id> platforms(num_platforms);
    clGetPlatformIDs(num_platforms, platforms.data(), nullptr);

    for (cl_platform_id plat : platforms) {
        cl_uint num_devices = 0;
        if (clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nullptr, &num_devices) == CL_SUCCESS && num_devices > 0) {
            std::vector<cl_device_id> devices(num_devices);
            clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, num_devices, devices.data(), nullptr);

            state.platform = plat;
            state.device   = devices[0];

            char name_buf[256] = {0};
            clGetDeviceInfo(state.device, CL_DEVICE_NAME, sizeof(name_buf), name_buf, nullptr);
            state.device_name = name_buf;

            cl_ulong mem_size = 0;
            clGetDeviceInfo(state.device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem_size), &mem_size, nullptr);
            state.vram_total = (size_t)mem_size;

            cl_int err = CL_SUCCESS;
            state.context = clCreateContext(nullptr, 1, &state.device, nullptr, nullptr, &err);
            CL_CHECK(err);

            state.queue = clCreateCommandQueue(state.context, state.device, 0, &err);
            CL_CHECK(err);

            const char * src_ptr = OCL_LEGACY_KERNELS_SRC;
            size_t src_len = std::strlen(src_ptr);
            state.program = clCreateProgramWithSource(state.context, 1, &src_ptr, &src_len, &err);
            CL_CHECK(err);

            err = clBuildProgram(state.program, 1, &state.device, "-cl-mad-enable -cl-no-signed-zeros", nullptr, nullptr);
            if (err != CL_SUCCESS) {
                size_t log_size = 0;
                clGetProgramBuildInfo(state.program, state.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
                std::vector<char> build_log(log_size + 1, 0);
                clGetProgramBuildInfo(state.program, state.device, CL_PROGRAM_BUILD_LOG, log_size, build_log.data(), nullptr);
                GGML_ABORT("OpenCL 1.2 kernel build failed (%d):\\n%s\\n", err, build_log.data());
            }

            state.k_q4_0_gemv = clCreateKernel(state.program, "mul_mat_q4_0_f32_gemv", &err); CL_CHECK(err);           
			state.k_q4_0_gemm = clCreateKernel(state.program, "mul_mat_q4_0_f32_gemm", &err); CL_CHECK(err);
			state.k_f32_gemv  = clCreateKernel(state.program, "mul_mat_f32_f32_gemv",  &err); CL_CHECK(err);
            state.k_f32_gemm  = clCreateKernel(state.program, "mul_mat_f32_f32_gemm",  &err); CL_CHECK(err);
			state.k_add       = clCreateKernel(state.program, "op_add_f32",            &err); CL_CHECK(err);
			state.k_mul       = clCreateKernel(state.program, "op_mul_f32",            &err); CL_CHECK(err);
			state.k_scale     = clCreateKernel(state.program, "op_scale_f32",          &err); CL_CHECK(err);
			state.k_gelu      = clCreateKernel(state.program, "op_gelu_f32",           &err); CL_CHECK(err);
			state.k_rms_norm  = clCreateKernel(state.program, "op_rms_norm_f32",       &err); CL_CHECK(err);
			state.k_rope      = clCreateKernel(state.program, "op_rope_f32",           &err); CL_CHECK(err);
			state.k_soft_max  = clCreateKernel(state.program, "op_soft_max_f32",       &err); CL_CHECK(err);

            GGML_LOG_INFO("ggml_opencl_legacy: initialized GPU '%s' (VRAM: %zu MB)\n",
                          state.device_name.c_str(), state.vram_total / (1024 * 1024));
            break;
        }
    }

    return state;
}

// ============================================================================
// 2. VRAM Buffer Interface (Pins Gemma 3 1B Q4_0 Weights in GPU VRAM)
// ============================================================================

struct ggml_backend_ocl_buffer_context {
    cl_mem mem;
    size_t size;
};

static void ggml_backend_ocl_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_ocl_buffer_context *)buffer->context;
    if (ctx->mem) {
        clReleaseMemObject(ctx->mem);
    }
    delete ctx;
}

static void * ggml_backend_ocl_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *)0x1000;
}

static void ggml_backend_ocl_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_ocl_buffer_context *)buffer->context;
    auto & ocl = get_ocl_state();
    size_t tensor_offset = (size_t)tensor->data - (size_t)ggml_backend_ocl_buffer_get_base(buffer);
    CL_CHECK(clEnqueueWriteBuffer(ocl.queue, ctx->mem, CL_TRUE, tensor_offset + offset, size, data, 0, nullptr, nullptr));
}

static void ggml_backend_ocl_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_ocl_buffer_context *)buffer->context;
    auto & ocl = get_ocl_state();
    size_t tensor_offset = (size_t)tensor->data - (size_t)ggml_backend_ocl_buffer_get_base(buffer);
    CL_CHECK(clEnqueueReadBuffer(ocl.queue, ctx->mem, CL_TRUE, tensor_offset + offset, size, data, 0, nullptr, nullptr));
}

static void ggml_backend_ocl_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_ocl_buffer_context *)buffer->context;
    auto & ocl = get_ocl_state();
    CL_CHECK(clEnqueueFillBuffer(ocl.queue, ctx->mem, &value, sizeof(value), 0, ctx->size, 0, nullptr, nullptr));
    clFinish(ocl.queue);
}

static const struct ggml_backend_buffer_i ggml_backend_ocl_buffer_i = {
    /* .free_buffer     = */ ggml_backend_ocl_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_ocl_buffer_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_ocl_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_ocl_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_ocl_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// Buffer Type Interface

static const char * ggml_backend_ocl_buft_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "OpenCL-Legacy";
}

static ggml_backend_buffer_t ggml_backend_ocl_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto & ocl = get_ocl_state();
    cl_int err = CL_SUCCESS;
    cl_mem mem = clCreateBuffer(ocl.context, CL_MEM_READ_WRITE, size, nullptr, &err);
    if (err != CL_SUCCESS) {
        GGML_LOG_ERROR("ggml_opencl_legacy: failed to allocate %zu MB VRAM (err=%d)\n", size / (1024 * 1024), err);
        return nullptr;
    }

    auto * ctx = new ggml_backend_ocl_buffer_context{ mem, size };
    return ggml_backend_buffer_init(buft, ggml_backend_ocl_buffer_i, ctx, size);
}

static size_t ggml_backend_ocl_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 128;
}

static bool ggml_backend_ocl_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return false;
}

static const struct ggml_backend_buffer_type_i ggml_backend_ocl_buft_i = {
    /* .get_name         = */ ggml_backend_ocl_buft_get_name,
    /* .alloc_buffer     = */ ggml_backend_ocl_buft_alloc_buffer,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ ggml_backend_ocl_buft_get_alignment,
    /* .get_max_size     = */ NULL,
    /* .get_alloc_size   = */ NULL,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ ggml_backend_ocl_buft_is_host,
};

static ggml_backend_buffer_type_t ggml_backend_opencl_legacy_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_ocl_buft = {
        /* .iface   = */ ggml_backend_ocl_buft_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_opencl_legacy_reg(), 0),
        /* .context = */ nullptr,
    };
    return &ggml_backend_ocl_buft;
}

// ============================================================================
// 3. Backend Compute Interface (Step 2 Kernels Hook In Here)
// ============================================================================

struct ggml_backend_opencl_legacy_context {
    int dummy = 0;
};

static const char * ggml_backend_opencl_legacy_get_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "OpenCL-Legacy";
}

static void ggml_backend_opencl_legacy_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_opencl_legacy_context *)backend->context;
    delete ctx;
    delete backend;
}

static inline void get_tensor_cl_mem(const struct ggml_tensor * t, cl_mem & out_mem, cl_ulong & out_offset) {
    const struct ggml_tensor * base_t = t->view_src ? t->view_src : t;
    GGML_ASSERT(base_t->buffer != nullptr);
    auto * buf_ctx = (ggml_backend_ocl_buffer_context *)base_t->buffer->context;
    out_mem    = buf_ctx->mem;
    out_offset = (cl_ulong)((size_t)t->data - (size_t)ggml_backend_ocl_buffer_get_base(base_t->buffer));
}

static void ggml_opencl_legacy_mul_mat(ggml_opencl_legacy_state & ocl, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    cl_mem mem0 = nullptr, mem1 = nullptr, memd = nullptr;
    cl_ulong off0 = 0, off1 = 0, offd = 0;
    get_tensor_cl_mem(src0, mem0, off0);
    get_tensor_cl_mem(src1, mem1, off1);
    get_tensor_cl_mem(dst,  memd, offd);

    const int ne00 = (int)src0->ne[0], ne01 = (int)src0->ne[1], ne02 = (int)src0->ne[2], ne03 = (int)src0->ne[3];
    const int ne11 = (int)src1->ne[1], ne12 = (int)src1->ne[2], ne13 = (int)src1->ne[3];

    const cl_ulong nb01 = (cl_ulong)src0->nb[1], nb02 = (cl_ulong)src0->nb[2], nb03 = (cl_ulong)src0->nb[3];
    const cl_ulong nb11 = (cl_ulong)src1->nb[1], nb12 = (cl_ulong)src1->nb[2], nb13 = (cl_ulong)src1->nb[3];
    const cl_ulong nb1  = (cl_ulong)dst->nb[1],  nb2  = (cl_ulong)dst->nb[2],  nb3  = (cl_ulong)dst->nb[3];

    const int r2 = ne12 / ne02;
    const int r3 = ne13 / ne03;

    const bool is_gemv = (ne11 == 1);
    const bool is_q4_0 = (src0->type == GGML_TYPE_Q4_0);

    cl_kernel kernel = is_q4_0 ? (is_gemv ? ocl.k_q4_0_gemv : ocl.k_q4_0_gemm)
                               : (is_gemv ? ocl.k_f32_gemv  : ocl.k_f32_gemm);

    int arg = 0;
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &memd));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));

    if (is_gemv) {
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne02));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb01));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb02));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb03));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb12));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb13));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb2));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb3));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r2));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r3));

        size_t local[3]  = { 64, 1, 1 };
        size_t global[3] = { (size_t)ne01 * 64, (size_t)ne12, (size_t)ne13 };
        CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 3, nullptr, global, local, 0, nullptr, nullptr));
    } else {
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne02));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne11));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne12));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb01));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb02));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb03));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb11));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb12));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb13));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb1));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb2));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb3));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r2));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r3));

        //size_t m_padded  = (((size_t)ne01 + 63) / 64) * 64;
        //size_t local[3]  = { 64, 1, 1 };
        //size_t global[3] = { m_padded, (size_t)ne11, (size_t)(ne12 * ne13) };
        //CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 3, nullptr, global, local, 0, nullptr, nullptr));
		
		size_t global[3] = { (size_t)ne01, (size_t)ne11, (size_t)(ne12 * ne13) };
        CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 3, nullptr, global, nullptr, 0, nullptr, nullptr));
    }
}


static void ggml_opencl_legacy_bin_op(ggml_opencl_legacy_state & ocl, cl_kernel kernel, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    cl_mem mem0 = nullptr, mem1 = nullptr, memd = nullptr;
    cl_ulong off0 = 0, off1 = 0, offd = 0;
    get_tensor_cl_mem(src0, mem0, off0);
    get_tensor_cl_mem(src1, mem1, off1);
    get_tensor_cl_mem(dst,  memd, offd);

    int ne00 = (int)src0->ne[0], ne01 = (int)src0->ne[1], ne02 = (int)src0->ne[2], ne03 = (int)src0->ne[3];
    int ne10 = (int)src1->ne[0], ne11 = (int)src1->ne[1], ne12 = (int)src1->ne[2], ne13 = (int)src1->ne[3];
    cl_ulong nb00 = src0->nb[0], nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    cl_ulong nb10 = src1->nb[0], nb11 = src1->nb[1], nb12 = src1->nb[2], nb13 = src1->nb[3];
    cl_ulong nb0  = dst->nb[0],  nb1  = dst->nb[1],  nb2  = dst->nb[2],  nb3  = dst->nb[3];

    int arg = 0;
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem), &mem0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem), &mem1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem), &memd));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne00));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne01));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne02));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne03));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne10));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne11));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne12));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne13));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb3));

    size_t total = (size_t)ggml_nelements(dst);
    CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 1, nullptr, &total, nullptr, 0, nullptr, nullptr));
}

static void ggml_opencl_legacy_scale_or_gelu(ggml_opencl_legacy_state & ocl, struct ggml_tensor * dst, bool is_scale) {
    const struct ggml_tensor * src0 = dst->src[0];
    cl_mem mem0 = nullptr, memd = nullptr;
    cl_ulong off0 = 0, offd = 0;
    get_tensor_cl_mem(src0, mem0, off0);
    get_tensor_cl_mem(dst,  memd, offd);

    cl_kernel kernel = is_scale ? ocl.k_scale : ocl.k_gelu;
    int total = (int)ggml_nelements(dst);
    int arg = 0;
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem), &mem0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem), &memd));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &total));
    if (is_scale) {
        float scale = ggml_get_op_params_f32(dst, 0);
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(float), &scale));
    }
    size_t global = (size_t)total;
    CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr));
}

static void ggml_opencl_legacy_rms_norm(ggml_opencl_legacy_state & ocl, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    cl_mem mem0 = nullptr, memd = nullptr;
    cl_ulong off0 = 0, offd = 0;
    get_tensor_cl_mem(src0, mem0, off0);
    get_tensor_cl_mem(dst,  memd, offd);

    int ne00 = (int)src0->ne[0], ne01 = (int)src0->ne[1], ne02 = (int)src0->ne[2];
    cl_ulong nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    cl_ulong nb1  = dst->nb[1],  nb2  = dst->nb[2],  nb3  = dst->nb[3];
    float eps = ggml_get_op_params_f32(dst, 0);

    int arg = 0;
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(cl_mem), &mem0));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(cl_mem), &memd));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(int), &ne00));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(int), &ne01));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(int), &ne02));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(cl_ulong), &nb3));
    CL_CHECK(clSetKernelArg(ocl.k_rms_norm, arg++, sizeof(float), &eps));

    size_t nrows = (size_t)ggml_nrows(dst);
    CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, ocl.k_rms_norm, 1, nullptr, &nrows, nullptr, 0, nullptr, nullptr));
}

static void ggml_opencl_legacy_rope(ggml_opencl_legacy_state & ocl, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    cl_mem mem0 = nullptr, mem1 = nullptr, memd = nullptr;
    cl_ulong off0 = 0, off1 = 0, offd = 0;
    get_tensor_cl_mem(src0, mem0, off0);
    get_tensor_cl_mem(src1, mem1, off1);
    get_tensor_cl_mem(dst,  memd, offd);

    int ne00 = (int)src0->ne[0], ne01 = (int)src0->ne[1], ne02 = (int)src0->ne[2], ne03 = (int)src0->ne[3];
    cl_ulong nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    cl_ulong nb1  = dst->nb[1],  nb2  = dst->nb[2],  nb3  = dst->nb[3];

    int n_dims  = ((const int32_t *)dst->op_params)[1];
    int mode    = ((const int32_t *)dst->op_params)[2];
    int is_neox = (mode & GGML_ROPE_TYPE_NEOX) ? 1 : 0;
    float freq_base  = ggml_get_op_params_f32(dst, 5);
    float freq_scale = ggml_get_op_params_f32(dst, 6);

    int arg = 0;
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_mem), &mem0));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_mem), &mem1));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_ulong), &off1));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_mem), &memd));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(int), &ne00));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(int), &ne01));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(int), &ne02));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(int), &ne03));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(cl_ulong), &nb3));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(int), &n_dims));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(int), &is_neox));
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(float), &freq_base));
CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(float), &freq_scale));
size_t global[2] = { (size_t)(n_dims / 2), (size_t)ggml_nrows(dst) };
CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, ocl.k_rope, 2, nullptr, global, nullptr, 0, nullptr, nullptr));
}

static void ggml_opencl_legacy_soft_max(ggml_opencl_legacy_state & ocl, struct ggml_tensor * dst) {
const struct ggml_tensor * src0 = dst->src[0];
const struct ggml_tensor * src1 = dst->src[1];
cl_mem mem0 = nullptr, mem1 = nullptr, memd = nullptr;
cl_ulong off0 = 0, off1 = 0, offd = 0;
get_tensor_cl_mem(src0, mem0, off0);
get_tensor_cl_mem(dst,  memd, offd);
if (src1) {
get_tensor_cl_mem(src1, mem1, off1);
} else {
mem1 = mem0;
}

int has_mask    = src1 ? 1 : 0;
int mask_is_f16 = (src1 && src1->type == GGML_TYPE_F16) ? 1 : 0;
int ne00 = (int)src0->ne[0], ne01 = (int)src0->ne[1], ne02 = (int)src0->ne[2], ne03 = (int)src0->ne[3];
cl_ulong nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
int ne12 = src1 ? (int)src1->ne[2] : 1;
int ne13 = src1 ? (int)src1->ne[3] : 1;
cl_ulong nb11 = src1 ? src1->nb[1] : 0;
cl_ulong nb12 = src1 ? src1->nb[2] : 0;
cl_ulong nb13 = src1 ? src1->nb[3] : 0;
cl_ulong nb1  = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];
float scale   = ggml_get_op_params_f32(dst, 0);
int arg = 0;
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_mem), &mem0));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &off0));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_mem), &mem1));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &off1));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_mem), &memd));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &offd));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(int), &has_mask));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(int), &mask_is_f16));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(int), &ne00));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(int), &ne01));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(int), &ne02));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(int), &ne03));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &nb01));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &nb02));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &nb03));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(int), &ne12));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(int), &ne13));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &nb11));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &nb12));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &nb13));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &nb1));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &nb2));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(cl_ulong), &nb3));
CL_CHECK(clSetKernelArg(ocl.k_soft_max, arg++, sizeof(float), &scale));
size_t nrows = (size_t)ggml_nrows(dst);
CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, ocl.k_soft_max, 1, nullptr, &nrows, nullptr, 0, nullptr, nullptr));
}




static enum ggml_status ggml_backend_opencl_legacy_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_UNUSED(backend);
    auto & ocl = get_ocl_state();

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {

			case GGML_OP_MUL_MAT:
				ggml_opencl_legacy_mul_mat(ocl, node);
				break;
			case GGML_OP_ADD:
				ggml_opencl_legacy_bin_op(ocl, ocl.k_add, node);
				break;
			case GGML_OP_MUL:
				ggml_opencl_legacy_bin_op(ocl, ocl.k_mul, node);
				break;
			case GGML_OP_SCALE:
				ggml_opencl_legacy_scale_or_gelu(ocl, node, true);
				break;
			case GGML_OP_UNARY:
				ggml_opencl_legacy_scale_or_gelu(ocl, node, false);
				break;
			case GGML_OP_RMS_NORM:
				ggml_opencl_legacy_rms_norm(ocl, node);
				break;
			case GGML_OP_ROPE:
				ggml_opencl_legacy_rope(ocl, node);
				break;
			case GGML_OP_SOFT_MAX:
				ggml_opencl_legacy_soft_max(ocl, node);
				break;

            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;

            default:
                GGML_ABORT("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
        }
    }

    if (ocl.queue) {
        clFinish(ocl.queue);
    }
    return GGML_STATUS_SUCCESS;
}

static struct ggml_backend_i opencl_legacy_backend_i = {
    /* .get_name                = */ ggml_backend_opencl_legacy_get_name,
    /* .free                    = */ ggml_backend_opencl_legacy_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_opencl_legacy_graph_compute,
	/* .event_record            = */ NULL,
	/* .event_wait              = */ NULL,
	/* .graph_optimize          = */ NULL,
};
static ggml_guid_t ggml_backend_opencl_legacy_guid(void) {
static ggml_guid guid = { 0x75, 0x70, 0x4d, 0xaa, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11, 0x22, 0x33, 0x44 };
return &guid;
}
ggml_backend_t ggml_backend_opencl_legacy_init(void) {
auto * ctx = new ggml_backend_opencl_legacy_context;
return new ggml_backend {
/* .guid    = */ ggml_backend_opencl_legacy_guid(),
/* .iface   = */ opencl_legacy_backend_i,
/* .device  = */ ggml_backend_reg_dev_get(ggml_backend_opencl_legacy_reg(), 0),
/* .context = */ ctx,
};
}
bool ggml_backend_is_opencl_legacy(ggml_backend_t backend) {
return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_opencl_legacy_guid());
}
// ============================================================================
// 4. Device & Registry Interface (Exposes Radeon HD 7570M to -ngld 99)
// ============================================================================
static const char * ggml_backend_ocl_device_get_name(ggml_backend_dev_t dev) {
GGML_UNUSED(dev);
return "OpenCL0";
}
static const char * ggml_backend_ocl_device_get_description(ggml_backend_dev_t dev) {
GGML_UNUSED(dev);
return get_ocl_state().device_name.c_str();
}
static void ggml_backend_ocl_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
GGML_UNUSED(dev);
size_t vram = get_ocl_state().vram_total;
size_t safe_free = vram > (200 * 1024 * 1024) ? (vram - 200 * 1024 * 1024) : 0;
*free  = safe_free;
*total = vram;
}
static enum ggml_backend_dev_type ggml_backend_ocl_device_get_type(ggml_backend_dev_t dev) {
GGML_UNUSED(dev);
return GGML_BACKEND_DEVICE_TYPE_GPU;
}
static void ggml_backend_ocl_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
props->name        = ggml_backend_ocl_device_get_name(dev);
props->description = ggml_backend_ocl_device_get_description(dev);
props->type        = ggml_backend_ocl_device_get_type(dev);
ggml_backend_ocl_device_get_memory(dev, &props->memory_free, &props->memory_total);
props->caps = {
/* .async                 = */ false,
/* .host_buffer           = */ false,
/* .buffer_from_host_ptr  = */ false,
/* .events                = */ false,
/* .mmap_support          = */ false,
/* .fast_async_host_input = */ false,
};
}
static ggml_backend_t ggml_backend_ocl_device_init_backend(ggml_backend_dev_t dev, const char * params) {
GGML_UNUSED(dev);
GGML_UNUSED(params);
return ggml_backend_opencl_legacy_init();
}
static ggml_backend_buffer_type_t ggml_backend_ocl_device_get_buffer_type(ggml_backend_dev_t dev) {
GGML_UNUSED(dev);
return ggml_backend_opencl_legacy_buffer_type();
}
static bool ggml_backend_ocl_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
GGML_UNUSED(dev);
const struct ggml_tensor * src0 = op->src[0];
const struct ggml_tensor * src1 = op->src[1];
switch (op->op) {
case GGML_OP_NONE:
case GGML_OP_RESHAPE:
case GGML_OP_VIEW:
case GGML_OP_PERMUTE:
case GGML_OP_TRANSPOSE:
return true;


case GGML_OP_ADD:
case GGML_OP_MUL:
return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32;
case GGML_OP_SCALE:
return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && ggml_is_contiguous(src0) && ggml_is_contiguous(op);
case GGML_OP_UNARY:
return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
ggml_get_unary_op(op) == GGML_UNARY_OP_GELU &&
ggml_is_contiguous(src0) && ggml_is_contiguous(op);
case GGML_OP_RMS_NORM:
return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
case GGML_OP_ROPE:
return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I32 &&
op->src[2] == nullptr && src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
ggml_get_op_params_f32(op, 7) == 0.0f && ((const int32_t *)op->op_params)[15] == 0;
case GGML_OP_SOFT_MAX:
return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
op->src[2] == nullptr && ggml_get_op_params_f32(op, 1) == 0.0f &&
(!src1 || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32) &&
src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float);
case GGML_OP_MUL_MAT:
if (op->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) {
return false;
}
if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
return false;
}
return src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_F32;



default:
return false;
}
}
static bool ggml_backend_ocl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
GGML_UNUSED(dev);
return buft == ggml_backend_opencl_legacy_buffer_type();
}
static const struct ggml_backend_device_i ggml_backend_ocl_device_i = {
/* .get_name             = */ ggml_backend_ocl_device_get_name,
/* .get_description      = */ ggml_backend_ocl_device_get_description,
/* .get_memory           = */ ggml_backend_ocl_device_get_memory,
/* .get_type             = */ ggml_backend_ocl_device_get_type,
/* .get_props            = */ ggml_backend_ocl_device_get_props,
/* .init_backend         = */ ggml_backend_ocl_device_init_backend,
/* .get_buffer_type      = */ ggml_backend_ocl_device_get_buffer_type,
/* .get_host_buffer_type = */ NULL,
/* .buffer_from_host_ptr = */ NULL,
/* .supports_op          = */ ggml_backend_ocl_device_supports_op,
/* .supports_buft        = */ ggml_backend_ocl_device_supports_buft,
/* .offload_op           = */ NULL,
/* .event_new            = */ NULL,
/* .event_free           = */ NULL,
/* .event_synchronize    = */ NULL,
};
static const char * ggml_backend_opencl_legacy_reg_get_name(ggml_backend_reg_t reg) {
GGML_UNUSED(reg);
return "OpenCL-Legacy";
}
static size_t ggml_backend_opencl_legacy_reg_get_device_count(ggml_backend_reg_t reg) {
GGML_UNUSED(reg);
return get_ocl_state().device != nullptr ? 1 : 0;
}
static ggml_backend_dev_t ggml_backend_opencl_legacy_reg_get_device(ggml_backend_reg_t reg, size_t index) {
GGML_ASSERT(index == 0);
static ggml_backend_device ggml_backend_ocl_device = {
/* .iface   = */ ggml_backend_ocl_device_i,
/* .reg     = */ reg,
/* .context = */ nullptr,
};
return &ggml_backend_ocl_device;
}
static void * ggml_backend_opencl_legacy_get_proc_address(ggml_backend_reg_t reg, const char * name) {
GGML_UNUSED(reg);
GGML_UNUSED(name);
return NULL;
}
static const struct ggml_backend_reg_i ggml_backend_opencl_legacy_reg_i = {
/* .get_name         = */ ggml_backend_opencl_legacy_reg_get_name,
/* .get_device_count = */ ggml_backend_opencl_legacy_reg_get_device_count,
/* .get_device       = */ ggml_backend_opencl_legacy_reg_get_device,
/* .get_proc_address = */ ggml_backend_opencl_legacy_get_proc_address,
};
ggml_backend_reg_t ggml_backend_opencl_legacy_reg(void) {
static struct ggml_backend_reg ggml_backend_ocl_reg = {
/* .api_version = */ GGML_BACKEND_API_VERSION,
/* .iface       = */ ggml_backend_opencl_legacy_reg_i,
/* .context     = */ NULL,
};
return &ggml_backend_ocl_reg;
}
GGML_BACKEND_DL_IMPL(ggml_backend_opencl_legacy_reg)
