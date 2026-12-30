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
#include <chrono>
#include <unordered_map>
#include <cstdio>
#include <functional>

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
	cl_kernel		 k_cpy 		 = nullptr;
	cl_kernel		 k_set_rows	 = nullptr;
	cl_kernel		 k_get_rows_q8_0 = nullptr;
    cl_kernel        k_f16_gemv  = nullptr;
    cl_kernel        k_f16_gemm  = nullptr;
	//cl_kernel        k_q4_0_gemv_b4 = nullptr;
	cl_kernel		 k_glu = nullptr;
	cl_kernel		k_q8_0_gemv = nullptr;
	cl_kernel		k_get_rows_f32 = nullptr;
	cl_kernel 		k_q4_0_gemv_coal = nullptr;
	cl_kernel 		k_q4_0_gemm_coal = nullptr;
	cl_kernel 		k_q4_0_gemv_tex  = nullptr;
	cl_kernel 		k_q4_0_gemm_tex  = nullptr;
	cl_kernel 		k_q4_0_gemv_tex_dual = nullptr;
	cl_kernel 		k_q4_0_gemv_tex_triple = nullptr;
	cl_kernel 		k_q4_0_gemv_tex_glu    = nullptr;
	cl_kernel 		k_q8_0_gemv_tex        = nullptr;
	cl_kernel 		k_q8_0_gemm_tex        = nullptr;
	cl_kernel 		k_q8_0_gemv_tex_triple = nullptr;
	cl_kernel 		k_q8_0_gemv_tex_glu    = nullptr;
	cl_kernel		k_add_vec4 = nullptr;
	cl_kernel		k_mul_vec4 = nullptr;
	cl_kernel		k_q4_0_gemm_tex_ximg = nullptr;
	cl_kernel		k_q8_0_gemm_tex_ximg = nullptr;

	cl_mem          x_img = nullptr;
	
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

            //const char * src_ptr = OCL_LEGACY_KERNELS_SRC;
            //size_t src_len = std::strlen(src_ptr);
            //state.program = clCreateProgramWithSource(state.context, 1, &src_ptr, &src_len, &err);
            //CL_CHECK(err);
			//
            //err = clBuildProgram(state.program, 1, &state.device, "-cl-mad-enable -cl-no-signed-zeros", nullptr, nullptr);
            //if (err != CL_SUCCESS) {
            //    size_t log_size = 0;
            //    clGetProgramBuildInfo(state.program, state.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
            //    std::vector<char> build_log(log_size + 1, 0);
            //    clGetProgramBuildInfo(state.program, state.device, CL_PROGRAM_BUILD_LOG, log_size, build_log.data(), nullptr);
            //    GGML_ABORT("OpenCL 1.2 kernel build failed (%d):\\n%s\\n", err, build_log.data());
            //}

			//OpenCL program binary cache to bypass runtime OpenCL C JIT compiler after first run.
            const char * src_ptr   = OCL_LEGACY_KERNELS_SRC;
            size_t       src_len   = std::strlen(src_ptr);
            const char * build_opt = "-cl-mad-enable -cl-no-signed-zeros";

            // Compute a content hash over kernel source + device name + build options
            size_t hash_val = std::hash<std::string>{}(std::string(src_ptr, src_len));
            hash_val ^= std::hash<std::string>{}(state.device_name) + 0x9e3779b9 + (hash_val << 6) + (hash_val >> 2);
            hash_val ^= std::hash<std::string>{}(build_opt)         + 0x9e3779b9 + (hash_val << 6) + (hash_val >> 2);

            char cache_path[128];
            std::snprintf(cache_path, sizeof(cache_path), "ocl_legacy_cache_%016zx.bin", hash_val);

            bool loaded_from_cache = false;
            if (FILE * f = std::fopen(cache_path, "rb")) {
                std::fseek(f, 0, SEEK_END);
                long fsize = std::ftell(f);
                std::fseek(f, 0, SEEK_SET);
                if (fsize > 0) {
                    std::vector<unsigned char> bin((size_t)fsize);
                    if (std::fread(bin.data(), 1, (size_t)fsize, f) == (size_t)fsize) {
                        const unsigned char * bin_ptr = bin.data();
                        size_t bin_len = bin.size();
                        cl_int bin_status = CL_SUCCESS;
                        state.program = clCreateProgramWithBinary(state.context, 1, &state.device, &bin_len, &bin_ptr, &bin_status, &err);
                        if (err == CL_SUCCESS && bin_status == CL_SUCCESS) {
                            err = clBuildProgram(state.program, 1, &state.device, build_opt, nullptr, nullptr);
                            if (err == CL_SUCCESS) {
                                loaded_from_cache = true;
                                fprintf(stderr, "[ocl-diag] loaded cached OpenCL binary '%s' (%zu bytes)\n", cache_path, bin_len);
                            } else {
                                clReleaseProgram(state.program);
                                state.program = nullptr;
                            }
                        }
                    }
                }
                std::fclose(f);
            }

            if (!loaded_from_cache) {
                state.program = clCreateProgramWithSource(state.context, 1, &src_ptr, &src_len, &err);
                CL_CHECK(err);

                err = clBuildProgram(state.program, 1, &state.device, build_opt, nullptr, nullptr);
                if (err != CL_SUCCESS) {
                    size_t log_size = 0;
                    clGetProgramBuildInfo(state.program, state.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
                    std::vector<char> build_log(log_size + 1, 0);
                    clGetProgramBuildInfo(state.program, state.device, CL_PROGRAM_BUILD_LOG, log_size, build_log.data(), nullptr);
                    GGML_ABORT("OpenCL 1.2 kernel build failed (%d):\n%s\n", err, build_log.data());
                }

                // Save compiled binary to disk for instant future startups
                size_t bin_size = 0;
                if (clGetProgramInfo(state.program, CL_PROGRAM_BINARY_SIZES, sizeof(size_t), &bin_size, nullptr) == CL_SUCCESS && bin_size > 0) {
                    std::vector<unsigned char> bin(bin_size);
                    unsigned char * bin_ptr = bin.data();
                    if (clGetProgramInfo(state.program, CL_PROGRAM_BINARIES, sizeof(unsigned char *), &bin_ptr, nullptr) == CL_SUCCESS) {
                        if (FILE * f = std::fopen(cache_path, "wb")) {
                            std::fwrite(bin.data(), 1, bin_size, f);
                            std::fclose(f);
                            fprintf(stderr, "[ocl-diag] saved OpenCL binary cache '%s' (%zu bytes)\n", cache_path, bin_size);
                        }
                    }
                }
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
            state.k_cpy       = clCreateKernel(state.program, "op_cpy_f32",            &err); CL_CHECK(err);
            state.k_set_rows  = clCreateKernel(state.program, "op_set_rows_f32",       &err); CL_CHECK(err);
            state.k_get_rows_q8_0 = clCreateKernel(state.program, "op_get_rows_q8_0_f32", &err); CL_CHECK(err);
			state.k_f16_gemv  = clCreateKernel(state.program, "mul_mat_f16_f32_gemv",  &err); CL_CHECK(err);
			state.k_f16_gemm  = clCreateKernel(state.program, "mul_mat_f16_f32_gemm",  &err); CL_CHECK(err);
            //state.k_q4_0_gemv_b4 = clCreateKernel(state.program, "mul_mat_q4_0_f32_gemv_batch4", &err); CL_CHECK(err);
			state.k_glu = clCreateKernel(state.program, "op_glu_f32", &err); CL_CHECK(err);
			state.k_q8_0_gemv    = clCreateKernel(state.program, "mul_mat_q8_0_f32_gemv", &err); CL_CHECK(err);
			state.k_get_rows_f32 = clCreateKernel(state.program, "op_get_rows_f32_f32",   &err); CL_CHECK(err);			
			state.k_q4_0_gemm_coal = clCreateKernel(state.program, "mul_mat_q4_0_f32_gemm_coalesced", &err); CL_CHECK(err);
			state.k_q4_0_gemv_coal = clCreateKernel(state.program, "mul_mat_q4_0_f32_gemv_coalesced", &err); CL_CHECK(err);
			state.k_q4_0_gemv_tex  = clCreateKernel(state.program, "mul_mat_q4_0_f32_gemv_tex",       &err); CL_CHECK(err);
			state.k_q4_0_gemm_tex  = clCreateKernel(state.program, "mul_mat_q4_0_f32_gemm_tex",       &err); CL_CHECK(err);
			state.k_q4_0_gemv_tex_dual = clCreateKernel(state.program, "mul_mat_q4_0_f32_gemv_tex_dual", &err); CL_CHECK(err);
			state.k_q4_0_gemv_tex_triple = clCreateKernel(state.program, "mul_mat_q4_0_f32_gemv_tex_triple", &err); CL_CHECK(err);
			state.k_q4_0_gemv_tex_glu    = clCreateKernel(state.program, "mul_mat_q4_0_f32_gemv_tex_glu",    &err); CL_CHECK(err);
			state.k_q8_0_gemv_tex        = clCreateKernel(state.program, "mul_mat_q8_0_f32_gemv_tex",        &err); CL_CHECK(err);
			state.k_q8_0_gemm_tex        = clCreateKernel(state.program, "mul_mat_q8_0_f32_gemm_tex",        &err); CL_CHECK(err);
			state.k_q8_0_gemv_tex_triple = clCreateKernel(state.program, "mul_mat_q8_0_f32_gemv_tex_triple", &err); CL_CHECK(err);
			state.k_q8_0_gemv_tex_glu    = clCreateKernel(state.program, "mul_mat_q8_0_f32_gemv_tex_glu",    &err); CL_CHECK(err);
			state.k_add_vec4 = clCreateKernel(state.program, "op_add_f32_vec4", &err); CL_CHECK(err);
			state.k_mul_vec4 = clCreateKernel(state.program, "op_mul_f32_vec4", &err); CL_CHECK(err);
			state.k_q4_0_gemm_tex_ximg = clCreateKernel(state.program, "mul_mat_q4_0_f32_gemm_tex_ximg", &err); CL_CHECK(err);
			state.k_q8_0_gemm_tex_ximg = clCreateKernel(state.program, "mul_mat_q8_0_f32_gemm_tex_ximg", &err); CL_CHECK(err);


			// Kernel spill & max workgroup diagnostics
			auto log_kernel_info = [&](const char * name, cl_kernel k) {
				cl_ulong priv_mem = 0;
				size_t max_wg = 0;
				clGetKernelWorkGroupInfo(k, state.device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(priv_mem), &priv_mem, nullptr);
				clGetKernelWorkGroupInfo(k, state.device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, nullptr);
				fprintf(stderr, "[ocl-diag] %-28s | spill_bytes=%llu | max_wg=%zu\n",
						name, (unsigned long long)priv_mem, max_wg);
			};
			log_kernel_info("q4_0_gemv_tex",        state.k_q4_0_gemv_tex);
			log_kernel_info("q4_0_gemm_tex",        state.k_q4_0_gemm_tex);
			log_kernel_info("q4_0_gemm_tex_ximg",    state.k_q4_0_gemm_tex_ximg);
			log_kernel_info("q8_0_gemv_tex",        state.k_q8_0_gemv_tex);
			log_kernel_info("q8_0_gemm_tex",        state.k_q8_0_gemm_tex);
			log_kernel_info("q8_0_gemv_tex_triple", state.k_q8_0_gemv_tex_triple);
			log_kernel_info("q8_0_gemv_tex_glu",    state.k_q8_0_gemv_tex_glu);
			log_kernel_info("q8_0_gemm_tex_ximg",    state.k_q8_0_gemm_tex_ximg);
			

			// Allocate a reusable x_img
            {
                cl_image_format fmt_x = { CL_RGBA, CL_FLOAT };
                cl_image_desc desc_x = {};
                desc_x.image_type   = CL_MEM_OBJECT_IMAGE2D;
                desc_x.image_width  = 16384;
				desc_x.image_height = 64;
                cl_int x_err = CL_SUCCESS;
                state.x_img = clCreateImage(state.context, CL_MEM_READ_ONLY, &fmt_x, &desc_x, nullptr, &x_err);
                if (x_err != CL_SUCCESS) {
                    fprintf(stderr, "[ocl-diag] WARNING: failed to create x_img (%d)\n", x_err);
                    state.x_img = nullptr;
                }
            }


            GGML_LOG_INFO("ggml_opencl_legacy: initialized GPU '%s' (VRAM: %zu MB)\n",
                          state.device_name.c_str(), state.vram_total / (1024 * 1024));

			size_t img_w = 0, img_h = 0;
            clGetDeviceInfo(state.device, CL_DEVICE_IMAGE2D_MAX_WIDTH,  sizeof(img_w), &img_w, nullptr);
            clGetDeviceInfo(state.device, CL_DEVICE_IMAGE2D_MAX_HEIGHT, sizeof(img_h), &img_h, nullptr);
            char exts[2048] = {0};
            clGetDeviceInfo(state.device, CL_DEVICE_EXTENSIONS, sizeof(exts), exts, nullptr);
            fprintf(stderr, "[ocl-diag] image2d max=%zux%zu | image2d_from_buffer=%s\n",
                    img_w, img_h, std::strstr(exts, "cl_khr_image2d_from_buffer") ? "YES" : "NO");


			//Measure bandwidth
			{
				const size_t copy_bytes = 32 * 1024 * 1024; // 32 MB
				cl_mem b1 = clCreateBuffer(state.context, CL_MEM_READ_WRITE, copy_bytes, nullptr, &err);
				cl_mem b2 = clCreateBuffer(state.context, CL_MEM_READ_WRITE, copy_bytes, nullptr, &err);
				clEnqueueCopyBuffer(state.queue, b1, b2, 0, 0, copy_bytes, 0, nullptr, nullptr);
				clFinish(state.queue);

				auto t0 = std::chrono::high_resolution_clock::now();
				for (int i = 0; i < 20; i++) {
					clEnqueueCopyBuffer(state.queue, b1, b2, 0, 0, copy_bytes, 0, nullptr, nullptr);
				}
				clFinish(state.queue);
				double ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count() / 20.0;
				// Read 32 MB + Write 32 MB = 64 MB total traffic per copy
				double gbps = ((copy_bytes * 2.0) / (1024.0 * 1024.0 * 1024.0)) / (ms / 1000.0);
				fprintf(stderr, "[ocl-diag] Raw VRAM copy bandwidth: %.2f GB/s\n", gbps);

				clReleaseMemObject(b1);
				clReleaseMemObject(b2);
			}

            break;
        }
    }

    return state;
}

// ============================================================================
// 2. VRAM Buffer Interface (Pins Gemma 3 1B Q4_0 Weights in GPU VRAM)
// ============================================================================

struct ocl_q4_0_tex_entry {
    cl_mem scales_img = nullptr;
    cl_mem quants_img = nullptr;
};

struct ggml_backend_ocl_buffer_context {
    cl_mem mem;
    size_t size;
    std::unordered_map<size_t, ocl_q4_0_tex_entry> tex_map;
};

static void ggml_backend_ocl_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_ocl_buffer_context *)buffer->context;
    for (auto & kv : ctx->tex_map) {
        if (kv.second.scales_img) clReleaseMemObject(kv.second.scales_img);
        if (kv.second.quants_img) clReleaseMemObject(kv.second.quants_img);
    }
    if (ctx->mem) {
        clReleaseMemObject(ctx->mem);
    }
    delete ctx;
}



static void * ggml_backend_ocl_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *)0x1000;
}


// Helper: compute aligned offset where packed uint4 quants start inside a repacked Q4_0 slice
static inline size_t q4_0_repacked_quants_offset(int ne00, int ne01) {
    size_t num_blocks = (size_t)(ne00 >> 5);
    size_t scales_bytes = num_blocks * (size_t)ne01 * sizeof(uint16_t);
    return (scales_bytes + 15) & ~(size_t)15; // 16-byte align for uint4
}

static inline size_t q4_0_repacked_slice_bytes(int ne00, int ne01) {
    size_t num_blocks = (size_t)(ne00 >> 5);
    return q4_0_repacked_quants_offset(ne00, ne01) + num_blocks * (size_t)ne01 * 16;
}

static inline bool is_repackable_q4_0(const struct ggml_tensor * t) {
    return t->type == GGML_TYPE_Q4_0 &&
           (t->ne[0] % 32 == 0) &&
           t->ne[1] > 1 &&
           t->ne[3] == 1 &&
           t->nb[0] == 18;
}

static inline bool is_repackable_q8_0(const struct ggml_tensor * t) {
    return t->type == GGML_TYPE_Q8_0 &&
           (t->ne[0] % 32 == 0) &&
           t->ne[1] > 1 &&
           t->ne[3] == 1 &&
           t->nb[0] == 34;
}



static void ggml_backend_ocl_buffer_set_tensor(
        ggml_backend_buffer_t buffer, struct ggml_tensor * tensor,
        const void * data, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_ocl_buffer_context *)buffer->context;
    auto & ocl = get_ocl_state();
    size_t tensor_offset = (size_t)tensor->data - (size_t)ggml_backend_ocl_buffer_get_base(buffer);

    static int repacked_count = 0;
    static int skipped_chunk_count = 0;

    if (is_repackable_q4_0(tensor)) {
        if (offset == 0 && size == ggml_nbytes(tensor)) {
            const int ne00 = (int)tensor->ne[0];
            const int ne01 = (int)tensor->ne[1];
            const int ne02 = (int)tensor->ne[2];
            const int num_blocks = ne00 >> 5;

            const size_t q_off       = q4_0_repacked_quants_offset(ne00, ne01);
            const size_t slice_bytes = q4_0_repacked_slice_bytes(ne00, ne01);
            const size_t total_bytes = slice_bytes * (size_t)ne02;

            if (tensor_offset + total_bytes <= ctx->size) {
                if (repacked_count < 3) {
                    fprintf(stderr, "[ocl-diag] repacking Q4_0 tensor '%s' [%d, %d, %d] (%zu bytes)\n",
                            tensor->name, ne00, ne01, ne02, total_bytes);
                }
                repacked_count++;

                std::vector<uint8_t> repacked(total_bytes, 0);
                const uint8_t * src_bytes = (const uint8_t *)data;

                for (int i02 = 0; i02 < ne02; i02++) {
                    const uint8_t * src_slice = src_bytes + (size_t)i02 * tensor->nb[2];
                    uint8_t       * dst_slice = repacked.data() + (size_t)i02 * slice_bytes;

                    uint16_t * dst_scales = (uint16_t *)dst_slice;
                    uint8_t  * dst_quants = dst_slice + q_off;

                    for (int m = 0; m < ne01; m++) {
                        const uint8_t * row = src_slice + (size_t)m * tensor->nb[1];
                        for (int b = 0; b < num_blocks; b++) {
                            const uint8_t * blk = row + (size_t)b * 18;
                            size_t idx = (size_t)b * (size_t)ne01 + (size_t)m;
                            std::memcpy(&dst_scales[idx], blk, 2);
                            std::memcpy(dst_quants + idx * 16, blk + 2, 16);
                        }
                    }
                }

				// Create 2D textures so TeraScale 2 uses its L1/L2 Texture Cache!
                size_t tex_w = (size_t)ne01;
                size_t tex_h = (size_t)num_blocks * (size_t)ne02;
                if (tex_w <= 16384 && tex_h <= 16384) {
                    std::vector<uint16_t> tex_scales(tex_w * tex_h);
                    std::vector<uint8_t>  tex_quants(tex_w * tex_h * 16);

                    for (int i02 = 0; i02 < ne02; i02++) {
                        const uint8_t  * src_slice  = repacked.data() + (size_t)i02 * slice_bytes;
                        const uint16_t * s_scales   = (const uint16_t *)src_slice;
                        const uint8_t  * s_quants   = src_slice + q_off;

                        size_t row_off = (size_t)i02 * (size_t)num_blocks * tex_w;
                        std::memcpy(tex_scales.data() + row_off, s_scales, (size_t)num_blocks * tex_w * sizeof(uint16_t));
                        std::memcpy(tex_quants.data() + row_off * 16, s_quants, (size_t)num_blocks * tex_w * 16);
                    }

                    cl_int img_err1 = CL_SUCCESS, img_err2 = CL_SUCCESS;
                    cl_image_format fmt_scales = { CL_R,    CL_HALF_FLOAT };
                    cl_image_format fmt_quants = { CL_RGBA, CL_UNSIGNED_INT32 };

                    cl_image_desc desc_s = {};
                    desc_s.image_type   = CL_MEM_OBJECT_IMAGE2D;
                    desc_s.image_width  = tex_w;
                    desc_s.image_height = tex_h;

                    cl_image_desc desc_q = {};
                    desc_q.image_type   = CL_MEM_OBJECT_IMAGE2D;
                    desc_q.image_width  = tex_w;
                    desc_q.image_height = tex_h;

                    cl_mem s_img = clCreateImage(ocl.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fmt_scales, &desc_s, tex_scales.data(), &img_err1);
                    cl_mem q_img = clCreateImage(ocl.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fmt_quants, &desc_q, tex_quants.data(), &img_err2);


                    if (img_err1 == CL_SUCCESS && img_err2 == CL_SUCCESS) {
                        auto it = ctx->tex_map.find(tensor_offset);
                        if (it != ctx->tex_map.end()) {
                            if (it->second.scales_img) clReleaseMemObject(it->second.scales_img);
                            if (it->second.quants_img) clReleaseMemObject(it->second.quants_img);
                        }
                        ctx->tex_map[tensor_offset] = { s_img, q_img };
                        if (repacked_count <= 3) {
                            fprintf(stderr, "[ocl-diag] uploaded texture2D (%zux%zu) for '%s'\n", tex_w, tex_h, tensor->name);
                        }
                        return;
                    } else {
                        if (s_img) clReleaseMemObject(s_img);
                        if (q_img) clReleaseMemObject(q_img);
                        fprintf(stderr, "[ocl-diag] WARNING: clCreateImage failed (%d, %d) on '%s', falling back to buffer\n",
                                img_err1, img_err2, tensor->name);
                    }
                }

                CL_CHECK(clEnqueueWriteBuffer(ocl.queue, ctx->mem, CL_TRUE, tensor_offset, total_bytes, repacked.data(), 0, nullptr, nullptr));
                return;




            } else {
                fprintf(stderr, "[ocl-diag] WARNING: buffer too small to repack '%s' (need %zu, max %zu)\n",
                        tensor->name, tensor_offset + total_bytes, ctx->size);
            }
        } else {
            if (skipped_chunk_count < 3) {
                fprintf(stderr, "[ocl-diag] WARNING: chunked Q4_0 upload on '%s' (offset=%zu, size=%zu vs total=%zu)\n",
                        tensor->name, offset, size, ggml_nbytes(tensor));
            }
            skipped_chunk_count++;
        }
    }


	// Q8_0 texture upload block: CL_RGBA CL_UNSIGNED_INT32 (16 bytes/texel -> 2 texels per 32-weight block)
	if (is_repackable_q8_0(tensor) && offset == 0 && size == ggml_nbytes(tensor)) {
        const int ne00 = (int)tensor->ne[0];
        const int ne01 = (int)tensor->ne[1];
        const int ne02 = (int)tensor->ne[2];
        const int num_blocks = ne00 >> 5;

        // Coalesced scales texture: width = ne01 (matches wavefront m), height = num_blocks * ne02
        size_t s_w   = (size_t)ne01;
        size_t s_h   = (size_t)num_blocks * (size_t)ne02;
        size_t q_w   = (size_t)num_blocks * 2; // 2 uint4 texels (32 bytes) per Q8_0 block
        size_t tex_h = (size_t)ne01 * (size_t)ne02;

        if (s_w <= 16384 && s_h <= 16384 && q_w <= 16384 && tex_h <= 16384) {
            std::vector<float>   tex_scales(s_w * s_h);
            std::vector<uint8_t> tex_quants(q_w * tex_h * 16);
            const uint8_t * src_bytes = (const uint8_t *)data;

            for (int i02 = 0; i02 < ne02; i02++) {
                const uint8_t * src_slice = src_bytes + (size_t)i02 * tensor->nb[2];
                float * dst_s_slice = tex_scales.data() + (size_t)i02 * (size_t)num_blocks * s_w;

                for (int m = 0; m < ne01; m++) {
                    const uint8_t * row = src_slice + (size_t)m * tensor->nb[1];
                    size_t y = (size_t)i02 * (size_t)ne01 + (size_t)m;
                    uint8_t * dst_q = tex_quants.data() + y * q_w * 16;

                    for (int b = 0; b < num_blocks; b++) {
                        const uint8_t * blk = row + (size_t)b * 34;
                        uint16_t h_bits = 0;
                        std::memcpy(&h_bits, blk, 2);
                        dst_s_slice[(size_t)b * s_w + (size_t)m] = ggml_fp16_to_fp32(h_bits);
                        std::memcpy(dst_q + (size_t)b * 32, blk + 2, 32);
                    }
                }
            }

            cl_int img_err1 = CL_SUCCESS, img_err2 = CL_SUCCESS;
            cl_image_format fmt_scales = { CL_R,    CL_FLOAT };
            cl_image_format fmt_quants = { CL_RGBA, CL_UNSIGNED_INT32 };

            cl_image_desc desc_s = {};
            desc_s.image_type   = CL_MEM_OBJECT_IMAGE2D;
            desc_s.image_width  = s_w;
            desc_s.image_height = s_h;

            cl_image_desc desc_q = {};
            desc_q.image_type   = CL_MEM_OBJECT_IMAGE2D;
            desc_q.image_width  = q_w;
            desc_q.image_height = tex_h;

            cl_mem s_img = clCreateImage(ocl.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fmt_scales, &desc_s, tex_scales.data(), &img_err1);
            cl_mem q_img = clCreateImage(ocl.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &fmt_quants, &desc_q, tex_quants.data(), &img_err2);

            if (img_err1 == CL_SUCCESS && img_err2 == CL_SUCCESS) {
                auto it = ctx->tex_map.find(tensor_offset);
                if (it != ctx->tex_map.end()) {
                    if (it->second.scales_img) clReleaseMemObject(it->second.scales_img);
                    if (it->second.quants_img) clReleaseMemObject(it->second.quants_img);
                }
                ctx->tex_map[tensor_offset] = { s_img, q_img };
                if (repacked_count < 3) {
                    fprintf(stderr, "[ocl-diag] uploaded Q8_0 coalesced scales (%zux%zu) + UINT32x4 (%zux%zu) for '%s'\n",
                            s_w, s_h, q_w, tex_h, tensor->name);
                }
                repacked_count++;
                return;
            }
            if (s_img) clReleaseMemObject(s_img);
            if (q_img) clReleaseMemObject(q_img);
        }
    }

	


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
    size_t alloc_size = size + 4096;
    cl_mem mem = clCreateBuffer(ocl.context, CL_MEM_READ_WRITE, alloc_size, nullptr, &err);
    if (err != CL_SUCCESS) {
        GGML_LOG_ERROR("ggml_opencl_legacy: failed to allocate %zu MB VRAM (err=%d)\n", alloc_size / (1024 * 1024), err);
        return nullptr;
    }

    auto * ctx = new ggml_backend_ocl_buffer_context{ mem, alloc_size };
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


static inline bool stage_x_to_image(ggml_opencl_legacy_state & ocl, cl_mem mem_x, cl_ulong off_x, int ne00, int ne11 = 1, cl_ulong nb11 = 0) {
    if (!ocl.x_img || (ne00 & 3) != 0 || (ne00 >> 2) > 16384 || ne11 < 1 || ne11 > 64) {
        return false;
    }
    if (ne11 > 1 && nb11 != (cl_ulong)ne00 * sizeof(float)) {
        return false;
    }
    size_t origin[3] = { 0, 0, 0 };
    size_t region[3] = { (size_t)(ne00 >> 2), (size_t)ne11, 1 };
    CL_CHECK(clEnqueueCopyBufferToImage(ocl.queue, mem_x, ocl.x_img, (size_t)off_x, origin, region, 0, nullptr, nullptr));
    return true;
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

    const bool is_q4_0 = (src0->type == GGML_TYPE_Q4_0);
    const bool is_q8_0 = (src0->type == GGML_TYPE_Q8_0);
    const bool is_f16  = (src0->type == GGML_TYPE_F16);


	// ========================================================================
    // 0a. Hardware Texture-Cached Q4_0 Fast Path (TeraScale 2 L1/L2 Tex Cache)
    // ========================================================================
    if (is_q4_0 && src0->view_src == nullptr && src0->buffer != nullptr && is_repackable_q4_0(src0)) {
        auto * buf0_ctx = (ggml_backend_ocl_buffer_context *)src0->buffer->context;
        auto tex_it = buf0_ctx->tex_map.find((size_t)off0);
        if (tex_it != buf0_ctx->tex_map.end() && tex_it->second.scales_img && tex_it->second.quants_img) {
            cl_mem s_img = tex_it->second.scales_img;
            cl_mem q_img = tex_it->second.quants_img;

			if (ne12 == 1 && ne13 == 1 && stage_x_to_image(ocl, mem1, off1, ne00, ne11, nb11)) {
				if (ne11 == 1) {
					cl_kernel kernel = ocl.k_q4_0_gemv_tex;
					int arg = 0;
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s_img));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q_img));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &ocl.x_img));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &memd));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));

					size_t global = (size_t)ne01;
					CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr));
					return;
				} else {
					cl_kernel kernel = ocl.k_q4_0_gemm_tex_ximg;
					int arg = 0;
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s_img));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q_img));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &ocl.x_img));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &memd));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne11));
					CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb1));

					size_t global[2] = { (size_t)ne01, (size_t)ne11 };
					CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 2, nullptr, global, nullptr, 0, nullptr, nullptr));
					return;
				}
			}

            if (ne11 == 1) {
                cl_kernel kernel = ocl.k_q4_0_gemv_tex;
                int arg = 0;
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s_img));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q_img));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &memd));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb12));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb13));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb2));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb3));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r3));


				size_t global[3] = { (size_t)ne01, (size_t)ne12, (size_t)ne13 };
                CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 3, nullptr, global, nullptr, 0, nullptr, nullptr));


                return;
            } else {
                cl_kernel kernel = ocl.k_q4_0_gemm_tex;
                int arg = 0;
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s_img));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q_img));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &memd));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb11));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb12));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb13));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb2));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb3));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r3));

                size_t global[3] = { (size_t)ne01, (size_t)ne11, (size_t)(ne12 * ne13) };
                CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 3, nullptr, global, nullptr, 0, nullptr, nullptr));
                return;
            }
        }
    }

	// ========================================================================
    // 0b. Hardware CL_SNORM_INT8 Texture-Cached Q8_0 Fast Path
    // ========================================================================
    if (is_q8_0 && src0->view_src == nullptr && src0->buffer != nullptr && is_repackable_q8_0(src0)) {
        auto * buf0_ctx = (ggml_backend_ocl_buffer_context *)src0->buffer->context;
        auto tex_it = buf0_ctx->tex_map.find((size_t)off0);
        if (tex_it != buf0_ctx->tex_map.end() && tex_it->second.scales_img && tex_it->second.quants_img) {
            cl_mem s_img = tex_it->second.scales_img;
            cl_mem q_img = tex_it->second.quants_img;


			if (ne11 == 1 && ne12 == 1 && ne13 == 1 && stage_x_to_image(ocl, mem1, off1, ne00))
			{
                cl_kernel kernel = ocl.k_q8_0_gemv_tex;
                int arg = 0;
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem), &s_img));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem), &q_img));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem), &ocl.x_img));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem), &memd));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne00));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne01));

                size_t global = (size_t)ne01;
                CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr));
                return;
            }
			else if (ne12 == 1 && ne13 == 1 && stage_x_to_image(ocl, mem1, off1, ne00, ne11, nb11))
			{
				cl_kernel kernel = ocl.k_q8_0_gemm_tex_ximg;
				int arg = 0;
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s_img));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q_img));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &ocl.x_img));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &memd));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne11));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb1));

				size_t global[2] = { (size_t)ne01, (size_t)ne11 };
				CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 2, nullptr, global, nullptr, 0, nullptr, nullptr));
				return;
			}
			else 
			{
                cl_kernel kernel = ocl.k_q8_0_gemm_tex;
                int arg = 0;
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s_img));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q_img));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &memd));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne11));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb11));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb12));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb13));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb2));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb3));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r3));

                size_t global[3] = { (size_t)ne01, (size_t)ne11, (size_t)(ne12 * ne13) };
                CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 3, nullptr, global, nullptr, 0, nullptr, nullptr));
                return;
            }
        }
    }



    // ========================================================================
    // 0. Coalesced Q4_0 Fast Path (Block-Major SoA Repacked Weights)
    // ========================================================================
    if (is_q4_0 && src0->view_src == nullptr && is_repackable_q4_0(src0)) {
        const cl_ulong q_off       = (cl_ulong)q4_0_repacked_quants_offset(ne00, ne01);
        const cl_ulong slice_bytes = (cl_ulong)q4_0_repacked_slice_bytes(ne00, ne01);

        if (ne11 == 1) {
            cl_kernel kernel = ocl.k_q4_0_gemv_coal;
            int arg = 0;
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem0));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off0));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &q_off));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &slice_bytes));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem1));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off1));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &memd));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb2));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb3));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r3));


            size_t global[3] = { (size_t)ne01, (size_t)ne12, (size_t)ne13 };
            CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 3, nullptr, global, nullptr, 0, nullptr, nullptr));


            return;
        } else {
            cl_kernel kernel = ocl.k_q4_0_gemm_coal;
            int arg = 0;
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem0));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off0));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &q_off));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &slice_bytes));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem1));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off1));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &memd));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne12));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb11));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb12));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb13));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb1));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb2));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb3));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r2));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &r3));

            size_t global[3] = { (size_t)ne01, (size_t)ne11, (size_t)(ne12 * ne13) };
            CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 3, nullptr, global, nullptr, 0, nullptr, nullptr));

			return;
        }
    }


    // 1. Q4_0 GEMV (ne11 == 1): 1 thread per output row m (broadcast x, zero barriers)
    if (is_q4_0 && ne11 == 1) {
        cl_kernel kernel = ocl.k_q4_0_gemv;
        size_t global[3] = { (size_t)ne01, (size_t)ne12, (size_t)ne13 };

        int arg = 0;
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem0));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off0));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem1));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off1));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &memd));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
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
        CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 3, nullptr, global, nullptr, 0, nullptr, nullptr));
        return;
    }

    // 2. Q8_0 GEMV (ne11 == 1): 2 output rows per workgroup (64 lanes)
    if (is_q8_0 && ne11 == 1) {
        cl_kernel kernel = ocl.k_q8_0_gemv;
        int arg = 0;
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem0));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off0));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem1));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off1));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &memd));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offd));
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
        size_t global[3] = { (((size_t)ne01 + 1) / 2) * 64, (size_t)ne12, (size_t)ne13 };
        CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 3, nullptr, global, local, 0, nullptr, nullptr));
        return;
    }

    // 3. Remaining F16 / F32 GEMV and Q4_0 / F16 / F32 GEMM paths
    const bool is_gemv = (ne11 == 1);
    cl_kernel kernel = is_q4_0 ? ocl.k_q4_0_gemm
                     : is_f16  ? (is_gemv ? ocl.k_f16_gemv : ocl.k_f16_gemm)
                               : (is_gemv ? ocl.k_f32_gemv : ocl.k_f32_gemm);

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

        size_t global[3] = { (size_t)ne01, (size_t)ne11, (size_t)(ne12 * ne13) };
        CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 3, nullptr, global, nullptr, 0, nullptr, nullptr));
    }
}


static void ggml_opencl_legacy_bin_op(ggml_opencl_legacy_state & ocl, cl_kernel kernel, cl_kernel vec4_kernel, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    cl_mem mem0 = nullptr, mem1 = nullptr, memd = nullptr;
    cl_ulong off0 = 0, off1 = 0, offd = 0;
    get_tensor_cl_mem(src0, mem0, off0);
    get_tensor_cl_mem(src1, mem1, off1);
    get_tensor_cl_mem(dst,  memd, offd);

	//Dispatch float4 fast path when tensors are contiguous, identically shaped, and divisible by 4
    int64_t total_elems = ggml_nelements(dst);
    if (vec4_kernel &&
        ggml_are_same_shape(src0, src1) && ggml_are_same_shape(src0, dst) &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        (total_elems % 4 == 0) && (off0 % 16 == 0) && (off1 % 16 == 0) && (offd % 16 == 0)) {
        int total_vec4 = (int)(total_elems / 4);
        int arg = 0;
        CL_CHECK(clSetKernelArg(vec4_kernel, arg++, sizeof(cl_mem),   &mem0));
        CL_CHECK(clSetKernelArg(vec4_kernel, arg++, sizeof(cl_ulong), &off0));
        CL_CHECK(clSetKernelArg(vec4_kernel, arg++, sizeof(cl_mem),   &mem1));
        CL_CHECK(clSetKernelArg(vec4_kernel, arg++, sizeof(cl_ulong), &off1));
        CL_CHECK(clSetKernelArg(vec4_kernel, arg++, sizeof(cl_mem),   &memd));
        CL_CHECK(clSetKernelArg(vec4_kernel, arg++, sizeof(cl_ulong), &offd));
        CL_CHECK(clSetKernelArg(vec4_kernel, arg++, sizeof(int),      &total_vec4));
        size_t global = (size_t)total_vec4;
        CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, vec4_kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr));
        return;
    }

	//Scalar fallback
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


static void ggml_opencl_legacy_glu(ggml_opencl_legacy_state & ocl, struct ggml_tensor * dst) {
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

    int has_src1 = src1 ? 1 : 0;
    int glu_op   = ((const int32_t *)dst->op_params)[0];
    int swapped  = ((const int32_t *)dst->op_params)[1];

    int ne0 = (int)dst->ne[0], ne1 = (int)dst->ne[1], ne2 = (int)dst->ne[2], ne3 = (int)dst->ne[3];
    cl_ulong nb00 = src0->nb[0], nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    cl_ulong nb10 = src1 ? src1->nb[0] : 0, nb11 = src1 ? src1->nb[1] : 0;
    cl_ulong nb12 = src1 ? src1->nb[2] : 0, nb13 = src1 ? src1->nb[3] : 0;
    cl_ulong nb0  = dst->nb[0],  nb1  = dst->nb[1],  nb2  = dst->nb[2],  nb3  = dst->nb[3];

    int arg = 0;
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_mem), &mem0));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_mem), &mem1));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &off1));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_mem), &memd));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(int), &has_src1));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(int), &swapped));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(int), &glu_op));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(int), &ne0));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(int), &ne1));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(int), &ne2));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(int), &ne3));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb0));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(ocl.k_glu, arg++, sizeof(cl_ulong), &nb3));

    size_t total = (size_t)ggml_nelements(dst);
    CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, ocl.k_glu, 1, nullptr, &total, nullptr, 0, nullptr, nullptr));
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

    size_t local[3]  = { 64, 1, 1 };
    size_t global[3] = { (size_t)dst->ne[1] * 64, (size_t)dst->ne[2], (size_t)dst->ne[3] };
    CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, ocl.k_rms_norm, 3, nullptr, global, local, 0, nullptr, nullptr));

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
    int ne10 = (int)src1->ne[0]; // <-- ADD THIS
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
    CL_CHECK(clSetKernelArg(ocl.k_rope, arg++, sizeof(int), &ne10)); // <-- ADD THIS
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

	//Launch with a 64-thread local workgroup
	size_t nrows = (size_t)ggml_nrows(dst);
	size_t local = 64;
	size_t global = nrows * local;
	CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, ocl.k_soft_max, 1, nullptr, &global, &local, 0, nullptr, nullptr));

}


static void ggml_opencl_legacy_cpy(ggml_opencl_legacy_state & ocl, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    cl_mem mem0 = nullptr, memd = nullptr;
    cl_ulong off0 = 0, offd = 0;
    get_tensor_cl_mem(src0, mem0, off0);
    get_tensor_cl_mem(dst,  memd, offd);

    int src_is_f16 = (src0->type == GGML_TYPE_F16) ? 1 : 0;
    int dst_is_f16 = (dst->type  == GGML_TYPE_F16) ? 1 : 0;

    // Use src0->ne for coordinate decomposition (GGML_OP_CONT/DUP keeps element order identical)
    int ne00 = (int)src0->ne[0], ne01 = (int)src0->ne[1], ne02 = (int)src0->ne[2], ne03 = (int)src0->ne[3];
    cl_ulong nb00 = src0->nb[0], nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];

    // If dst was reshaped during CONT/DUP, map dst strides to match src0's 4D dims
    cl_ulong nb0 = dst->nb[0], nb1 = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];
    if (dst->ne[0] != src0->ne[0] || dst->ne[1] != src0->ne[1] || dst->ne[2] != src0->ne[2] || dst->ne[3] != src0->ne[3]) {
        // dst is contiguous after CONT/DUP, so linear element index == dst offset in elements
        size_t elem_sz = ggml_type_size(dst->type);
        nb0 = elem_sz;
        nb1 = nb0 * (cl_ulong)ne00;
        nb2 = nb1 * (cl_ulong)ne01;
        nb3 = nb2 * (cl_ulong)ne02;
    }

    int arg = 0;
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_mem), &mem0));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_mem), &memd));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(int), &src_is_f16));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(int), &dst_is_f16));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(int), &ne00));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(int), &ne01));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(int), &ne02));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(int), &ne03));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_ulong), &nb0));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(ocl.k_cpy, arg++, sizeof(cl_ulong), &nb3));

    size_t total = (size_t)ggml_nelements(dst);
    CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, ocl.k_cpy, 1, nullptr, &total, nullptr, 0, nullptr, nullptr));
}



static void ggml_opencl_legacy_set_rows(ggml_opencl_legacy_state & ocl, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    cl_mem mem0 = nullptr, mem1 = nullptr, memd = nullptr;
    cl_ulong off0 = 0, off1 = 0, offd = 0;
    get_tensor_cl_mem(src0, mem0, off0);
    get_tensor_cl_mem(src1, mem1, off1);
    get_tensor_cl_mem(dst,  memd, offd);

    int idx_is_i64 = (src1->type == GGML_TYPE_I64) ? 1 : 0;
	int dst_is_f16 = (dst->type  == GGML_TYPE_F16) ? 1 : 0;

    int ne00 = (int)src0->ne[0], ne01 = (int)src0->ne[1], ne02 = (int)src0->ne[2], ne03 = (int)src0->ne[3];
    cl_ulong nb00 = src0->nb[0], nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    int ne10 = (int)src1->ne[0], ne11 = (int)src1->ne[1], ne12 = (int)src1->ne[2];
    cl_ulong nb10 = src1->nb[0], nb11 = src1->nb[1], nb12 = src1->nb[2];
    cl_ulong nb0  = dst->nb[0],  nb1  = dst->nb[1],  nb2  = dst->nb[2],  nb3  = dst->nb[3];

    int arg = 0;
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_mem), &mem0));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_mem), &mem1));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &off1));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_mem), &memd));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(int), &idx_is_i64));
	CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(int), &dst_is_f16));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(int), &ne00));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(int), &ne01));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(int), &ne02));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(int), &ne03));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(int), &ne10));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(int), &ne11));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(int), &ne12));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &nb0));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(ocl.k_set_rows, arg++, sizeof(cl_ulong), &nb3));

    size_t total = (size_t)ggml_nelements(src0);
    CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, ocl.k_set_rows, 1, nullptr, &total, nullptr, 0, nullptr, nullptr));
}



static void ggml_opencl_legacy_get_rows(ggml_opencl_legacy_state & ocl, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    cl_mem mem0 = nullptr, mem1 = nullptr, memd = nullptr;
    cl_ulong off0 = 0, off1 = 0, offd = 0;
    get_tensor_cl_mem(src0, mem0, off0);
    get_tensor_cl_mem(src1, mem1, off1);
    get_tensor_cl_mem(dst,  memd, offd);

    cl_kernel kernel = (src0->type == GGML_TYPE_F32) ? ocl.k_get_rows_f32 : ocl.k_get_rows_q8_0;

    int ne00 = (int)src0->ne[0], ne01 = (int)src0->ne[1], ne02 = (int)src0->ne[2];
    cl_ulong nb01 = src0->nb[1], nb02 = src0->nb[2], nb03 = src0->nb[3];
    int ne10 = (int)src1->ne[0], ne11 = (int)src1->ne[1], ne12 = (int)src1->ne[2];
    cl_ulong nb10 = src1->nb[0], nb11 = src1->nb[1], nb12 = src1->nb[2];
    cl_ulong nb1  = dst->nb[1],  nb2  = dst->nb[2],  nb3  = dst->nb[3];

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
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne10));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne11));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int), &ne12));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &nb3));

    size_t global[2] = { (size_t)ne00, (size_t)(ne10 * ne11 * ne12) };
    CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 2, nullptr, global, nullptr, 0, nullptr, nullptr));
}




static bool try_fuse_multi_q4_0_gemv_tex(
        ggml_opencl_legacy_state & ocl,
        struct ggml_cgraph * cgraph,
        int start_idx,
        std::vector<uint8_t> & skipped) {
    struct ggml_tensor * dst0 = cgraph->nodes[start_idx];
    if (dst0->op != GGML_OP_MUL_MAT) return false;

    const struct ggml_tensor * w0 = dst0->src[0];
    const struct ggml_tensor * x0 = dst0->src[1];
    if (x0->ne[1] != 1 || x0->ne[2] != 1 || x0->ne[3] != 1) return false;

    auto is_tex_weight = [](const struct ggml_tensor * w) -> bool {
        return w->ne[2] == 1 && w->view_src == nullptr && w->buffer != nullptr &&
               (is_repackable_q4_0(w) || is_repackable_q8_0(w));
    };

    if (!is_tex_weight(w0)) return false;
    const bool is_q8 = (w0->type == GGML_TYPE_Q8_0);

    // Scan up to 16 nodes ahead for independent MUL_MAT ops sharing the exact same input x0 and weight type
    int found_idx[2] = { -1, -1 };
    int found_cnt = 0;

    for (int j = start_idx + 1; j < cgraph->n_nodes && j <= start_idx + 16; j++) {
        struct ggml_tensor * cand = cgraph->nodes[j];
        if ((cand->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(cand)) continue;

        // Stop scanning if any intermediate op writes to x0's memory range
        if (cand->buffer == x0->buffer && cand->data == x0->data) break;

        if (cand->op == GGML_OP_MUL_MAT && !skipped[j] && cand->src[1] == x0) {
            const struct ggml_tensor * w = cand->src[0];
            if (w->type == w0->type && w->ne[0] == w0->ne[0] && is_tex_weight(w)) {
                found_idx[found_cnt++] = j;
                if (found_cnt == 2) break;
            }
        }
    }

    if (found_cnt == 0) return false;

    auto lookup_tex = [&](const struct ggml_tensor * w, cl_mem & s_out, cl_mem & q_out) -> bool {
        cl_mem mem_w = nullptr;
        cl_ulong off_w = 0;
        get_tensor_cl_mem(w, mem_w, off_w);
        auto * ctx = (ggml_backend_ocl_buffer_context *)w->buffer->context;
        auto it = ctx->tex_map.find((size_t)off_w);
        if (it == ctx->tex_map.end() || !it->second.scales_img || !it->second.quants_img) return false;
        s_out = it->second.scales_img;
        q_out = it->second.quants_img;
        return true;
    };

    cl_mem s0 = nullptr, q0 = nullptr, s1 = nullptr, q1 = nullptr;
    if (!lookup_tex(w0, s0, q0)) return false;
    struct ggml_tensor * dst1 = cgraph->nodes[found_idx[0]];
    if (!lookup_tex(dst1->src[0], s1, q1)) return false;

    cl_mem mem_x = nullptr, mem_d0 = nullptr, mem_d1 = nullptr;
    cl_ulong off_x = 0, off_d0 = 0, off_d1 = 0;
    get_tensor_cl_mem(x0,   mem_x,  off_x);
    get_tensor_cl_mem(dst0, mem_d0, off_d0);
    get_tensor_cl_mem(dst1, mem_d1, off_d1);

    int ne00 = (int)w0->ne[0];

    // Triple fusion (Q + K + V)
    if (found_cnt == 2) {
        struct ggml_tensor * dst2 = cgraph->nodes[found_idx[1]];
        cl_mem s2 = nullptr, q2 = nullptr;
        if (lookup_tex(dst2->src[0], s2, q2)) {
            cl_mem mem_d2 = nullptr;
            cl_ulong off_d2 = 0;
            get_tensor_cl_mem(dst2, mem_d2, off_d2);

            int ne01_0 = (int)w0->ne[1];
            int ne01_1 = (int)dst1->src[0]->ne[1];
            int ne01_2 = (int)dst2->src[0]->ne[1];

            if (is_q8) {

				bool staged = stage_x_to_image(ocl, mem_x, off_x, ne00);
				GGML_ASSERT(staged);

                cl_kernel kernel = ocl.k_q8_0_gemv_tex_triple;
                int arg = 0;
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s0));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q0));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s2));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q2));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &ocl.x_img));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_d0));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off_d0));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_d1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off_d1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_d2));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off_d2));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01_0));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01_1));
                CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01_2));

                size_t global = (size_t)(ne01_0 + ne01_1 + ne01_2);
                CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr));

                skipped[found_idx[0]] = 1;
                skipped[found_idx[1]] = 1;
                return true;
            }
			else
			{
				bool staged = stage_x_to_image(ocl, mem_x, off_x, ne00);
				GGML_ASSERT(staged);

				cl_kernel kernel = ocl.k_q4_0_gemv_tex_triple;
			
				int arg = 0;
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s0));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q0));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s1));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q1));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s2));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q2));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &ocl.x_img));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_d0));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off_d0));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_d1));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off_d1));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_d2));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off_d2));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01_0));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01_1));
				CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01_2));

				size_t global = (size_t)(ne01_0 + ne01_1 + ne01_2);
				CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr));

				skipped[found_idx[0]] = 1;
				skipped[found_idx[1]] = 1;
				return true;
			}
        }
    }

    // Dual fusion (only when ne01 matches, e.g., ffn_gate + ffn_up)
    if (w0->ne[1] == dst1->src[0]->ne[1]) {
        int ne01 = (int)w0->ne[1];

        // Check if a following GGML_OP_GLU consumes (dst0, dst1) directly!
        for (int g = found_idx[0] + 1; g < cgraph->n_nodes && g <= found_idx[0] + 4; g++) {
            struct ggml_tensor * glu_node = cgraph->nodes[g];
            if ((glu_node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(glu_node)) continue;

            if (glu_node->op == GGML_OP_GLU && !skipped[g] && glu_node->src[1] != nullptr) {
                int glu_op  = ((const int32_t *)glu_node->op_params)[0];
                int swapped = ((const int32_t *)glu_node->op_params)[1];

                bool d0_is_gate = (!swapped && glu_node->src[0] == dst0 && glu_node->src[1] == dst1) ||
                                  ( swapped && glu_node->src[0] == dst1 && glu_node->src[1] == dst0);
                bool d1_is_gate = (!swapped && glu_node->src[0] == dst1 && glu_node->src[1] == dst0) ||
                                  ( swapped && glu_node->src[0] == dst0 && glu_node->src[1] == dst1);

                if (d0_is_gate || d1_is_gate) {
                    cl_mem s_gate = d0_is_gate ? s0 : s1;
                    cl_mem q_gate = d0_is_gate ? q0 : q1;
                    cl_mem s_up   = d0_is_gate ? s1 : s0;
                    cl_mem q_up   = d0_is_gate ? q1 : q0;

                    cl_mem mem_d_glu = nullptr;
                    cl_ulong off_d_glu = 0;
                    get_tensor_cl_mem(glu_node, mem_d_glu, off_d_glu);


                    if (is_q8) {

						bool staged = stage_x_to_image(ocl, mem_x, off_x, ne00);
						GGML_ASSERT(staged);

                        cl_kernel kernel = ocl.k_q8_0_gemv_tex_glu;
                        int arg = 0;
                        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s_gate));
                        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q_gate));
                        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s_up));
                        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q_up));
                        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &ocl.x_img));
                        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_d_glu));
                        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off_d_glu));
                        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
                        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
                        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &glu_op));

                        size_t global = (size_t)ne01;
                        CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr));

                        skipped[found_idx[0]] = 1;
                        skipped[g] = 1;
                        return true;
                    }
					else
					{
						bool staged = stage_x_to_image(ocl, mem_x, off_x, ne00);
						GGML_ASSERT(staged);

						cl_kernel kernel = ocl.k_q4_0_gemv_tex_glu;

						int arg = 0;
						CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s_gate));
						CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q_gate));
						CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s_up));
						CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q_up));
						CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &ocl.x_img));
						CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_d_glu));
						CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off_d_glu));
						CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
						CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));
						CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &glu_op));

						size_t global = (size_t)ne01;
						CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr));

						skipped[found_idx[0]] = 1;
						skipped[g] = 1;
						return true;
					}
                }
            }
            if (glu_node->op != GGML_OP_NONE && glu_node->op != GGML_OP_RESHAPE &&
                glu_node->op != GGML_OP_VIEW && glu_node->op != GGML_OP_PERMUTE &&
                glu_node->op != GGML_OP_TRANSPOSE) {
                break;
            }
        }

        // Fallback: dual GEMV without GLU fusion (Q4_0 only)
        if (!is_q8) {

			bool staged = stage_x_to_image(ocl, mem_x, off_x, ne00);
			GGML_ASSERT(staged);

            cl_kernel kernel = ocl.k_q4_0_gemv_tex_dual;
            int arg = 0;
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s0));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q0));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &s1));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &q1));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &ocl.x_img));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_d0));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off_d0));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &mem_d1));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &off_d1));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(int),      &ne01));

            size_t global[2] = { (size_t)ne01, 2 };
            CL_CHECK(clEnqueueNDRangeKernel(ocl.queue, kernel, 2, nullptr, global, nullptr, 0, nullptr, nullptr));

            skipped[found_idx[0]] = 1;
            return true;
        }
    }

    return false;
}




static enum ggml_status ggml_backend_opencl_legacy_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_UNUSED(backend);
    auto & ocl = get_ocl_state();

	static int graph_calls = 0;
    graph_calls++;

    //bool profile_this = (graph_calls >= 10 && graph_calls <= 60);
	//bool profile_this = (graph_calls >= 10 && graph_calls <= 20);
	//bool profile_this = (graph_calls >= 15 && graph_calls <= 35);
	bool profile_this = (graph_calls == 20);
	//bool profile_this = false;

    static double op_ms[GGML_OP_COUNT] = { 0 };
    static int    op_cnt[GGML_OP_COUNT] = { 0 };

	if (graph_calls <= 3) {
        fprintf(stderr, "[ocl-diag] graph_call=%d n_nodes=%d starting...\n", graph_calls, cgraph->n_nodes);
    }

	std::vector<uint8_t> skipped(cgraph->n_nodes, 0);
	int submitted = 0;

    for (int i = 0; i < cgraph->n_nodes; i++) {

		if (skipped[i]) {
            continue;
        }

        struct ggml_tensor * node = cgraph->nodes[i];

		if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(node)) {
            continue;
        }

       auto t0 = std::chrono::high_resolution_clock::now();

        switch (node->op) {

			case GGML_OP_MUL_MAT:
				if (!try_fuse_multi_q4_0_gemv_tex(ocl, cgraph, i, skipped)) {
					ggml_opencl_legacy_mul_mat(ocl, node);
				}
				break;


			case GGML_OP_ADD:
				ggml_opencl_legacy_bin_op(ocl, ocl.k_add, ocl.k_add_vec4, node);
				break;
			case GGML_OP_MUL:
				ggml_opencl_legacy_bin_op(ocl, ocl.k_mul, ocl.k_mul_vec4, node);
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

            case GGML_OP_CONT:
            case GGML_OP_DUP:
                ggml_opencl_legacy_cpy(ocl, node);
                break;

			case GGML_OP_SET_ROWS:
                ggml_opencl_legacy_set_rows(ocl, node);
                break;

            case GGML_OP_GET_ROWS:
                ggml_opencl_legacy_get_rows(ocl, node);
                break;

			case GGML_OP_GLU:
				ggml_opencl_legacy_glu(ocl, node);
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

		if (++submitted % 64 == 0) {
            clFlush(ocl.queue);
        }

		if (profile_this && node->op != GGML_OP_NONE && node->op != GGML_OP_RESHAPE &&
            node->op != GGML_OP_VIEW && node->op != GGML_OP_PERMUTE && node->op != GGML_OP_TRANSPOSE) {
            clFinish(ocl.queue);
            auto t1 = std::chrono::high_resolution_clock::now();
            op_ms[node->op] += std::chrono::duration<double, std::milli>(t1 - t0).count();
            op_cnt[node->op]++;

			if (profile_this && node->op == GGML_OP_MUL_MAT) {

				double dt = std::chrono::duration<double, std::milli>(t1 - t0).count();
				if (dt > 5.0) {
					fprintf(stderr, "[ocl-diag] slow MUL_MAT: %7.2f ms | src0=%s [%lld,%lld,%lld] src1=[%lld,%lld,%lld]\n",
							dt, ggml_type_name(node->src[0]->type),
							(long long)node->src[0]->ne[0], (long long)node->src[0]->ne[1], (long long)node->src[0]->ne[2],
							(long long)node->src[1]->ne[0], (long long)node->src[1]->ne[1], (long long)node->src[1]->ne[2]);
				}
			}
        }
    }

	//if (graph_calls == 60) {
	//if (graph_calls == 35) {
	if (graph_calls == 20) {
        fprintf(stderr, "\n[ocl-diag] === 50-subgraph GPU Op Timing Breakdown ===\n");
        for (int op = 0; op < GGML_OP_COUNT; op++) {
            if (op_cnt[op] > 0) {
                fprintf(stderr, "[ocl-diag] %-14s : %8.2f ms total (%4d calls, %6.3f ms/call)\n",
                        ggml_op_name((enum ggml_op)op), op_ms[op], op_cnt[op], op_ms[op] / op_cnt[op]);
            }
        }
    }

    if (ocl.queue) {
        clFinish(ocl.queue);
    }

	if (graph_calls <= 3) {
        fprintf(stderr, "[ocl-diag] graph_call=%d n_nodes=%d completed!\n", graph_calls, cgraph->n_nodes);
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

	size_t reserve = 256 * 1024 * 1024;

    size_t safe_free = vram > reserve ? (vram - reserve) : 0;
    static bool printed = false;
    if (!printed) {
        fprintf(stderr, "[ocl-diag] GPU='%s' total_vram=%zu MB, reporting free=%zu MB\n",
                get_ocl_state().device_name.c_str(), vram / (1024 * 1024), safe_free / (1024 * 1024));
        printed = true;
    }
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

    auto log_reject = [&](const char * reason) {
        static uint64_t seen_mask[2] = { 0, 0 };
        int idx = op->op / 64;
        int bit = op->op % 64;
        if (idx < 2 && !(seen_mask[idx] & (1ULL << bit))) {
            seen_mask[idx] |= (1ULL << bit);
            fprintf(stderr, "[ocl-diag] rejected op (%d) %s [%s]: dst=%s src0=%s src1=%s src2=%s\n",
                    (int)op->op, ggml_op_name(op->op), reason,
                    ggml_type_name(op->type),
                    src0 ? ggml_type_name(src0->type) : "none",
                    src1 ? ggml_type_name(src1->type) : "none",
                    op->src[2] ? ggml_type_name(op->src[2]->type) : "none");
        }
        return false;
    };

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_CONT:
        case GGML_OP_DUP:
            if ((op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16)) {
                return true;
            }
            return log_reject("type");

        case GGML_OP_ADD:
        case GGML_OP_MUL:
            if (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
                return true;
            }
            return log_reject("type");

        case GGML_OP_SCALE:
            if (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
                return true;
            }
            return log_reject("contig/type");

        case GGML_OP_SET_ROWS:
            if ((op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) &&
                src0->type == GGML_TYPE_F32 &&
                (src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32)) {
                return true;
            }
            return log_reject("type");

        case GGML_OP_GET_ROWS:
            if (op->type == GGML_TYPE_F32 &&
                (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_F32) &&
                src1->type == GGML_TYPE_I32) {
                return true;
            }
            return log_reject("type");



        case GGML_OP_UNARY:
            if (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(op)) {
                auto uop = ggml_get_unary_op(op);
                if (uop == GGML_UNARY_OP_GELU || uop == GGML_UNARY_OP_GELU_ERF) {
                    return true;
                }
            }
            return log_reject("unary");

        case GGML_OP_RMS_NORM:
            if (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float)) {
                return true;
            }
            return log_reject("stride/type");

        case GGML_OP_ROPE:
            if (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I32 &&
                op->src[2] == nullptr && src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float) &&
                ggml_get_op_params_f32(op, 7) == 0.0f && ((const int32_t *)op->op_params)[15] == 0) {
                return true;
            }
            return log_reject("rope_params");

        case GGML_OP_SOFT_MAX:
            if (op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 &&
                op->src[2] == nullptr && ggml_get_op_params_f32(op, 1) == 0.0f &&
                (!src1 || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_F32) &&
                src0->nb[0] == sizeof(float) && op->nb[0] == sizeof(float)) {
                return true;
            }
            return log_reject("softmax_params");

        case GGML_OP_MUL_MAT:
            if (op->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32) {
                return log_reject("mul_mat_type");
            }
            if (src0->nb[0] != ggml_type_size(src0->type) || !ggml_is_contiguous(src1)) {
                return log_reject("mul_mat_stride");
            }

            if (src0->type == GGML_TYPE_Q4_0 ||
                src0->type == GGML_TYPE_F32  ||
                src0->type == GGML_TYPE_F16
            ) {
                return true;
            }
            if (src0->type == GGML_TYPE_Q8_0 && src0->ne[1] <= 16384) {
                return true;
            }

            return log_reject("mul_mat_src0");


        case GGML_OP_GLU:
            if (op->type != GGML_TYPE_F32 || src0->type != GGML_TYPE_F32) {
                return log_reject("glu_type");
            }
            if (src1) {
                if (src1->type == GGML_TYPE_F32 && src0->ne[0] == op->ne[0] && src1->ne[0] == op->ne[0]) {
                    return true;
                }
                return log_reject("glu_src1");
            }
            if (src0->ne[0] == 2 * op->ne[0]) {
                return true;
            }
            return log_reject("glu_shape");

        default:
            return log_reject("unhandled_op");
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
