#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

GGML_BACKEND_API ggml_backend_t ggml_backend_opencl_legacy_init(void);
GGML_BACKEND_API bool ggml_backend_is_opencl_legacy(ggml_backend_t backend);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_opencl_legacy_reg(void);

#ifdef  __cplusplus
}
#endif
