#ifndef IMAGEFLOW_RUNTIME_H
#define IMAGEFLOW_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// 1D memref descriptor for strings
typedef struct {
  char *basePtr;
  char *data;
  int64_t offset;
  int64_t sizes[1];
  int64_t strides[1];
} MemRefDescriptor1D_i8;

// 3D memref descriptor for RGB float images
typedef struct {
  float *basePtr;
  float *data;
  int64_t offset;
  int64_t sizes[3];
  int64_t strides[3];
} MemRefDescriptor3D_f32;

// image loading and saving API
MemRefDescriptor3D_f32 imageflow_runtime_load(const char *path);
void imageflow_runtime_save(const char *path, const float *data, int width, int height);

// runtime panic handlers
void imageflow_runtime_panic_bounds(int64_t idx, int64_t bound, int64_t line);
void imageflow_runtime_panic_overflow(int64_t line);
void imageflow_runtime_panic_div_by_zero(int64_t line);
void imageflow_runtime_panic_dims(int64_t h1, int64_t w1, int64_t h2, int64_t w2, int64_t line);
void imageflow_runtime_panic_invalid_arg(int64_t kind, int64_t val, int64_t line);
void imageflow_runtime_enter_frame(int64_t line);
void imageflow_runtime_exit_frame(void);

// inline safety checks
void imageflow_runtime_check_bounds(int64_t idx, int64_t bound, int64_t line);
void imageflow_runtime_check_div_zero(int32_t divisor, int64_t line);
void imageflow_runtime_check_overflow(int64_t line);

// mlir c-interface bindings
void _mlir_ciface_imageflow_runtime_load(MemRefDescriptor3D_f32 *result, MemRefDescriptor1D_i8 *filenameDesc);
void _mlir_ciface_imageflow_runtime_save(MemRefDescriptor1D_i8 *filenameDesc, MemRefDescriptor3D_f32 *imgDesc,
                                        int64_t width, int64_t height);
void _mlir_ciface_imageflow_runtime_panic_bounds(int64_t idx, int64_t bound, int64_t line);
void _mlir_ciface_imageflow_runtime_panic_overflow(int64_t line);
void _mlir_ciface_imageflow_runtime_panic_div_by_zero(int64_t line);
void _mlir_ciface_imageflow_runtime_panic_dims(int64_t h1, int64_t w1, int64_t h2, int64_t w2, int64_t line);
void _mlir_ciface_imageflow_runtime_panic_invalid_arg(int64_t kind, int64_t val, int64_t line);
void _mlir_ciface_imageflow_runtime_enter_frame(int64_t line);
void _mlir_ciface_imageflow_runtime_exit_frame(void);
void _mlir_ciface_imageflow_runtime_check_bounds(int64_t idx, int64_t bound, int64_t line);
void _mlir_ciface_imageflow_runtime_check_div_zero(int32_t divisor, int64_t line);
void _mlir_ciface_imageflow_runtime_check_overflow(int64_t line);

#ifdef __cplusplus
}
#endif

#endif