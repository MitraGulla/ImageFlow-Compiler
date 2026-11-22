#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>
#include <math.h>
#include <signal.h>
#include <unistd.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb/stb_image_write.h>

#include "runtime.h"

// extracts string pointer from 1D memref descriptor
static const char *extract_string(const MemRefDescriptor1D_i8 *desc) {
  if (!desc || !desc->data) return "";
  return desc->data + desc->offset;
}

// loads image from file path into RGB float buffer
MemRefDescriptor3D_f32 imageflow_runtime_load(const char *path) {
  MemRefDescriptor3D_f32 res;
  memset(&res, 0, sizeof(res));

  if (!path || path[0] == '\0') {
    fprintf(stderr, "[ImageFlow Runtime] Error: Null or empty path in imageflow_runtime_load\n");
    exit(1);
  }

  int width = 0, height = 0, channels = 0;
  float *buf = NULL;

  if (stbi_is_hdr(path)) {
    float *hdrData = stbi_loadf(path, &width, &height, &channels, 3);
    if (hdrData) {
      size_t totalElements = (size_t)height * width * 3;
      buf = (float *)malloc(totalElements * sizeof(float));
      if (buf) {
        for (size_t i = 0; i < totalElements; ++i) {
          buf[i] = hdrData[i] * 255.0f;
        }
      }
      stbi_image_free(hdrData);
    }
  } else {
    unsigned char *rawData = stbi_load(path, &width, &height, &channels, 3);
    if (rawData) {
      size_t totalElements = (size_t)height * width * 3;
      buf = (float *)malloc(totalElements * sizeof(float));
      if (buf) {
        for (size_t i = 0; i < totalElements; ++i) {
          buf[i] = (float)rawData[i];
        }
      }
      stbi_image_free(rawData);
    }
  }

  if (!buf) {
    fprintf(stderr, "[ImageFlow Runtime] Error: Failed to load image '%s': %s\n",
            path, stbi_failure_reason() ? stbi_failure_reason() : "file not found or unreadable");
    exit(1);
  }

  res.basePtr = buf;
  res.data = buf;
  res.offset = 0;
  res.sizes[0] = height;
  res.sizes[1] = width;
  res.sizes[2] = 3;
  res.strides[0] = (int64_t)width * 3;
  res.strides[1] = 3;
  res.strides[2] = 1;

  if (!getenv("IMAGEFLOW_QUIET")) {
    printf("[ImageFlow Runtime] Successfully loaded image '%s' (%dx%d, RGB)\n", path, width, height);
  }
  return res;
}

// saves RGB float buffer to file path
void imageflow_runtime_save(const char *path, const float *data, int width, int height) {
  if (!path || !data || width <= 0 || height <= 0) {
    fprintf(stderr, "[ImageFlow Runtime] Error: Invalid parameters to imageflow_runtime_save (path=%s, w=%d, h=%d)\n",
            path ? path : "NULL", width, height);
    exit(1);
  }

  int success = 0;
  const char *ext = strrchr(path, '.');
  size_t totalElements = (size_t)height * width * 3;

  if (ext && (strcasecmp(ext, ".hdr") == 0)) {
    float *hdrBuf = (float *)malloc(totalElements * sizeof(float));
    if (hdrBuf) {
      for (size_t i = 0; i < totalElements; ++i) {
        hdrBuf[i] = data[i] / 255.0f;
      }
      success = stbi_write_hdr(path, width, height, 3, hdrBuf);
      free(hdrBuf);
    } else {
      success = stbi_write_hdr(path, width, height, 3, data);
    }
  } else {
    unsigned char *bytes = (unsigned char *)malloc(totalElements);
    if (!bytes) {
      fprintf(stderr, "[ImageFlow Runtime] Error: Out of memory allocating byte buffer for save\n");
      exit(1);
    }

    for (size_t i = 0; i < totalElements; ++i) {
      float v = data[i];
      if (!(v > 0.0f)) v = 0.0f;
      else if (v > 255.0f) v = 255.0f;
      bytes[i] = (unsigned char)(v + 0.5f);
    }

    if (ext && (strcasecmp(ext, ".bmp") == 0)) {
      success = stbi_write_bmp(path, width, height, 3, bytes);
    } else if (ext && (strcasecmp(ext, ".jpg") == 0 || strcasecmp(ext, ".jpeg") == 0)) {
      success = stbi_write_jpg(path, width, height, 3, bytes, 95);
    } else if (ext && (strcasecmp(ext, ".tga") == 0)) {
      success = stbi_write_tga(path, width, height, 3, bytes);
    } else if (ext && (strcasecmp(ext, ".ppm") == 0)) {
      FILE *f = fopen(path, "wb");
      if (f) {
        fprintf(f, "P6\n%d %d\n255\n", width, height);
        size_t written = fwrite(bytes, 1, totalElements, f);
        fclose(f);
        success = (written == totalElements);
      }
    } else {
      success = stbi_write_png(path, width, height, 3, bytes, width * 3);
    }

    free(bytes);
  }

  if (!success) {
    fprintf(stderr, "[ImageFlow Runtime] Error: Failed to save image to '%s'\n", path);
    exit(1);
  } else {
    if (!getenv("IMAGEFLOW_QUIET")) {
      printf("[ImageFlow Runtime] Successfully saved image to '%s' (%dx%d, RGB)\n", path, width, height);
    }
  }
}

// mlir c-interface for image load
void _mlir_ciface_imageflow_runtime_load(MemRefDescriptor3D_f32 *result, MemRefDescriptor1D_i8 *filenameDesc) {
  if (!result) return;
  const char *path = extract_string(filenameDesc);
  *result = imageflow_runtime_load(path);
}

// mlir c-interface for image save
void _mlir_ciface_imageflow_runtime_save(MemRefDescriptor1D_i8 *filenameDesc,
                                        MemRefDescriptor3D_f32 *imgDesc,
                                        int64_t width, int64_t height) {
  const char *path = extract_string(filenameDesc);
  if (!imgDesc || !imgDesc->data) {
    fprintf(stderr, "[ImageFlow Runtime] Error: Null image descriptor in runtime save\n");
    exit(1);
  }

  int w = (int)(width > 0 ? width : imgDesc->sizes[1]);
  int h = (int)(height > 0 ? height : imgDesc->sizes[0]);

  if (w <= 0 || h <= 0) {
    fprintf(stderr, "[ImageFlow Runtime] Error: Non-positive image dimensions for save: %dx%d\n", w, h);
    exit(1);
  }

  if (imgDesc->strides[0] == (int64_t)w * 3 && imgDesc->strides[1] == 3 && imgDesc->strides[2] == 1) {
    imageflow_runtime_save(path, imgDesc->data + imgDesc->offset, w, h);
  } else {
    float *packed = (float *)malloc((size_t)h * w * 3 * sizeof(float));
    if (!packed) {
      fprintf(stderr, "[ImageFlow Runtime] Error: Out of memory packing image buffer for save\n");
      exit(1);
    }
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        for (int c = 0; c < 3; ++c) {
          packed[(y * w + x) * 3 + c] =
              imgDesc->data[imgDesc->offset +
                            y * imgDesc->strides[0] +
                            x * imgDesc->strides[1] +
                            c * imgDesc->strides[2]];
        }
      }
    }
    imageflow_runtime_save(path, packed, w, h);
    free(packed);
  }
}

// recursion depth tracking
static int64_t g_imageflow_call_depth = 0;
#define IMAGEFLOW_MAX_RECURSION_DEPTH 5000

// panic handler for out of bounds array access
void imageflow_runtime_panic_bounds(int64_t idx, int64_t bound, int64_t line) {
  fprintf(stderr, "[ImageFlow Runtime Error] Array index out of bounds: index %ld outside valid range [0, %ld) at line %ld\n",
          (long)idx, (long)bound, (long)line);
  exit(1);
}

// panic handler for integer overflow
void imageflow_runtime_panic_overflow(int64_t line) {
  fprintf(stderr, "[ImageFlow Runtime Error] Integer arithmetic overflow detected at line %ld\n", (long)line);
  exit(1);
}

// panic handler for division by zero
void imageflow_runtime_panic_div_by_zero(int64_t line) {
  fprintf(stderr, "[ImageFlow Runtime Error] Division by zero detected at line %ld\n", (long)line);
  exit(1);
}

// panic handler for image dimension mismatches
void imageflow_runtime_panic_dims(int64_t h1, int64_t w1, int64_t h2, int64_t w2, int64_t line) {
  fprintf(stderr, "[ImageFlow Runtime Error] Image dimension mismatch: (%ldx%ld) vs (%ldx%ld) at line %ld\n",
          (long)h1, (long)w1, (long)h2, (long)w2, (long)line);
  exit(1);
}

// panic handler for invalid runtime arguments (dimensions, angles, kernel sizes, sigma)
void imageflow_runtime_panic_invalid_arg(int64_t kind, int64_t val, int64_t line) {
  const char *reason = "Invalid runtime argument";
  if (kind == 1) reason = "Image dimensions (width and height) must be positive";
  else if (kind == 2) reason = "Rotation angle must be a multiple of 90 degrees (0, 90, 180, or 270)";
  else if (kind == 3) reason = "Filter neighborhood size k must be a positive odd integer";
  else if (kind == 4) reason = "Gaussian blur sigma must be strictly greater than zero";
  fprintf(stderr, "[ImageFlow Runtime Error] %s (got %ld) at line %ld\n",
          reason, (long)val, (long)line);
  exit(1);
}

// function entry hook for stack depth tracking
void imageflow_runtime_enter_frame(int64_t line) {
  if (++g_imageflow_call_depth > IMAGEFLOW_MAX_RECURSION_DEPTH) {
    fprintf(stderr, "[ImageFlow Runtime Error] Stack overflow: recursion depth limit of %d exceeded at line %ld\n",
            IMAGEFLOW_MAX_RECURSION_DEPTH, (long)line);
    exit(1);
  }
}

// function exit hook for stack depth tracking
void imageflow_runtime_exit_frame(void) {
  if (g_imageflow_call_depth > 0) {
    --g_imageflow_call_depth;
  }
}

// mlir c-interface aliases
void _mlir_ciface_imageflow_runtime_panic_bounds(int64_t idx, int64_t bound, int64_t line) {
  imageflow_runtime_panic_bounds(idx, bound, line);
}

void _mlir_ciface_imageflow_runtime_panic_overflow(int64_t line) {
  imageflow_runtime_panic_overflow(line);
}

void _mlir_ciface_imageflow_runtime_panic_div_by_zero(int64_t line) {
  imageflow_runtime_panic_div_by_zero(line);
}

void _mlir_ciface_imageflow_runtime_panic_dims(int64_t h1, int64_t w1, int64_t h2, int64_t w2, int64_t line) {
  imageflow_runtime_panic_dims(h1, w1, h2, w2, line);
}

void _mlir_ciface_imageflow_runtime_panic_invalid_arg(int64_t kind, int64_t val, int64_t line) {
  imageflow_runtime_panic_invalid_arg(kind, val, line);
}

void _mlir_ciface_imageflow_runtime_enter_frame(int64_t line) {
  imageflow_runtime_enter_frame(line);
}

void _mlir_ciface_imageflow_runtime_exit_frame(void) {
  imageflow_runtime_exit_frame();
}

// inline safety checks
void imageflow_runtime_check_bounds(int64_t idx, int64_t bound, int64_t line) {
  if (idx < 0 || idx >= bound) {
    imageflow_runtime_panic_bounds(idx, bound, line);
  }
}

void imageflow_runtime_check_div_zero(int32_t divisor, int64_t line) {
  if (divisor == 0) {
    imageflow_runtime_panic_div_by_zero(line);
  }
}

void imageflow_runtime_check_overflow(int64_t line) {
  imageflow_runtime_panic_overflow(line);
}

void _mlir_ciface_imageflow_runtime_check_bounds(int64_t idx, int64_t bound, int64_t line) {
  imageflow_runtime_check_bounds(idx, bound, line);
}

void _mlir_ciface_imageflow_runtime_check_div_zero(int32_t divisor, int64_t line) {
  imageflow_runtime_check_div_zero(divisor, line);
}

void _mlir_ciface_imageflow_runtime_check_overflow(int64_t line) {
  imageflow_runtime_check_overflow(line);
}

// hardware signal handlers
static char g_alt_stack[65536];

static void imageflow_sigsegv_handler(int sig, siginfo_t *info, void *ctx) {
  (void)info; (void)ctx;
  const char msg[] = "\n[ImageFlow Runtime Error] Stack overflow or invalid memory access (SIGSEGV) detected!\n";
  (void)write(2, msg, sizeof(msg) - 1);
  signal(sig, SIG_DFL);
  raise(sig);
}

static void imageflow_sigfpe_handler(int sig, siginfo_t *info, void *ctx) {
  (void)info; (void)ctx;
  const char msg[] = "\n[ImageFlow Runtime Error] Division by zero or arithmetic exception (SIGFPE) detected!\n";
  (void)write(2, msg, sizeof(msg) - 1);
  signal(sig, SIG_DFL);
  raise(sig);
}

__attribute__((constructor))
static void imageflow_runtime_install_safety_handlers(void) {
  if (getenv("IMAGEFLOW_NO_SIGNAL_HANDLER")) {
    return;
  }
  stack_t ss;
  memset(&ss, 0, sizeof(ss));
  ss.ss_sp = g_alt_stack;
  ss.ss_size = sizeof(g_alt_stack);
  ss.ss_flags = 0;
  sigaltstack(&ss, NULL);

  struct sigaction sa_segv;
  memset(&sa_segv, 0, sizeof(sa_segv));
  sa_segv.sa_sigaction = imageflow_sigsegv_handler;
  sa_segv.sa_flags = SA_SIGINFO | SA_ONSTACK;
  sigaction(SIGSEGV, &sa_segv, NULL);

  struct sigaction sa_fpe;
  memset(&sa_fpe, 0, sizeof(sa_fpe));
  sa_fpe.sa_sigaction = imageflow_sigfpe_handler;
  sa_fpe.sa_flags = SA_SIGINFO;
  sigaction(SIGFPE, &sa_fpe, NULL);
}