#ifndef IMAGEFLOW_DIALECT_TD
#define IMAGEFLOW_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"


def ImageFlow_Dialect : Dialect {
  // The dialect prefix used in MLIR text format (e.g., "imageflow.load")
  let name = "imageflow";

  let summary = "Domain-specific dialect for ImageFlow image processing pipelines.";

  let description = [{
    The ImageFlow dialect provides first abstraction for high-level
    image processing constructs: reading images, applying convolution filters
    (blur, sharpen, edge detection), pixel manipulations, and writing output images.
  }];

  // The C++ namespace where generated classes will reside
  let cppNamespace = "::mlir::imageflow";

  // Automatically generates parseType and printType methods for custom types
  let useDefaultTypePrinterParser = 1;
}



// Helper base class for all ImageFlow types
class ImageFlow_Type<string name, string typeMnemonic> : TypeDef<ImageFlow_Dialect, name> {
  let mnemonic = typeMnemonic;
}


//  High-level Image Type (!imageflow.image)
def ImageFlow_ImageType : ImageFlow_Type<"Image", "image"> {
  let summary = "ImageFlow high-level image buffer";
  let description = [{
    Represents an in-memory 2D or 3D image buffer with width, height, and color channels.
    Printed in MLIR text format as `!imageflow.image`.
    During progressive lowering, this type is lowered to standard `memref<?x?x3xf32>`
    or `memref<?x?xf32>`.
  }];
}

//  High-level Pixel Type (!imageflow.pixel)
def ImageFlow_PixelType : ImageFlow_Type<"Pixel", "pixel"> {
  let summary = "ImageFlow RGB/RGBA color pixel";
  let description = [{
    Represents a color pixel (e.g. RGB or RGBA).
    Printed in MLIR text format as `!imageflow.pixel`.
  }];
}

// 3. High-level Convolution Kernel Type (!imageflow.kernel)
def ImageFlow_KernelType : ImageFlow_Type<"Kernel", "kernel"> {
  let summary = "ImageFlow 2D convolution matrix kernel";
  let description = [{
    Represents a 2D convolution weight matrix (e.g. 3x3 Gaussian or Sobel filter).
    Printed in MLIR text format as `!imageflow.kernel`.
  }];
}

#endif 