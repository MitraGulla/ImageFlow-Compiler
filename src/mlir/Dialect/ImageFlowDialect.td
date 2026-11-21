#ifndef IMAGEFLOW_DIALECT_TD
#define IMAGEFLOW_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypeInterfaces.td"

def ImageFlow_Dialect : Dialect {
  let name = "imageflow";
  let summary = "ImageFlow source language dialect";
  let description = [{
    Dialect representing high-level ImageFlow operations, including image
    filtering, convolution, and pixel transformations.
  }];
  let cppNamespace = "::mlir::imageflow";
  let useDefaultTypePrinterParser = 1;
}


class ImageFlow_Type<string name, string keyword, list<Trait> traits = []> : TypeDef<ImageFlow_Dialect, name, traits> {
  let mnemonic = keyword;
}

def ImageFlow_ImageType : ImageFlow_Type<"Image", "image", [MemRefElementTypeInterface]> {
  let summary = "ImageFlow 2D/3D image buffer";
}

def ImageFlow_PixelType : ImageFlow_Type<"Pixel", "pixel", [MemRefElementTypeInterface]> {
  let summary = "ImageFlow pixel representation";
}

def ImageFlow_KernelType : ImageFlow_Type<"Kernel", "kernel", [MemRefElementTypeInterface]> {
  let summary = "ImageFlow convolution kernel";
}

#endif 