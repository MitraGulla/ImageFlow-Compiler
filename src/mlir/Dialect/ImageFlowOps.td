#ifndef IMAGEFLOW_OPS_TD
#define IMAGEFLOW_OPS_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "ImageFlowDialect.td"

// Base class for ImageFlow operations
class ImageFlow_Op<string mnemonic, list<Trait> traits = []> :
    Op<ImageFlow_Dialect, mnemonic, traits>;

//Image IO load and store
def ImageFlow_LoadOp : ImageFlow_Op<"load", []> {
  let summary = "Load an image from a file";
  let description = [{
    Loads an image from the given file path into memory.

    Example:
      %img = imageflow.load "photo.png" : !imageflow.image
  }];

  let arguments = (ins StrAttr:$filename);
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$filename attr-dict `:` type($result)";
}

def ImageFlow_SaveOp : ImageFlow_Op<"save", []> {
  let summary = "Save an image to a file";
  let description = [{
    Saves an image buffer to disk at the given file path.

    Example:
      imageflow.save %img, "output.png" : !imageflow.image
  }];

  let arguments = (ins ImageFlow_ImageType:$image, StrAttr:$filename);

  let assemblyFormat = "$image `,` $filename attr-dict `:` type($image)";
}

//point wise operations 

def ImageFlow_GrayscaleOp : ImageFlow_Op<"grayscale", [Pure]> {
  let summary = "Convert color image to grayscale";
  let description = [{
    Converts an RGB image to single-channel grayscale using standard weights.

    Example:
      %gray = imageflow.grayscale %img : !imageflow.image -> !imageflow.image
  }];

  let arguments = (ins ImageFlow_ImageType:$input);
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
}

def ImageFlow_ThresholdOp : ImageFlow_Op<"threshold", [Pure]> {
  let summary = "Apply binary threshold to an image";
  let description = [{
    Sets pixels >= threshold to 255 and pixels below threshold to 0.

    Example:
      %bin = imageflow.threshold %img, %thresh : (!imageflow.image, i32) -> !imageflow.image
  }];

  let arguments = (ins
    ImageFlow_ImageType:$input,
    I32:$threshold
  );
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$input `,` $threshold attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_ClampOp : ImageFlow_Op<"clamp", [Pure]> {
  let summary = "Clamp values between min and max";
  let description = [{
    Clamps image, pixel, or scalar values to the range [min_val, max_val].

    Example:
      %clamped = imageflow.clamp %img, %lo, %hi : (!imageflow.image, f32, f32) -> !imageflow.image
  }];

  let arguments = (ins
    AnyType:$input,
    AnyType:$min_val,
    AnyType:$max_val
  );
  let results = (outs AnyType:$result);

  let assemblyFormat = "$input `,` $min_val `,` $max_val attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_MapOp : ImageFlow_Op<"map", [Pure]> {
  let summary = "Apply a custom pixel function across an image";
  let description = [{
    Runs a user-defined pixel function on every pixel of the input image.

    Example:
      %out = imageflow.map %img, @brighten : !imageflow.image -> !imageflow.image
  }];

  let arguments = (ins
    ImageFlow_ImageType:$input,
    FlatSymbolRefAttr:$pixel_fn
  );
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$input `,` $pixel_fn attr-dict `:` type($input) `->` type($result)";
}

// spatial and convolution 

def ImageFlow_BlurOp : ImageFlow_Op<"blur", [Pure]> {
  let summary = "Box blur filter";
  let description = [{
    Averages pixel values across a k x k window with boundary handling for pixels at edge of image.

    Example:
      %blur = imageflow.blur %img, %k : (!imageflow.image, i32) -> !imageflow.image
      %blur_zero = imageflow.blur %img, %k boundary = "zero" : (!imageflow.image, i32) -> !imageflow.image
  }];

  let arguments = (ins
    ImageFlow_ImageType:$input,
    I32:$kernel_size,
    DefaultValuedStrAttr<StrAttr, "\"clamp\"">:$boundary
  );
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$input `,` $kernel_size (`boundary` `=` $boundary^)? attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_GaussianBlurOp : ImageFlow_Op<"gaussian_blur", [Pure]> {
  let summary = "Gaussian blur filter";
  let description = [{
    Smooths an image using Gaussian blur with window size k and sigma function for weighted kernel.

    Example:
      %g = imageflow.gaussian_blur %img, %k, %sigma : (!imageflow.image, i32, f32) -> !imageflow.image
  }];

  let arguments = (ins
    ImageFlow_ImageType:$input,
    I32:$kernel_size,
    F32:$sigma,
    DefaultValuedStrAttr<StrAttr, "\"clamp\"">:$boundary
  );
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$input `,` $kernel_size `,` $sigma (`boundary` `=` $boundary^)? attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_SharpenOp : ImageFlow_Op<"sharpen", [Pure]> {
  let summary = "Sharpen an image";
  let description = [{
    Enhances edges and details by adding high-frequency components scaled by strength.

    Example:
      %sharp = imageflow.sharpen %img, %strength : (!imageflow.image, f32) -> !imageflow.image
  }];

  let arguments = (ins
    ImageFlow_ImageType:$input,
    F32:$strength
  );
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$input `,` $strength attr-dict `:` functional-type(operands, results)";
}


#endif