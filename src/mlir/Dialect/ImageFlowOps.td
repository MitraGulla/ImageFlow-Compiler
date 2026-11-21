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
      %img = imageflow.load %filename : memref<10xi8> -> !imageflow.image
  }];

  let arguments = (ins AnyType:$filename);
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$filename attr-dict `:` type($filename) `->` type($result)";
}

def ImageFlow_SaveOp : ImageFlow_Op<"save", []> {
  let summary = "Save an image to a file";
  let description = [{
    Saves an image buffer to disk at the given file path.

    Example:
      imageflow.save %img, %filename : !imageflow.image, memref<10xi8>
  }];

  let arguments = (ins ImageFlow_ImageType:$image, AnyType:$filename);

  let assemblyFormat = "$image `,` $filename attr-dict `:` type($image) `,` type($filename)";
}

//point wise operations 

def ImageFlow_GrayscaleOp : ImageFlow_Op<"grayscale", [Pure]> {
  let summary = "Convert color image to grayscale";
  let description = [{
    Converts an RGB image to single-channel grayscale using standard weights.

    Example:
      %gray = imageflow.grayscale %img : !imageflow.image -> !imageflow.image
  }];

  let arguments = (ins AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$input);
  let results = (outs AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$result);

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
    AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$input,
    I32:$threshold
  );
  let results = (outs AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$result);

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
    Averages pixel values across a k x k window with boundary handling.

    Example:
      %blur = imageflow.blur %img, %k : (!imageflow.image, i32) -> !imageflow.image
      %blur_zero = imageflow.blur %img, %k boundary = "zero" : (!imageflow.image, i32) -> !imageflow.image
  }];

  let arguments = (ins
    AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$input,
    I32:$kernel_size,
    DefaultValuedStrAttr<StrAttr, "edge">:$boundary
  );
  let results = (outs AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$result);

  let assemblyFormat = "$input `,` $kernel_size (`boundary` `=` $boundary^)? attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_GaussianBlurOp : ImageFlow_Op<"gaussian_blur", [Pure]> {
  let summary = "Gaussian blur filter";
  let description = [{
    Smooths an image using Gaussian blur with window size k and sigma.

    Example:
      %g = imageflow.gaussian_blur %img, %k, %sigma : (!imageflow.image, i32, f32) -> !imageflow.image
  }];

  let arguments = (ins
    AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$input,
    I32:$kernel_size,
    F32:$sigma,
    DefaultValuedStrAttr<StrAttr, "edge">:$boundary
  );
  let results = (outs AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$result);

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
    AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$input,
    F32:$strength
  );
  let results = (outs AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$result);

  let assemblyFormat = "$input `,` $strength attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_MedianFilterOp : ImageFlow_Op<"median_filter", [Pure]> {
  let summary = "Median filter";
  let description = [{
    Replaces each pixel with the median in its k x k neighborhood to reduce noise.

    Example:
      %med = imageflow.median_filter %img, %k : (!imageflow.image, i32) -> !imageflow.image
  }];

  let arguments = (ins
    AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$input,
    I32:$kernel_size,
    DefaultValuedStrAttr<StrAttr, "edge">:$boundary
  );
  let results = (outs AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$result);

  let assemblyFormat = "$input `,` $kernel_size (`boundary` `=` $boundary^)? attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_SobelOp : ImageFlow_Op<"sobel", [Pure]> {
  let summary = "Sobel edge detection";
  let description = [{
    Calculates image gradient using Sobel filter in direction X, Y, or BOTH.

    Example:
      %edge = imageflow.sobel %img, "BOTH" : !imageflow.image -> !imageflow.image
  }];

  let arguments = (ins
    AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$input,
    StrAttr:$direction,
    DefaultValuedStrAttr<StrAttr, "edge">:$boundary
  );
  let results = (outs AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$result);

  let assemblyFormat = "$input `,` $direction (`boundary` `=` $boundary^)? attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_PrewittOp : ImageFlow_Op<"prewitt", [Pure]> {
  let summary = "Prewitt edge detection";
  let description = [{
    Calculates image gradient using Prewitt filter in direction X, Y, or BOTH.

    Example:
      %edge = imageflow.prewitt %img, "X" : !imageflow.image -> !imageflow.image
  }];

  let arguments = (ins
    AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$input,
    StrAttr:$direction,
    DefaultValuedStrAttr<StrAttr, "edge">:$boundary
  );
  let results = (outs AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$result);

  let assemblyFormat = "$input `,` $direction (`boundary` `=` $boundary^)? attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_LaplacianOp : ImageFlow_Op<"laplacian", [Pure]> {
  let summary = "Laplacian edge filter";
  let description = [{
    Applies a second-derivative Laplacian filter.

    Example:
      %lap = imageflow.laplacian %img : (!imageflow.image) -> !imageflow.image
  }];

  let arguments = (ins
    AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$input,
    DefaultValuedStrAttr<StrAttr, "edge">:$boundary
  );
  let results = (outs AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$result);

  let assemblyFormat = "$input (`boundary` `=` $boundary^)? attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_ConvolveOp : ImageFlow_Op<"convolve", [Pure]> {
  let summary = "2D convolution with a custom kernel";
  let description = [{
    Convolves an image with a custom 2D kernel matrix.

    Example:
      %out = imageflow.convolve %img, %kernel : (!imageflow.image, !imageflow.kernel) -> !imageflow.image
  }];

  let arguments = (ins
    AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$input,
    ImageFlow_KernelType:$kernel,
    DefaultValuedStrAttr<StrAttr, "edge">:$boundary
  );
  let results = (outs AnyTypeOf<[ImageFlow_ImageType, ImageFlow_PixelType]>:$result);

  let assemblyFormat = "$input `,` $kernel (`boundary` `=` $boundary^)? attr-dict `:` functional-type(operands, results)";
}

// geometric opeartion slike crop resize 
def ImageFlow_CropOp : ImageFlow_Op<"crop", [Pure]> {
  let summary = "Crop a rectangular area";
  let description = [{
    Crops a rectangular sub-region starting at (x, y) with given width and height.

    Example:
      %crop = imageflow.crop %img, %x, %y, %w, %h : (!imageflow.image, i32, i32, i32, i32) -> !imageflow.image
  }];

  let arguments = (ins
    ImageFlow_ImageType:$input,
    I32:$x,
    I32:$y,
    I32:$width,
    I32:$height
  );
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$input `,` $x `,` $y `,` $width `,` $height attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_RegionOp : ImageFlow_Op<"region", [Pure]> {
  let summary = "Create a spatial region view";
  let description = [{
    Creates a rectangular view of an image starting at (x, y) with given width and height.

    Example:
      %roi = imageflow.region %img, %x, %y, %w, %h : (!imageflow.image, i32, i32, i32, i32) -> !imageflow.image
  }];

  let arguments = (ins
    ImageFlow_ImageType:$input,
    I32:$x,
    I32:$y,
    I32:$width,
    I32:$height
  );
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$input `,` $x `,` $y `,` $width `,` $height attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_ResizeOp : ImageFlow_Op<"resize", [Pure]> {
  let summary = "Resize an image";
  let description = [{
    Resizes an image to the given width and height using bilinear interpolation.

    Example:
      %res = imageflow.resize %img, %w, %h : (!imageflow.image, i32, i32) -> !imageflow.image
  }];

  let arguments = (ins
    ImageFlow_ImageType:$input,
    I32:$width,
    I32:$height
  );
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$input `,` $width `,` $height attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_RotateOp : ImageFlow_Op<"rotate", [Pure]> {
  let summary = "Rotate an image";
  let description = [{
    Rotates an image clockwise by 0, 90, 180, or 270 degrees.

    Example:
      %rot = imageflow.rotate %img, %angle : (!imageflow.image, i32) -> !imageflow.image
  }];

  let arguments = (ins
    ImageFlow_ImageType:$input,
    I32:$angle
  );
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$input `,` $angle attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_FlipOp : ImageFlow_Op<"flip", [Pure]> {
  let summary = "Flip an image";
  let description = [{
    Flips an image in the HORIZONTAL or VERTICAL direction.

    Example:
      %flip = imageflow.flip %img, "HORIZONTAL" : !imageflow.image -> !imageflow.image
  }];

  let arguments = (ins
    ImageFlow_ImageType:$input,
    StrAttr:$direction
  );
  let results = (outs ImageFlow_ImageType:$result);

  let assemblyFormat = "$input `,` $direction attr-dict `:` type($input) `->` type($result)";
}

//kernel and pixel constructions 

def ImageFlow_KernelConstantOp : ImageFlow_Op<"kernel_const", [Pure]> {
  let summary = "Create a constant 2D kernel";
  let description = [{
    Creates a 2D convolution kernel with specified row and column sizes and values.

    Example:
      %k = imageflow.kernel_const [3, 3] [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0] : !imageflow.kernel
  }];

  let arguments = (ins
    I32Attr:$rows,
    I32Attr:$cols,
    F64ArrayAttr:$values
  );
  let results = (outs ImageFlow_KernelType:$result);

  let assemblyFormat = "`[` $rows `,` $cols `]` $values attr-dict `:` type($result)";
}

def ImageFlow_PixelRGBOp : ImageFlow_Op<"pixel_rgb", [Pure]> {
  let summary = "Create an integer RGB pixel";
  let description = [{
    Constructs an RGB pixel from integer channel values (0 to 255).

    Example:
      %px = imageflow.pixel_rgb %r, %g, %b : (i32, i32, i32) -> !imageflow.pixel
  }];

  let arguments = (ins I32:$r, I32:$g, I32:$b);
  let results = (outs ImageFlow_PixelType:$result);
  let assemblyFormat = "$r `,` $g `,` $b attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_PixelGrayOp : ImageFlow_Op<"pixel_gray", [Pure]> {
  let summary = "Create an integer grayscale pixel";
  let description = [{
    Constructs a grayscale pixel from an integer intensity value (0 to 255).

    Example:
      %px = imageflow.pixel_gray %val : (i32) -> !imageflow.pixel
  }];

  let arguments = (ins I32:$val);
  let results = (outs ImageFlow_PixelType:$result);
  let assemblyFormat = "$val attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_PixelRGBFOp : ImageFlow_Op<"pixel_rgbf", [Pure]> {
  let summary = "Create a floating-point RGB pixel";
  let description = [{
    Constructs an RGB pixel from float channel values (0.0 to 1.0).

    Example:
      %px = imageflow.pixel_rgbf %r, %g, %b : (f32, f32, f32) -> !imageflow.pixel
  }];

  let arguments = (ins F32:$r, F32:$g, F32:$b);
  let results = (outs ImageFlow_PixelType:$result);
  let assemblyFormat = "$r `,` $g `,` $b attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_PixelGrayFOp : ImageFlow_Op<"pixel_grayf", [Pure]> {
  let summary = "Create a floating-point grayscale pixel";
  let description = [{
    Constructs a grayscale pixel from a float intensity value (0.0 to 1.0).

    Example:
      %px = imageflow.pixel_grayf %val : (f32) -> !imageflow.pixel
  }];

  let arguments = (ins F32:$val);
  let results = (outs ImageFlow_PixelType:$result);
  let assemblyFormat = "$val attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_PixelExtractOp : ImageFlow_Op<"pixel_extract", [Pure]> {
  let summary = "Extract a channel from a Pixel as Float";
  let description = [{
    Extracts the red (0), green (1), or blue (2) channel value from a pixel as a float.

    Example:
      %val = imageflow.pixel_extract %pixel, %ch : (!imageflow.pixel, index) -> f32
  }];

  let arguments = (ins ImageFlow_PixelType:$pixel, Index:$channel);
  let results = (outs F32:$result);
  let assemblyFormat = "$pixel `,` $channel attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_PixelInsertOp : ImageFlow_Op<"pixel_insert", [Pure]> {
  let summary = "Insert a Float value into a channel of a Pixel";
  let description = [{
    Inserts a float value into the specified channel (0, 1, or 2) of a pixel and returns the updated pixel.

    Example:
      %new_px = imageflow.pixel_insert %pixel, %val, %ch : (!imageflow.pixel, f32, index) -> !imageflow.pixel
  }];

  let arguments = (ins ImageFlow_PixelType:$pixel, F32:$value, Index:$channel);
  let results = (outs ImageFlow_PixelType:$result);
  let assemblyFormat = "$pixel `,` $value `,` $channel attr-dict `:` functional-type(operands, results)";
}

// Arithmetic operations on images, pixels and scalars

def ImageFlow_AddOp : ImageFlow_Op<"add", [Pure]> {
  let summary = "Element-wise addition";
  let description = [{
    Adds two images, pixels, or an image/pixel with a scalar.

    Example:
      %res = imageflow.add %img1, %img2 : (!imageflow.image, !imageflow.image) -> !imageflow.image
  }];

  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def ImageFlow_SubOp : ImageFlow_Op<"sub", [Pure]> {
  let summary = "Element-wise subtraction";
  let description = [{
    Subtracts two images, pixels, or an image/pixel with a scalar.

    Example:
      %diff = imageflow.sub %original, %blurred : (!imageflow.image, !imageflow.image) -> !imageflow.image
  }];

  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def ImageFlow_MulOp : ImageFlow_Op<"mul", [Pure]> {
  let summary = "Element-wise multiplication";
  let description = [{
    Multiplies two images, pixels, or scales an image/pixel by a scalar.

    Example:
      %bright = imageflow.mul %img, %scalar : (!imageflow.image, f32) -> !imageflow.image
  }];

  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def ImageFlow_DivOp : ImageFlow_Op<"div", [Pure]> {
  let summary = "Element-wise division";
  let description = [{
    Divides two images, pixels, or divides an image/pixel by a scalar.

    Example:
      %res = imageflow.div %img, %scalar : (!imageflow.image, f32) -> !imageflow.image
  }];

  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

// Bitwise operations on images, pixels and integer scalars

def ImageFlow_AndOp : ImageFlow_Op<"and", [Pure]> {
  let summary = "Element-wise bitwise AND";
  let description = [{
    Computes bitwise AND of two images, pixels, or image/pixel with an integer scalar.
  }];

  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def ImageFlow_OrOp : ImageFlow_Op<"or", [Pure]> {
  let summary = "Element-wise bitwise OR";
  let description = [{
    Computes bitwise OR of two images, pixels, or image/pixel with an integer scalar.
  }];

  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def ImageFlow_XOrOp : ImageFlow_Op<"xor", [Pure]> {
  let summary = "Element-wise bitwise XOR";
  let description = [{
    Computes bitwise XOR of two images, pixels, or image/pixel with an integer scalar.
  }];

  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

// Pixel read,write indexing operations

def ImageFlow_ReadPixelOp : ImageFlow_Op<"read_pixel", [MemoryEffects<[MemRead]>]> {
  let summary = "Read a pixel from an image at (row, col)";
  let description = [{
    Reads a pixel from the given image at specified (row, col) coordinates.
  }];

  let arguments = (ins ImageFlow_ImageType:$image, Index:$row, Index:$col);
  let results = (outs ImageFlow_PixelType:$result);
  let assemblyFormat = "$image `,` $row `,` $col attr-dict `:` functional-type(operands, results)";
}

def ImageFlow_WritePixelOp : ImageFlow_Op<"write_pixel", [MemoryEffects<[MemWrite]>]> {
  let summary = "Write a pixel into an image at (row, col) in-place";
  let description = [{
    Writes a pixel value into the given image at specified (row, col) coordinates in-place.
  }];

  let arguments = (ins ImageFlow_ImageType:$image, Index:$row, Index:$col, ImageFlow_PixelType:$pixel);
  let assemblyFormat = "$image `,` $row `,` $col `,` $pixel attr-dict `:` type($image) `,` type($row) `,` type($col) `,` type($pixel)";
}

def ImageFlow_CopyOp : ImageFlow_Op<"copy", [Pure]> {
  let summary = "Create a distinct copy of an image buffer";
  let description = [{
    Allocates a new image buffer with identical dimensions and copies the pixel contents.
  }];

  let arguments = (ins ImageFlow_ImageType:$input);
  let results = (outs ImageFlow_ImageType:$result);
  let assemblyFormat = "$input attr-dict `:` functional-type(operands, results)";
}

// Pipeline fusion operations

def ImageFlow_YieldOp : ImageFlow_Op<"yield", [Terminator, Pure]> {
  let summary = "Yield a pixel value from a fused region";
  let arguments = (ins AnyType:$value);
  let assemblyFormat = "$value attr-dict `:` type($value)";
}

def ImageFlow_FuseOp : ImageFlow_Op<"fuse", [Pure]> {
  let summary = "Fused image pipeline operation";
  let description = [{
    Fuses a pipeline of per-pixel operations into a single kernel over input image(s).
  }];

  let arguments = (ins Variadic<ImageFlow_ImageType>:$inputs);
  let results = (outs ImageFlow_ImageType:$result);
  let regions = (region SizedRegion<1>:$body);

  let hasVerifier = 1;
  let assemblyFormat = "`(` $inputs `)` $body attr-dict `:` functional-type($inputs, results)";
}

#endif
