// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Spec for the crop rectangle used by thresholding.
//
// TessBaseAPI::SetRectangle, TessBaseAPI::TesseractRect, and the C wrappers
// TessBaseAPISetRectangle and TessBaseAPIRect store left/top/width/height
// with no comparison to the image. The default Otsu thresholder then reads
// those coordinates from the source Pix (HistogramRect and ThresholdRectToPix).
//
// A rectangle that does not intersect the image must fail without reading
// pixels. A rectangle that extends outside the image must either fail or be
// clipped to the intersection before any source pixel is read. An in-bounds
// rectangle must still threshold. These checks happen at threshold time, so
// a bounds test that does not change the coordinates actually read still fails
// this file when it is built with AddressSanitizer.

#include <gtest/gtest.h>

#include <tesseract/baseapi.h>
#include <tesseract/capi.h>

#include <allheaders.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kWidth = 16;
constexpr int kHeight = 16;

bool AddressSanitizerActive() {
#if defined(__SANITIZE_ADDRESS__)
  return true;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
  return true;
#  endif
#endif
  return false;
}

enum class PixelFormat { kGray, kRgb, kRgba };

struct RawImage {
  std::vector<unsigned char> data;
  int width = 0;
  int height = 0;
  int bytes_per_pixel = 0;
  int bytes_per_line = 0;
};

RawImage MakeImage(PixelFormat format, int width, int height) {
  RawImage image;
  image.width = width;
  image.height = height;
  switch (format) {
    case PixelFormat::kGray:
      image.bytes_per_pixel = 1;
      break;
    case PixelFormat::kRgb:
      image.bytes_per_pixel = 3;
      break;
    case PixelFormat::kRgba:
      image.bytes_per_pixel = 4;
      break;
  }
  image.bytes_per_line = width * image.bytes_per_pixel;
  image.data.resize(static_cast<size_t>(image.bytes_per_line) * height);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const unsigned char value = static_cast<unsigned char>(16 + x * 5 + y * 3);
      unsigned char *pixel = &image.data[y * image.bytes_per_line + x * image.bytes_per_pixel];
      pixel[0] = value;
      if (image.bytes_per_pixel > 1) {
        pixel[1] = static_cast<unsigned char>(255 - value);
        pixel[2] = static_cast<unsigned char>(value / 2);
      }
      if (image.bytes_per_pixel > 3) {
        pixel[3] = 255;
      }
    }
  }
  return image;
}

struct OwnedPix {
  Pix *pix = nullptr;
  ~OwnedPix() {
    pixDestroy(&pix);
  }
  OwnedPix() = default;
  explicit OwnedPix(Pix *p) : pix(p) {}
  OwnedPix(const OwnedPix &) = delete;
  OwnedPix &operator=(const OwnedPix &) = delete;
};

// Intersection of the requested rectangle with the image, using a wide
// accumulator so left+width cannot wrap around the check.
bool ClippedSize(int image_width, int image_height, int left, int top, int width, int height,
                 int *clipped_width, int *clipped_height) {
  if (width <= 0 || height <= 0) {
    return false;
  }
  const std::int64_t x0 = left < 0 ? 0 : left;
  const std::int64_t y0 = top < 0 ? 0 : top;
  const std::int64_t x1_raw = static_cast<std::int64_t>(left) + width;
  const std::int64_t y1_raw = static_cast<std::int64_t>(top) + height;
  const std::int64_t x1 = x1_raw > image_width ? image_width : x1_raw;
  const std::int64_t y1 = y1_raw > image_height ? image_height : y1_raw;
  if (x1 <= x0 || y1 <= y0) {
    return false;
  }
  *clipped_width = static_cast<int>(x1 - x0);
  *clipped_height = static_cast<int>(y1 - y0);
  return true;
}

// must_accept is for a rectangle already known to lie inside the image.
// Other rectangles may be rejected or clipped to the intersection. A result
// whose size is the unclipped request is the unchecked read.
void ExpectSafeThreshold(Pix *pix, int image_width, int image_height, int left, int top, int width,
                         int height, bool must_accept) {
  int clipped_width = 0;
  int clipped_height = 0;
  const bool overlaps =
      ClippedSize(image_width, image_height, left, top, width, height, &clipped_width,
                  &clipped_height);
  if (!overlaps) {
    EXPECT_EQ(nullptr, pix);
    return;
  }
  if (pix == nullptr) {
    EXPECT_FALSE(must_accept);
    return;
  }
  EXPECT_EQ(clipped_width, pixGetWidth(pix));
  EXPECT_EQ(clipped_height, pixGetHeight(pix));
  EXPECT_GT(pixGetWidth(pix), 0);
  EXPECT_GT(pixGetHeight(pix), 0);
  EXPECT_LE(pixGetWidth(pix), image_width);
  EXPECT_LE(pixGetHeight(pix), image_height);
  EXPECT_EQ(1, pixGetDepth(pix));
}

class CppCropApi {
public:
  CppCropApi() {
    api_.InitForAnalysePage();
    method_set_ = api_.SetVariable("thresholding_method", "0");
  }

  bool method_set() const {
    return method_set_;
  }

  Pix *Threshold(const RawImage &image, int left, int top, int width, int height) {
    api_.SetImage(image.data.data(), image.width, image.height, image.bytes_per_pixel,
                  image.bytes_per_line);
    api_.SetRectangle(left, top, width, height);
    return api_.GetThresholdedImage();
  }

  char *RecognizeRect(const RawImage &image, int left, int top, int width, int height) {
    return api_.TesseractRect(image.data.data(), image.bytes_per_pixel, image.bytes_per_line, left,
                              top, width, height);
  }

private:
  tesseract::TessBaseAPI api_;
  bool method_set_ = false;
};

class CCropApi {
public:
  CCropApi() {
    handle_ = TessBaseAPICreate();
    TessBaseAPIInitForAnalysePage(handle_);
    method_set_ = TessBaseAPISetVariable(handle_, "thresholding_method", "0") == TRUE;
  }

  bool method_set() const {
    return method_set_;
  }
  ~CCropApi() {
    TessBaseAPIEnd(handle_);
    TessBaseAPIDelete(handle_);
  }

  Pix *Threshold(const RawImage &image, int left, int top, int width, int height) {
    TessBaseAPISetImage(handle_, image.data.data(), image.width, image.height,
                        image.bytes_per_pixel, image.bytes_per_line);
    TessBaseAPISetRectangle(handle_, left, top, width, height);
    return TessBaseAPIGetThresholdedImage(handle_);
  }

  char *RecognizeRect(const RawImage &image, int left, int top, int width, int height) {
    return TessBaseAPIRect(handle_, image.data.data(), image.bytes_per_pixel, image.bytes_per_line,
                           left, top, width, height);
  }

private:
  TessBaseAPI *handle_ = nullptr;
  bool method_set_ = false;
};

struct CropCase {
  const char *name;
  int left;
  int top;
  int width;
  int height;
  bool must_accept;
};

// Shared by gray and color images. must_accept rectangles lie inside 16x16.
constexpr CropCase kCases[] = {
    {"full_image", 0, 0, kWidth, kHeight, true},
    {"interior", 2, 3, 10, 10, true},
    {"bottom_right_pixel", kWidth - 1, kHeight - 1, 1, 1, true},
    {"past_right", 10, 0, 20, kHeight, false},
    {"past_bottom", 0, 10, kWidth, 20, false},
    {"past_both", 8, 8, 20, 20, false},
    {"entirely_right", kWidth, 0, 12, 12, false},
    {"entirely_below", 0, kHeight, 12, 12, false},
    {"negative_origin_overlap", -4, -4, 10, 10, false},
    {"entirely_negative", -20, -20, 4, 4, false},
    {"negative_width", 0, 0, -5, 10, false},
    {"negative_height", 0, 0, 10, -5, false},
    {"zero_width", 0, 0, 0, 10, false},
    {"zero_height", 0, 0, 10, 0, false},
};

template <typename Api>
void RunCases(Api &api, PixelFormat format) {
  ASSERT_TRUE(api.method_set());
  const RawImage image = MakeImage(format, kWidth, kHeight);
  for (const CropCase &crop : kCases) {
    SCOPED_TRACE(crop.name);
    OwnedPix result(api.Threshold(image, crop.left, crop.top, crop.width, crop.height));
    ExpectSafeThreshold(result.pix, image.width, image.height, crop.left, crop.top, crop.width,
                        crop.height, crop.must_accept);
  }
}

template <typename Api>
void RunReuse(Api &api) {
  ASSERT_TRUE(api.method_set());
  const RawImage image = MakeImage(PixelFormat::kGray, kWidth, kHeight);
  {
    OwnedPix first(api.Threshold(image, 0, 0, kWidth, kHeight));
    ExpectSafeThreshold(first.pix, kWidth, kHeight, 0, 0, kWidth, kHeight, true);
  }
  {
    OwnedPix outside(api.Threshold(image, kWidth + 5, kHeight + 5, 12, 12));
    ExpectSafeThreshold(outside.pix, kWidth, kHeight, kWidth + 5, kHeight + 5, 12, 12, false);
  }
  {
    OwnedPix again(api.Threshold(image, 1, 1, 8, 8));
    ExpectSafeThreshold(again.pix, kWidth, kHeight, 1, 1, 8, 8, true);
  }
}

template <typename Api>
void RunRectApiOutside(Api &api) {
  ASSERT_TRUE(api.method_set());
  // TesseractRect invents the image width from bytes_per_line and the image
  // height from height+top. A 16x16 request at left=50 does not intersect that
  // image. width and height are both >= the API's minimum, so the call is not
  // rejected before the rectangle is stored.
  const RawImage image = MakeImage(PixelFormat::kGray, kWidth, kHeight);
  std::unique_ptr<char[]> text(
      api.RecognizeRect(image, /*left=*/50, /*top=*/0, /*width=*/16, /*height=*/16));
  EXPECT_EQ(nullptr, text.get());
}

}  // namespace

TEST(ThresholdRectTest, RequiresAddressSanitizer) {
  // A bounds check that still indexes the original rectangle reads past the
  // Pix buffer. Dimension checks do not see that read. AddressSanitizer does.
  EXPECT_TRUE(AddressSanitizerActive());
}

TEST(ThresholdRectTest, CppGrayRejectsOrClips) {
  CppCropApi api;
  RunCases(api, PixelFormat::kGray);
}

TEST(ThresholdRectTest, CppRgbRejectsOrClips) {
  CppCropApi api;
  RunCases(api, PixelFormat::kRgb);
}

TEST(ThresholdRectTest, CppRgbaRejectsOrClips) {
  CppCropApi api;
  RunCases(api, PixelFormat::kRgba);
}

TEST(ThresholdRectTest, CppGrayStaysUsableAfterOutsideRectangle) {
  CppCropApi api;
  RunReuse(api);
}

TEST(ThresholdRectTest, CGrayRejectsOrClips) {
  CCropApi api;
  RunCases(api, PixelFormat::kGray);
}

TEST(ThresholdRectTest, CRgbRejectsOrClips) {
  CCropApi api;
  RunCases(api, PixelFormat::kRgb);
}

TEST(ThresholdRectTest, CRgbaRejectsOrClips) {
  CCropApi api;
  RunCases(api, PixelFormat::kRgba);
}

TEST(ThresholdRectTest, CGrayStaysUsableAfterOutsideRectangle) {
  CCropApi api;
  RunReuse(api);
}

TEST(ThresholdRectTest, CppTesseractRectOutsideIsError) {
  CppCropApi api;
  RunRectApiOutside(api);
}

TEST(ThresholdRectTest, CTessBaseAPIRectOutsideIsError) {
  CCropApi api;
  RunRectApiOutside(api);
}
