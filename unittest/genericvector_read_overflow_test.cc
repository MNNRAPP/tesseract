// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Spec for GenericVector::read. These tests fail while a used-count that is
// negative or larger than the reserved count is still applied to the buffer.
// A fixed reader rejects that input before any element reader runs, leaves the
// vector empty, and still loads a vector whose used count fits in its reserve.

#include "gtest/gtest.h"

#include "fontinfo.h"
#include "genericvector.h"
#include "serialis.h"
#include "tessdatamanager.h"
#include "unicity_table.h"

#ifdef HAVE_CONFIG_H
#  include "config_auto.h"
#endif
#ifndef DISABLED_LEGACY_ENGINE
#  include "classify.h"
#endif

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace tesseract {
namespace {

template <typename T>
void Append(std::vector<char> *buf, T value) {
  static_assert(std::is_trivially_copyable<T>::value, "Append requires a trivial value");
  const char *bytes = reinterpret_cast<const char *>(&value);
  buf->insert(buf->end(), bytes, bytes + sizeof(value));
}

void AppendBytes(std::vector<char> *buf, const void *data, size_t size) {
  const char *bytes = static_cast<const char *>(data);
  buf->insert(buf->end(), bytes, bytes + size);
}

void AppendFont(std::vector<char> *buf, const char *name, uint32_t properties) {
  const uint32_t length = static_cast<uint32_t>(strlen(name));
  Append(buf, length);
  AppendBytes(buf, name, length);
  Append(buf, properties);
}

// One spacing record that stores a spacing vector on the FontInfo.
void AppendSpacing(std::vector<char> *buf) {
  Append(buf, int32_t{1});
  Append(buf, int16_t{1});
  Append(buf, int16_t{1});
  Append(buf, int32_t{-1});
}

std::vector<char> VectorBytes(int32_t reserved, int32_t used, const std::vector<char> &body) {
  std::vector<char> out;
  Append(&out, reserved);
  Append(&out, used);
  out.insert(out.end(), body.begin(), body.end());
  return out;
}

std::vector<char> IntBody(int32_t count, int32_t value) {
  std::vector<char> body;
  for (int32_t i = 0; i < count; ++i) {
    Append(&body, value + i);
  }
  return body;
}

std::vector<char> FontBody(int count, const char *name) {
  std::vector<char> body;
  for (int i = 0; i < count; ++i) {
    AppendFont(&body, name, static_cast<uint32_t>(i));
  }
  return body;
}

std::vector<char> SpacingBody(int count) {
  std::vector<char> body;
  for (int i = 0; i < count; ++i) {
    AppendSpacing(&body);
  }
  return body;
}

std::vector<char> FontSetBody(int count) {
  std::vector<char> body;
  for (int i = 0; i < count; ++i) {
    Append(&body, uint32_t{0});
  }
  return body;
}

void OpenBytes(const std::vector<char> &bytes, TFile *fp) {
  ASSERT_TRUE(fp->Open(bytes.data(), bytes.size()));
}

// Integer templates, version 4 or 5, with no classes. The font-table bytes are
// the on-disk records ReadIntTemplates passes to GenericVector::read.
std::vector<char> BuildInttemp(int version, int32_t font_reserved, int32_t font_used,
                               const std::vector<char> &font_body, bool with_spacing,
                               int32_t spacing_reserved, int32_t spacing_used,
                               const std::vector<char> &spacing_body, bool with_fontset,
                               int32_t set_reserved, int32_t set_used,
                               const std::vector<char> &set_body) {
  std::vector<char> out;
  Append(&out, uint32_t{0});
  Append(&out, static_cast<int32_t>(-version));
  Append(&out, uint32_t{0});
  Append(&out, uint32_t{0});
  Append(&out, font_reserved);
  Append(&out, font_used);
  out.insert(out.end(), font_body.begin(), font_body.end());
  if (with_spacing) {
    Append(&out, spacing_reserved);
    Append(&out, spacing_used);
    out.insert(out.end(), spacing_body.begin(), spacing_body.end());
  }
  if (with_fontset) {
    Append(&out, set_reserved);
    Append(&out, set_used);
    out.insert(out.end(), set_body.begin(), set_body.end());
  }
  return out;
}

#ifndef DISABLED_LEGACY_ENGINE
void LoadInttemp(const std::vector<char> &inttemp, Classify *classify) {
  TessdataManager writer;
  writer.OverwriteEntry(TESSDATA_INTTEMP, inttemp.data(), static_cast<int>(inttemp.size()));
  const char cutoffs[] = "\n";
  const char normproto[] = "0\n";
  writer.OverwriteEntry(TESSDATA_PFFMTABLE, cutoffs, 1);
  writer.OverwriteEntry(TESSDATA_NORMPROTO, normproto, 2);
  std::vector<char> trained;
  writer.Serialize(&trained);

  TessdataManager loaded;
  ASSERT_TRUE(loaded.LoadMemBuffer("crafted.traineddata", trained.data(),
                                   static_cast<int>(trained.size())));
  classify->language_data_path_prefix = "crafted.";
  classify->InitAdaptiveClassifier(&loaded);
}
#endif

}  // namespace

TEST(GenericVectorReadOverflow, RejectsUsedCountAboveReservedWithoutReadingElements) {
  const int32_t reserved = 0;
  const int32_t used = 1;
  std::vector<char> bytes = VectorBytes(reserved, used, IntBody(used, 10));
  TFile fp;
  OpenBytes(bytes, &fp);
  int calls = 0;
  GenericVector<int32_t> values;
  const bool ok = values.read(&fp, [&](TFile *file, int32_t *out) {
    ++calls;
    return file->DeSerialize(out);
  });
  EXPECT_FALSE(ok);
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(values.size(), 0u);
}

TEST(GenericVectorReadOverflow, RejectsNegativeUsedCount) {
  std::vector<char> bytes = VectorBytes(4, -1, {});
  TFile fp;
  OpenBytes(bytes, &fp);
  int calls = 0;
  GenericVector<int32_t> values;
  const bool ok = values.read(&fp, [&](TFile *file, int32_t *out) {
    ++calls;
    return file->DeSerialize(out);
  });
  EXPECT_FALSE(ok);
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(values.size(), 0u);
}

TEST(GenericVectorReadOverflow, RejectsNegativeReservedCount) {
  std::vector<char> bytes = VectorBytes(-1, 0, {});
  TFile fp;
  OpenBytes(bytes, &fp);
  GenericVector<int32_t> values;
  EXPECT_FALSE(values.read(&fp, nullptr));
  EXPECT_EQ(values.size(), 0u);
}

TEST(GenericVectorReadOverflow, RejectsRawReadPastReservedCapacity) {
  const int32_t reserved = 4;
  const int32_t used = 5;
  std::vector<char> bytes = VectorBytes(reserved, used, IntBody(used, 1));
  TFile fp;
  OpenBytes(bytes, &fp);
  GenericVector<int32_t> values;
  EXPECT_FALSE(values.read(&fp, nullptr));
  EXPECT_EQ(values.size(), 0u);
}

TEST(GenericVectorReadOverflow, RejectsCallbackReadPastDefaultCapacity) {
  const int32_t reserved = 0;
  const int32_t used = 5;
  std::vector<char> bytes = VectorBytes(reserved, used, IntBody(used, 3));
  TFile fp;
  OpenBytes(bytes, &fp);
  int calls = 0;
  GenericVector<int32_t> values;
  const bool ok = values.read(&fp, [&](TFile *file, int32_t *out) {
    ++calls;
    return file->DeSerialize(out);
  });
  EXPECT_FALSE(ok);
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(values.size(), 0u);
}

TEST(GenericVectorReadOverflow, LoadsUsedCountThatFitsReserve) {
  const int32_t reserved = 8;
  const int32_t used = 3;
  std::vector<char> bytes = VectorBytes(reserved, used, IntBody(used, 10));
  TFile fp;
  OpenBytes(bytes, &fp);
  int calls = 0;
  GenericVector<int32_t> values;
  const bool ok = values.read(&fp, [&](TFile *file, int32_t *out) {
    ++calls;
    return file->DeSerialize(out);
  });
  EXPECT_TRUE(ok);
  EXPECT_EQ(calls, used);
  ASSERT_EQ(values.size(), static_cast<unsigned>(used));
  EXPECT_EQ(values[0], 10);
  EXPECT_EQ(values[1], 11);
  EXPECT_EQ(values[2], 12);
}

TEST(GenericVectorReadOverflow, LoadsRawValuesThatFitReserve) {
  const int32_t reserved = 4;
  const int32_t used = 4;
  std::vector<char> bytes = VectorBytes(reserved, used, IntBody(used, 7));
  TFile fp;
  OpenBytes(bytes, &fp);
  GenericVector<int32_t> values;
  EXPECT_TRUE(values.read(&fp, nullptr));
  ASSERT_EQ(values.size(), static_cast<unsigned>(used));
  EXPECT_EQ(values[0], 7);
  EXPECT_EQ(values[3], 10);
}

TEST(GenericVectorReadOverflow, EmptyVectorIsNotAMismatch) {
  std::vector<char> bytes = VectorBytes(0, 0, {});
  TFile fp;
  OpenBytes(bytes, &fp);
  int calls = 0;
  GenericVector<int32_t> values;
  const bool ok = values.read(&fp, [&](TFile *file, int32_t *out) {
    ++calls;
    return file->DeSerialize(out);
  });
  EXPECT_TRUE(ok);
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(values.size(), 0u);
}

TEST(GenericVectorReadOverflow, FailedElementReadFailsTheVectorRead) {
  const int32_t reserved = 4;
  const int32_t used = 3;
  std::vector<char> bytes = VectorBytes(reserved, used, IntBody(used, 1));
  TFile fp;
  OpenBytes(bytes, &fp);
  int calls = 0;
  GenericVector<int32_t> values;
  const bool ok = values.read(&fp, [&](TFile *file, int32_t *out) {
    ++calls;
    if (calls == 2) {
      return false;
    }
    return file->DeSerialize(out);
  });
  EXPECT_FALSE(ok);
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(values.size(), 0u);
}

TEST(GenericVectorReadOverflow, ShortElementReadFailsTheVectorRead) {
  std::vector<char> bytes = VectorBytes(4, 2, {});
  TFile fp;
  OpenBytes(bytes, &fp);
  GenericVector<int32_t> values;
  EXPECT_FALSE(values.read(&fp, nullptr));
  EXPECT_EQ(values.size(), 0u);
}

TEST(GenericVectorReadOverflow, FontInfoReaderRejectsMismatchedLength) {
  const int32_t reserved = 0;
  const int32_t used = 5;
  std::vector<char> bytes = VectorBytes(reserved, used, FontBody(used, "A"));
  TFile fp;
  OpenBytes(bytes, &fp);
  int calls = 0;
  UnicityTable<FontInfo> fonts;
  fonts.set_clear_callback(FontInfoDeleteCallback);
  const bool ok = fonts.read(&fp, [&](TFile *file, FontInfo *font) {
    ++calls;
    return read_info(file, font);
  });
  EXPECT_FALSE(ok);
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(fonts.size(), 0);
}

TEST(GenericVectorReadOverflow, FontSpacingReaderRejectsMismatchedLength) {
  const int32_t reserved = 0;
  const int32_t used = 5;
  std::vector<char> bytes = VectorBytes(reserved, used, SpacingBody(used));
  TFile fp;
  OpenBytes(bytes, &fp);
  int calls = 0;
  UnicityTable<FontInfo> fonts;
  fonts.set_clear_callback(FontInfoDeleteCallback);
  const bool ok = fonts.read(&fp, [&](TFile *file, FontInfo *font) {
    ++calls;
    return read_spacing_info(file, font);
  });
  EXPECT_FALSE(ok);
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(fonts.size(), 0);
}

TEST(GenericVectorReadOverflow, FontSetReaderRejectsMismatchedLength) {
  const int32_t reserved = 0;
  const int32_t used = 5;
  std::vector<char> bytes = VectorBytes(reserved, used, FontSetBody(used));
  TFile fp;
  OpenBytes(bytes, &fp);
  int calls = 0;
  UnicityTable<FontSet> font_sets;
  const bool ok = font_sets.read(&fp, [&](TFile *file, FontSet *font_set) {
    ++calls;
    return file->DeSerialize(*font_set);
  });
  EXPECT_FALSE(ok);
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(font_sets.size(), 0);
}

TEST(GenericVectorReadOverflow, FontInfoReaderLoadsFittingTable) {
  std::vector<char> body;
  AppendFont(&body, "Serif", 2);
  AppendFont(&body, "Sans", 4);
  std::vector<char> bytes = VectorBytes(2, 2, body);
  TFile fp;
  OpenBytes(bytes, &fp);
  UnicityTable<FontInfo> fonts;
  fonts.set_clear_callback(FontInfoDeleteCallback);
  ASSERT_TRUE(fonts.read(&fp, read_info));
  ASSERT_EQ(fonts.size(), 2);
  EXPECT_STREQ(fonts.at(0).name, "Serif");
  EXPECT_EQ(fonts.at(0).properties, 2u);
  EXPECT_STREQ(fonts.at(1).name, "Sans");
  EXPECT_EQ(fonts.at(1).properties, 4u);
}

#ifndef DISABLED_LEGACY_ENGINE

TEST(GenericVectorReadOverflow, EngineLoadsFittingFontTableFromTraineddata) {
  std::vector<char> font_body;
  AppendFont(&font_body, "Serif", 8);
  const std::vector<char> inttemp =
      BuildInttemp(4, 1, 1, font_body, false, 0, 0, {}, true, 1, 1, FontSetBody(1));
  Classify classify;
  LoadInttemp(inttemp, &classify);
  ASSERT_EQ(classify.get_fontinfo_table().size(), 1);
  EXPECT_STREQ(classify.get_fontinfo_table().at(0).name, "Serif");
  EXPECT_EQ(classify.get_fontinfo_table().at(0).properties, 8u);
  EXPECT_EQ(classify.get_fontset_table().size(), 1);
}

TEST(GenericVectorReadOverflow, EngineRejectsFontTableUsedPastReserve) {
  // Reserved 0 leaves the vector at its initial capacity. Used 5 asks the
  // font callback to write a FontInfo past that buffer.
  const std::vector<char> inttemp =
      BuildInttemp(4, 0, 5, FontBody(5, ""), false, 0, 0, {}, false, 0, 0, {});
  Classify classify;
  LoadInttemp(inttemp, &classify);
  EXPECT_EQ(classify.get_fontinfo_table().size(), 0);
  EXPECT_EQ(classify.get_fontset_table().size(), 0);
}

TEST(GenericVectorReadOverflow, EngineRejectsFontSetUsedPastReserve) {
  std::vector<char> font_body;
  AppendFont(&font_body, "Serif", 1);
  const std::vector<char> inttemp =
      BuildInttemp(4, 1, 1, font_body, false, 0, 0, {}, true, 0, 5, FontSetBody(5));
  Classify classify;
  LoadInttemp(inttemp, &classify);
  ASSERT_EQ(classify.get_fontinfo_table().size(), 1);
  EXPECT_STREQ(classify.get_fontinfo_table().at(0).name, "Serif");
  EXPECT_EQ(classify.get_fontset_table().size(), 0);
}

TEST(GenericVectorReadOverflow, EngineRejectsSpacingTableUsedPastReserve) {
  std::vector<char> font_body;
  AppendFont(&font_body, "Serif", 1);
  const std::vector<char> inttemp = BuildInttemp(5, 1, 1, font_body, true, 0, 5, SpacingBody(5),
                                                 false, 0, 0, {});
  Classify classify;
  LoadInttemp(inttemp, &classify);
  ASSERT_EQ(classify.get_fontinfo_table().size(), 1);
  EXPECT_STREQ(classify.get_fontinfo_table().at(0).name, "Serif");
  EXPECT_EQ(classify.get_fontset_table().size(), 0);
}

#endif  // DISABLED_LEGACY_ENGINE

}  // namespace tesseract
