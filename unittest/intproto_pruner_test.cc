// (C) Copyright 2026, tesseract contributors.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Spec for the integer-template class-pruner loader.
// These tests fail while a class-pruner count from the file can be larger
// than ClassPruners[] / TempClassPruner, and while a short pruner body still
// keeps the partial template. They pass once ReadIntTemplates rejects a
// count above the fixed array before any pruner pointer is stored, and
// returns null (after freeing the partial template) when a pruner body is
// short.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#ifndef DISABLED_LEGACY_ENGINE

#  include <tesseract/baseapi.h>
#  include "adaptive.h"
#  include "classify.h"
#  include "intproto.h"
#  include "serialis.h"
#  include "tessdatamanager.h"
#  include "tesseractclass.h"

namespace tesseract {
namespace {

void AppendPod(std::string *out, const void *bytes, size_t size) {
  out->append(static_cast<const char *>(bytes), size);
}

template <typename T>
void AppendPod(std::string *out, T value) {
  AppendPod(out, &value, sizeof(value));
}

// Integer-template component. version_id is the on-disk value: negative
// values select the versioned header (the value the reader negates).
// full_bodies writes one complete CLASS_PRUNER_STRUCT per pruner so the
// body read succeeds; otherwise the component ends after the header.
std::string BuildIntTemp(int32_t version_id, uint32_t unicharset_size,
                         uint32_t num_class_pruners, uint32_t num_classes,
                         bool full_bodies) {
  std::string out;
  AppendPod<uint32_t>(&out, unicharset_size);
  AppendPod<int32_t>(&out, version_id);
  AppendPod<uint32_t>(&out, num_class_pruners);
  if (version_id < 0) {
    AppendPod<uint32_t>(&out, num_classes);
  }
  if (full_bodies && num_class_pruners > 0) {
    const size_t pruner_bytes = sizeof(CLASS_PRUNER_STRUCT);
    out.append(pruner_bytes * static_cast<size_t>(num_class_pruners), '\0');
  }
  return out;
}

std::string MinimalUnicharset() {
  return "1\nNULL 0\n";
}

std::string MinimalPffmtable() {
  return "\n";
}

std::string MinimalNormproto() {
  return "0\n";
}

std::vector<char> BuildTraineddata(const std::string &inttemp) {
  TessdataManager mgr;
  const std::string unicharset = MinimalUnicharset();
  const std::string pffmtable = MinimalPffmtable();
  const std::string normproto = MinimalNormproto();
  mgr.OverwriteEntry(TESSDATA_UNICHARSET, unicharset.data(), unicharset.size());
  mgr.OverwriteEntry(TESSDATA_INTTEMP, inttemp.data(), inttemp.size());
  mgr.OverwriteEntry(TESSDATA_PFFMTABLE, pffmtable.data(), pffmtable.size());
  mgr.OverwriteEntry(TESSDATA_NORMPROTO, normproto.data(), normproto.size());
  std::vector<char> serialized;
  mgr.Serialize(&serialized);
  return serialized;
}

// Load the inttemp component the same way InitAdaptiveClassifier does, and
// confirm the container copies the component bytes through unchanged.
std::string IntTempFromTraineddata(const std::vector<char> &traineddata) {
  TessdataManager mgr;
  EXPECT_TRUE(mgr.LoadMemBuffer("crafted", traineddata.data(), traineddata.size()));
  TFile fp;
  EXPECT_TRUE(mgr.GetComponent(TESSDATA_INTTEMP, &fp));
  std::string bytes(traineddata.size(), '\0');
  // The component is the whole entry; read it back from the TFile.
  const size_t n = fp.FRead(&bytes[0], 1, bytes.size());
  bytes.resize(n);
  return bytes;
}

INT_TEMPLATES_STRUCT *ReadTemplates(const std::string &inttemp) {
  Classify classify;
  TFile fp;
  fp.Open(inttemp.data(), inttemp.size());
  return classify.ReadIntTemplates(&fp);
}

// A returned template whose pruner count may be past the array must not be
// destroyed: the destructor walks ClassPruners[] with that count.
void ExpectRejected(INT_TEMPLATES_STRUCT *templates) {
  EXPECT_EQ(nullptr, templates);
}

TEST(IntProtoPrunerTest, AcceptsOneCompletePruner) {
  const std::string inttemp = BuildIntTemp(-5, 0, 1, 0, true);
  INT_TEMPLATES_STRUCT *templates = ReadTemplates(inttemp);
  ASSERT_NE(nullptr, templates);
  EXPECT_EQ(1u, templates->NumClassPruners);
  EXPECT_NE(nullptr, templates->ClassPruners[0]);
  delete templates;
}

TEST(IntProtoPrunerTest, RejectsShortPrunerBody) {
  // Count is inside the array. The body is missing, so the read fails.
  // The loader must free the partial template and return null instead of
  // keeping the pointer it allocated for that failed read.
  const std::string inttemp = BuildIntTemp(-5, 0, 1, 0, false);
  ExpectRejected(ReadTemplates(inttemp));
}

TEST(IntProtoPrunerTest, RejectsPrunerCountPastArrayOnShortRead) {
  // First index past ClassPruners[]. The body is absent, which is the
  // shape the attack uses: the failed read must not still store the pointer.
  const uint32_t count = static_cast<uint32_t>(MAX_NUM_CLASS_PRUNERS) + 1;
  const std::string inttemp = BuildIntTemp(-5, 0, count, 0, false);
  ExpectRejected(ReadTemplates(inttemp));
}

TEST(IntProtoPrunerTest, RejectsPrunerCountPastArrayWhenBodiesArePresent) {
  // Every pruner body is present, so a fix that only bails out on a short
  // read still executes the store at index MAX_NUM_CLASS_PRUNERS.
  const uint32_t count = static_cast<uint32_t>(MAX_NUM_CLASS_PRUNERS) + 1;
  const std::string inttemp = BuildIntTemp(-5, 0, count, 0, true);
  ExpectRejected(ReadTemplates(inttemp));
}

TEST(IntProtoPrunerTest, RejectsLegacyPrunerCountPastTemporaryArray) {
  // version_id >= 0 is the pre-version header: that value is NumClasses,
  // and version 0 takes the TempClassPruner[] path. The vector is sized to
  // MAX_NUM_CLASS_PRUNERS, and the same count is used as the index.
  const uint32_t count = static_cast<uint32_t>(MAX_NUM_CLASS_PRUNERS) + 1;
  const std::string inttemp = BuildIntTemp(0, 0, count, 0, false);
  ExpectRejected(ReadTemplates(inttemp));
}

TEST(IntProtoPrunerTest, AdaptedTemplatesUseTheSameLoader) {
  const uint32_t count = static_cast<uint32_t>(MAX_NUM_CLASS_PRUNERS) + 1;
  const std::string inttemp = BuildIntTemp(-5, 0, count, 0, false);
  // ReadAdaptedTemplates first consumes sizeof(ADAPT_TEMPLATES_STRUCT)
  // bytes, then calls ReadIntTemplates on the remainder.
  std::string file(sizeof(ADAPT_TEMPLATES_STRUCT), '\0');
  file += inttemp;
  Classify classify;
  TFile fp;
  fp.Open(file.data(), file.size());
  ADAPT_TEMPLATES_STRUCT *adapted = classify.ReadAdaptedTemplates(&fp);
  // Rejecting the component may return null, or an adapted-template object
  // whose integer templates were not kept. Either is safe. The destructor
  // dereferences Templates, so a rejected object is not destroyed here.
  if (adapted != nullptr) {
    EXPECT_EQ(nullptr, adapted->Templates);
  }
}

TEST(IntProtoPrunerTest, InitAdaptiveClassifierReadsIntTempFromTraineddata) {
  const uint32_t count = static_cast<uint32_t>(MAX_NUM_CLASS_PRUNERS) + 1;
  const std::string inttemp = BuildIntTemp(-5, 0, count, 0, false);
  const std::vector<char> traineddata = BuildTraineddata(inttemp);
  EXPECT_EQ(inttemp, IntTempFromTraineddata(traineddata));

  TessdataManager mgr;
  ASSERT_TRUE(mgr.LoadMemBuffer("crafted", traineddata.data(), traineddata.size()));
  Classify classify;
  // InitAdaptiveClassifier loads inttemp only when this prefix is set.
  classify.language_data_path_prefix = "crafted.";
  classify.InitAdaptiveClassifier(&mgr);
  EXPECT_EQ(nullptr, classify.PreTrainedTemplates);
}

TEST(IntProtoPrunerTest, ApiInitLoadsOversizedPrunerCountFromMemory) {
  const uint32_t count = static_cast<uint32_t>(MAX_NUM_CLASS_PRUNERS) + 1;
  const std::string inttemp = BuildIntTemp(-5, 0, count, 0, false);
  const std::vector<char> traineddata = BuildTraineddata(inttemp);

  TessBaseAPI api;
  // data_size != 0 selects the in-memory traineddata entry point.
  // OEM_DEFAULT with a base-only file (unicharset + inttemp, no LSTM)
  // selects the legacy engine, which reads the inttemp component.
  const int init_result = api.Init(traineddata.data(), static_cast<int>(traineddata.size()),
                                   "crafted", OEM_DEFAULT, nullptr, 0, nullptr, nullptr, false,
                                   nullptr);
  ASSERT_EQ(0, init_result);
  ASSERT_NE(nullptr, api.tesseract());
  EXPECT_EQ(OEM_TESSERACT_ONLY, static_cast<OcrEngineMode>(
                                    static_cast<int>(api.tesseract()->tessedit_ocr_engine_mode)));
  EXPECT_EQ(nullptr, api.tesseract()->PreTrainedTemplates);
}

}  // namespace
}  // namespace tesseract

#else  // DISABLED_LEGACY_ENGINE

TEST(IntProtoPrunerTest, LegacyEngineRequired) {
  GTEST_SKIP() << "The integer-template loader is not built when the legacy engine is disabled.";
}

#endif
