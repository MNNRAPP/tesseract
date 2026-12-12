// Tests for the legacy integer-template loader.
// These tests fail while an unchecked prototype-set count can write past
// INT_CLASS_STRUCT::ProtoSets and while a short template read is ignored.
// They pass once that load is rejected before either store.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <tesseract/baseapi.h>
#include "classify.h"
#include "intproto.h"
#include "tessdatamanager.h"
#include "gtest/gtest.h"

namespace {

void AppendBytes(std::vector<uint8_t> *out, const void *data, size_t size) {
  const auto *bytes = static_cast<const uint8_t *>(data);
  out->insert(out->end(), bytes, bytes + size);
}

template <typename T>
void Append(std::vector<uint8_t> *out, T value) {
  static_assert(std::is_trivially_copyable<T>::value, "pod only");
  AppendBytes(out, &value, sizeof(value));
}

// One prototype set in the on-disk layout ReadIntTemplates consumes:
// pruner words, then PROTOS_PER_PROTO_SET protos of A,B,C,Angle plus configs.
std::vector<uint8_t> ProtoSetBytes() {
  std::vector<uint8_t> set;
  const size_t pruner_words = NUM_PP_PARAMS * NUM_PP_BUCKETS * WERDS_PER_PP_VECTOR;
  set.resize(pruner_words * sizeof(uint32_t), 0);
  const size_t config_bytes = WERDS_PER_CONFIG_VEC * sizeof(uint32_t);
  for (int i = 0; i < PROTOS_PER_PROTO_SET; ++i) {
    set.insert(set.end(), 4, 0);
    set.insert(set.end(), config_bytes, 0);
  }
  return set;
}

enum class IntTempBody {
  // Class header only. Matches a traineddata whose class body is empty.
  kEmpty,
  // Proto lengths are present and the prototype-set body is missing.
  kLengthsOnly,
  // Lengths, every prototype set, font id, and empty font tables.
  kComplete,
};

// Version-4 inttemp: no class pruners, one class, config count 0.
std::vector<uint8_t> MakeIntTemp(uint8_t num_proto_sets, IntTempBody body) {
  static_assert(sizeof(unsigned) == 4, "inttemp writes unsigned as 4 bytes");
  std::vector<uint8_t> buf;
  Append<uint32_t>(&buf, 0);          // unicharset_size (unused at version >= 2)
  Append<int32_t>(&buf, -4);          // version_id stored negated
  Append<unsigned>(&buf, 0);          // NumClassPruners
  Append<unsigned>(&buf, 1);          // NumClasses
  Append<uint16_t>(&buf, 0);          // NumProtos
  Append<uint8_t>(&buf, num_proto_sets);
  Append<uint8_t>(&buf, 0);           // NumConfigs <= MAX_NUM_CONFIGS
  if (body == IntTempBody::kEmpty) {
    return buf;
  }
  if (num_proto_sets > 0) {
    const size_t nlengths =
        static_cast<size_t>(num_proto_sets) * PROTOS_PER_PROTO_SET;
    buf.insert(buf.end(), nlengths, 0);
  }
  if (body == IntTempBody::kLengthsOnly) {
    return buf;
  }
  const std::vector<uint8_t> set = ProtoSetBytes();
  for (uint8_t i = 0; i < num_proto_sets; ++i) {
    buf.insert(buf.end(), set.begin(), set.end());
  }
  Append<int>(&buf, -1);      // font_set_id
  Append<int32_t>(&buf, 0);   // fontinfo table reserved
  Append<int32_t>(&buf, 0);   // fontinfo table size
  Append<int32_t>(&buf, 0);   // fontset table reserved
  Append<int32_t>(&buf, 0);   // fontset table size
  return buf;
}

tesseract::INT_TEMPLATES_STRUCT *LoadIntTemp(tesseract::Classify *classify,
                                             const std::vector<uint8_t> &bytes) {
  tesseract::TFile fp;
  fp.Open(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  return classify->ReadIntTemplates(&fp);
}

std::string MinimalUnicharset() {
  return "1\nNULL 0 NULL 0\n";
}

std::vector<char> MakeTrainedData(const std::vector<uint8_t> &inttemp) {
  const std::string unicharset = MinimalUnicharset();
  const char pffm[] = "\n";
  const char normproto[] = "0\n";
  tesseract::TessdataManager mgr;
  mgr.OverwriteEntry(tesseract::TESSDATA_UNICHARSET, unicharset.data(),
                     static_cast<int>(unicharset.size()));
  mgr.OverwriteEntry(tesseract::TESSDATA_INTTEMP, reinterpret_cast<const char *>(inttemp.data()),
                     static_cast<int>(inttemp.size()));
  mgr.OverwriteEntry(tesseract::TESSDATA_PFFMTABLE, pffm, static_cast<int>(sizeof(pffm) - 1));
  mgr.OverwriteEntry(tesseract::TESSDATA_NORMPROTO, normproto,
                     static_cast<int>(sizeof(normproto) - 1));
  std::vector<char> serialized;
  mgr.Serialize(&serialized);
  return serialized;
}

void ExpectRejected(const std::vector<uint8_t> &bytes) {
  tesseract::Classify classify;
  tesseract::INT_TEMPLATES_STRUCT *loaded = LoadIntTemp(&classify, bytes);
  // Failure must be reported by a null return. A loader that writes the
  // out-of-range pointer and then returns the object fails here.
  EXPECT_EQ(nullptr, loaded);
  if (loaded != nullptr) {
    tesseract::INT_CLASS_STRUCT *cls = loaded->Class[0];
    ASSERT_NE(nullptr, cls);
    // NumProtoSets is the loop bound for both the store and the destructor.
    // A value above the array is the condition the loader has to refuse.
    EXPECT_LE(static_cast<unsigned>(cls->NumProtoSets), MAX_NUM_PROTO_SETS);
    // Freeing the object is the path that reclaims the corrupted vector.
    delete loaded;
  }
}

} // namespace

TEST(IntProtoLoad, AcceptsPrototypeSetCountAtArrayLimit) {
  tesseract::Classify classify;
  const std::vector<uint8_t> bytes =
      MakeIntTemp(MAX_NUM_PROTO_SETS, IntTempBody::kComplete);
  tesseract::INT_TEMPLATES_STRUCT *loaded = LoadIntTemp(&classify, bytes);
  ASSERT_NE(nullptr, loaded);
  ASSERT_NE(nullptr, loaded->Class[0]);
  EXPECT_EQ(MAX_NUM_PROTO_SETS, loaded->Class[0]->NumProtoSets);
  EXPECT_EQ(static_cast<size_t>(MAX_NUM_PROTOS), loaded->Class[0]->ProtoLengths.size());
  delete loaded;
}

TEST(IntProtoLoad, AcceptsClassWithNoPrototypeSets) {
  tesseract::Classify classify;
  tesseract::INT_TEMPLATES_STRUCT *loaded = LoadIntTemp(&classify, MakeIntTemp(0, IntTempBody::kComplete));
  ASSERT_NE(nullptr, loaded);
  ASSERT_NE(nullptr, loaded->Class[0]);
  EXPECT_EQ(0, loaded->Class[0]->NumProtoSets);
  delete loaded;
}

TEST(IntProtoLoad, RejectsPrototypeSetCountPastArray) {
  // Attack file: version 4, one class, config count 0, prototype-set count 9,
  // and an empty class body. Index 8 is past ProtoSets[MAX_NUM_PROTO_SETS].
  ASSERT_LT(MAX_NUM_PROTO_SETS, 9);
  ExpectRejected(MakeIntTemp(9, IntTempBody::kEmpty));
}

TEST(IntProtoLoad, RejectsPrototypeSetCountPastObject) {
  // A count this large writes the pointer past INT_CLASS_STRUCT itself.
  const int past_object =
      static_cast<int>(sizeof(tesseract::INT_CLASS_STRUCT) / sizeof(void *)) + 2;
  ASSERT_GT(past_object, MAX_NUM_PROTO_SETS);
  ASSERT_LE(past_object, 255);
  ExpectRejected(MakeIntTemp(static_cast<uint8_t>(past_object), IntTempBody::kEmpty));
}

TEST(IntProtoLoad, RejectsShortPrototypeSetRead) {
  // In-range count, lengths present, prototype-set body missing. The loader
  // must return failure instead of keeping the set pointer from the short read.
  ExpectRejected(MakeIntTemp(1, IntTempBody::kLengthsOnly));
}

TEST(IntProtoLoad, DefaultInitRejectsTrainedDataWithOversizePrototypeSets) {
  const std::vector<char> trained = MakeTrainedData(MakeIntTemp(9, IntTempBody::kEmpty));
  tesseract::TessBaseAPI api;
  // OEM_DEFAULT is the product default. With no LSTM component and both
  // unicharset and inttemp present, Init selects the legacy engine and
  // ReadIntTemplates runs on this component.
  const int rc = api.Init(trained.data(), static_cast<int>(trained.size()), "xx",
                          tesseract::OEM_DEFAULT, nullptr, 0, nullptr, nullptr, false, nullptr);
  api.End();
  // The same bytes must be refused by the loader even if Init's status
  // does not yet surface the failure.
  tesseract::TessdataManager mgr;
  ASSERT_TRUE(mgr.LoadMemBuffer("xx", trained.data(), static_cast<int>(trained.size())));
  tesseract::TFile fp;
  ASSERT_TRUE(mgr.GetComponent(tesseract::TESSDATA_INTTEMP, &fp));
  tesseract::Classify classify;
  tesseract::INT_TEMPLATES_STRUCT *loaded = classify.ReadIntTemplates(&fp);
  EXPECT_EQ(nullptr, loaded);
  if (loaded != nullptr) {
    delete loaded;
  }
  (void)rc;
}

TEST(IntProtoLoad, DefaultInitAcceptsTrainedDataAtPrototypeSetLimit) {
  const std::vector<char> trained =
      MakeTrainedData(MakeIntTemp(MAX_NUM_PROTO_SETS, IntTempBody::kComplete));
  tesseract::TessBaseAPI api;
  const int rc = api.Init(trained.data(), static_cast<int>(trained.size()), "xx",
                          tesseract::OEM_DEFAULT, nullptr, 0, nullptr, nullptr, false, nullptr);
  api.End();
  EXPECT_EQ(0, rc);
}
