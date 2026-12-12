// Tests for the integer-template loader. They describe the behavior required
// after the class-count and pruner-count bounds checks exist, and after a
// short read aborts the load. On the current loader they fail.

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "classify.h"
#include "intproto.h"
#include "serialis.h"
#include "tessdatamanager.h"
#include "gtest/gtest.h"

namespace tesseract {
namespace {

// Version 4 and newer store a negative version id so the class count can
// follow it. See WriteIntTemplates / ReadIntTemplates.
static const int32_t kVersion4Stored = -4;
static const int32_t kVersion1Stored = -1;

static_assert(static_cast<int>(MAX_NUM_CLASSES) == 32767,
              "class pointer table length");
static_assert(MAX_NUM_CLASS_PRUNERS ==
                  (MAX_NUM_CLASSES + CLASSES_PER_CP - 1) / CLASSES_PER_CP,
              "pruner pointer table length");
static_assert(offsetof(INT_TEMPLATES_STRUCT, ClassPruners) ==
                  offsetof(INT_TEMPLATES_STRUCT, Class) +
                      sizeof(INT_CLASS_STRUCT *) * MAX_NUM_CLASSES,
              "class index MAX_NUM_CLASSES aliases ClassPruners[0]");

class ByteBuf {
public:
  template <typename T>
  void Append(T value) {
    static_assert(std::is_trivially_copyable<T>::value, "pod only");
    const auto *raw = reinterpret_cast<const uint8_t *>(&value);
    bytes_.insert(bytes_.end(), raw, raw + sizeof(T));
  }

  void AppendBytes(size_t count, uint8_t value) {
    bytes_.insert(bytes_.end(), count, value);
  }

  const std::vector<uint8_t> &bytes() const {
    return bytes_;
  }

private:
  std::vector<uint8_t> bytes_;
};

// inttemp header. A negative stored version is followed by an explicit
// class count. A non-negative stored version is itself the class count.
void AppendHeader(ByteBuf *buf, int32_t stored_version, uint32_t num_pruners,
                  uint32_t num_classes, uint32_t unicharset_size) {
  buf->Append(unicharset_size);
  buf->Append(stored_version);
  buf->Append(num_pruners);
  if (stored_version < 0) {
    buf->Append(num_classes);
  }
}

// One version-4 class with no protos and no configs.
void AppendEmptyClassV4(ByteBuf *buf) {
  buf->Append(static_cast<uint16_t>(0)); // NumProtos
  buf->Append(static_cast<uint8_t>(0));  // NumProtoSets
  buf->Append(static_cast<uint8_t>(0));  // NumConfigs
  buf->Append(static_cast<int32_t>(-1)); // font_set_id
}

// Empty fontinfo table and empty fontset table, as read for version >= 4.
void AppendEmptyFontTablesV4(ByteBuf *buf) {
  buf->Append(static_cast<int32_t>(0)); // fontinfo reserved
  buf->Append(static_cast<int32_t>(0)); // fontinfo size
  buf->Append(static_cast<int32_t>(0)); // fontset reserved
  buf->Append(static_cast<int32_t>(0)); // fontset size
}

// kNumBuckets words, matching the pruner read in ReadIntTemplates.
size_t PrunerPayloadBytes() {
  const unsigned buckets =
      NUM_CP_BUCKETS * NUM_CP_BUCKETS * NUM_CP_BUCKETS * WERDS_PER_CP_VECTOR;
  return static_cast<size_t>(buckets) * sizeof(uint32_t);
}

INT_TEMPLATES_STRUCT *LoadInttemp(Classify *classify, const ByteBuf &buf) {
  TFile fp;
  fp.Open(reinterpret_cast<const char *>(buf.bytes().data()), buf.bytes().size());
  return classify->ReadIntTemplates(&fp);
}

// Drop a template only when doing so stays inside the pointer tables.
// The destructor walks NumClasses and NumClassPruners with no upper bound.
void ReleaseIfInRange(INT_TEMPLATES_STRUCT *templates) {
  if (templates == nullptr) {
    return;
  }
  if (templates->NumClasses > MAX_NUM_CLASSES ||
      templates->NumClassPruners > MAX_NUM_CLASS_PRUNERS) {
    return;
  }
  delete templates;
}

ByteBuf Version4WithClasses(uint32_t num_classes, uint32_t complete_classes,
                            bool font_tables) {
  ByteBuf buf;
  AppendHeader(&buf, kVersion4Stored, 0, num_classes, 0);
  for (uint32_t i = 0; i < complete_classes; ++i) {
    AppendEmptyClassV4(&buf);
  }
  if (font_tables) {
    AppendEmptyFontTablesV4(&buf);
  }
  return buf;
}

// The loader must refuse the buffer. A returned template is a failure, and
// so is a class pointer stored in the pruner table that follows Class[].
void ExpectRejected(const ByteBuf &buf) {
  Classify classify;
  INT_TEMPLATES_STRUCT *templates = LoadInttemp(&classify, buf);
  if (templates == nullptr) {
    return;
  }
  ADD_FAILURE() << "ReadIntTemplates accepted NumClasses=" << templates->NumClasses
                << " NumClassPruners=" << templates->NumClassPruners;
  if (templates->NumClassPruners == 0 && templates->NumClasses > MAX_NUM_CLASSES) {
    EXPECT_EQ(nullptr, templates->ClassPruners[0])
        << "class index " << MAX_NUM_CLASSES
        << " wrote through Class[] into ClassPruners[0]";
  }
  ReleaseIfInRange(templates);
}

// Same contract, but the child exits 0 only when the load is refused.
// A signal (heap smash) or a returned template fails the test.
void ExpectRejectedInChild(const ByteBuf &buf) {
  EXPECT_EXIT(
      {
        Classify classify;
        INT_TEMPLATES_STRUCT *templates = LoadInttemp(&classify, buf);
        _exit(templates == nullptr ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), ".*");
}

TEST(InttempLoadTest, LoadsCompleteVersion4Template) {
  ByteBuf buf = Version4WithClasses(1, 1, true);
  Classify classify;
  INT_TEMPLATES_STRUCT *templates = LoadInttemp(&classify, buf);
  ASSERT_NE(nullptr, templates);
  EXPECT_EQ(1u, templates->NumClasses);
  EXPECT_EQ(0u, templates->NumClassPruners);
  EXPECT_NE(nullptr, templates->Class[0]);
  delete templates;
}

TEST(InttempLoadTest, LoadsClassCountEqualToTableLength) {
  ByteBuf buf = Version4WithClasses(MAX_NUM_CLASSES, MAX_NUM_CLASSES, true);
  Classify classify;
  INT_TEMPLATES_STRUCT *templates = LoadInttemp(&classify, buf);
  ASSERT_NE(nullptr, templates);
  EXPECT_EQ(static_cast<unsigned>(MAX_NUM_CLASSES), templates->NumClasses);
  EXPECT_NE(nullptr, templates->Class[0]);
  EXPECT_NE(nullptr, templates->Class[MAX_NUM_CLASSES - 1]);
  delete templates;
}

TEST(InttempLoadTest, RejectsClassCountAboveTableWithCompleteBodies) {
  // Every class body is present, so a short-read abort cannot hide this.
  const uint32_t count = static_cast<uint32_t>(MAX_NUM_CLASSES) + 1;
  ExpectRejected(Version4WithClasses(count, count, true));
}

TEST(InttempLoadTest, RejectsClassCountAboveTableWhenLaterReadsFail) {
  // One small class body, then EOF. The loader must not keep assigning
  // class pointers for the unread classes.
  const uint32_t count = static_cast<uint32_t>(MAX_NUM_CLASSES) + 1;
  ExpectRejected(Version4WithClasses(count, 1, false));
}

TEST(InttempLoadTest, RejectsClassCountThatPassesThePrunerTable) {
  // Index MAX_NUM_CLASSES + MAX_NUM_CLASS_PRUNERS is past the object.
  const uint32_t count = static_cast<uint32_t>(MAX_NUM_CLASSES) +
                         static_cast<uint32_t>(MAX_NUM_CLASS_PRUNERS) + 1;
  ExpectRejectedInChild(Version4WithClasses(count, count, true));
}

TEST(InttempLoadTest, RejectsClassCountStoredAsPositiveVersion) {
  // A non-negative version id is the class count. 32768 is past the table
  // and is also >= 4, so the version-4 class body is what the loop reads.
  ByteBuf buf;
  AppendHeader(&buf, static_cast<int32_t>(MAX_NUM_CLASSES) + 1, 0, 0, 0);
  const uint32_t count = static_cast<uint32_t>(MAX_NUM_CLASSES) + 1;
  for (uint32_t i = 0; i < count; ++i) {
    AppendEmptyClassV4(&buf);
  }
  AppendEmptyFontTablesV4(&buf);
  ExpectRejected(buf);
}

TEST(InttempLoadTest, AbortsWhenClassBodyIsShort) {
  // In-range count, but the second class is missing. Continuing stores it.
  ExpectRejected(Version4WithClasses(2, 1, false));
}

TEST(InttempLoadTest, AbortsWhenClassPrunerBodyIsShort) {
  ByteBuf buf;
  AppendHeader(&buf, kVersion4Stored, 1, 0, 0);
  // No pruner payload and no classes.
  ExpectRejected(buf);
}

TEST(InttempLoadTest, RejectsClassPrunerCountAboveTable) {
  const uint32_t pruners = static_cast<uint32_t>(MAX_NUM_CLASS_PRUNERS) + 1;
  ByteBuf buf;
  AppendHeader(&buf, kVersion4Stored, pruners, 0, 0);
  buf.AppendBytes(PrunerPayloadBytes() * pruners, 0);
  AppendEmptyFontTablesV4(&buf);
  ExpectRejectedInChild(buf);
}

TEST(InttempLoadTest, RejectsLegacyClassCountAboveTable) {
  // Version 1 reads NumClasses ids into a table of MAX_NUM_CLASSES.
  ByteBuf buf;
  AppendHeader(&buf, kVersion1Stored, 0,
               static_cast<uint32_t>(MAX_NUM_CLASSES) + 1, 0);
  for (int i = 0; i < MAX_NUM_CLASSES + 1; ++i) {
    buf.Append(static_cast<int32_t>(i));
  }
  ExpectRejectedInChild(buf);
}

TEST(InttempLoadTest, RejectsLegacyClassIdPastPrunerTable) {
  // Version 1 sizes the rebuilt pruner table from the largest class id.
  // Class id MAX_NUM_CLASSES is one past the last legal id and selects
  // pruner index MAX_NUM_CLASS_PRUNERS.
  ByteBuf past;
  AppendHeader(&past, kVersion1Stored, 0, 1, 0);
  past.Append(static_cast<int32_t>(MAX_NUM_CLASSES + 1));
  ExpectRejectedInChild(past);
}

TEST(InttempLoadTest, TraineddataComponentReachesReadIntTemplates) {
  const uint32_t count = static_cast<uint32_t>(MAX_NUM_CLASSES) + 1;
  ByteBuf inttemp = Version4WithClasses(count, count, true);

  TessdataManager writer;
  writer.OverwriteEntry(TESSDATA_INTTEMP,
                        reinterpret_cast<const char *>(inttemp.bytes().data()),
                        static_cast<int>(inttemp.bytes().size()));
  std::vector<char> traineddata;
  writer.Serialize(&traineddata);

  TessdataManager reader;
  ASSERT_TRUE(reader.LoadMemBuffer("evil.traineddata", traineddata.data(),
                                   static_cast<int>(traineddata.size())));
  TFile fp;
  ASSERT_TRUE(reader.GetComponent(TESSDATA_INTTEMP, &fp));

  Classify classify;
  INT_TEMPLATES_STRUCT *templates = classify.ReadIntTemplates(&fp);
  if (templates == nullptr) {
    return;
  }
  ADD_FAILURE() << "traineddata inttemp was accepted with NumClasses="
                << templates->NumClasses;
  if (templates->NumClassPruners == 0) {
    EXPECT_EQ(nullptr, templates->ClassPruners[0])
        << "class index " << MAX_NUM_CLASSES
        << " wrote through Class[] into ClassPruners[0]";
  }
  ReleaseIfInRange(templates);
}

} // namespace
} // namespace tesseract
