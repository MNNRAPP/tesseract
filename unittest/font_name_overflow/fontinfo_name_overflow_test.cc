// Spec tests for the font-table name-length wrap.
// They fail while a uint32 name length of 0xffffffff is allocated with
// size+1 (which wraps to 0) and the original length is still copied.
// A fix must reject that length before any copy, leave FontInfo::name null,
// and still accept a short name. Build and run with AddressSanitizer; the
// commands are in the pull request description.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "classify.h"
#include "fontinfo.h"
#include "intproto.h"
#include "serialis.h"
#include "tessdatamanager.h"

namespace {

int g_failures = 0;

void Check(bool cond, const char *file, int line, const char *expr) {
  if (!cond) {
    std::fprintf(stderr, "CHECK failed %s:%d: %s\n", file, line, expr);
    std::fflush(stderr);
    ++g_failures;
  }
}

#define CHECK(cond) Check(static_cast<bool>(cond), __FILE__, __LINE__, #cond)

template <typename T>
void Append(std::vector<char> *out, T value) {
  const char *bytes = reinterpret_cast<const char *>(&value);
  out->insert(out->end(), bytes, bytes + sizeof(value));
}

void AppendBytes(std::vector<char> *out, const void *data, size_t size) {
  const char *bytes = static_cast<const char *>(data);
  out->insert(out->end(), bytes, bytes + size);
}

std::vector<char> Marker() {
  return std::vector<char>(256, '\xA5');
}

// Empty font-set table: reserved and size_used are both 0.
std::vector<char> EmptyFontSet() {
  std::vector<char> tail;
  Append<int32_t>(&tail, 0);
  Append<int32_t>(&tail, 0);
  return tail;
}

// Spacing pass for one font with no kerning. Version 5 reads this with the
// same vector header as the font table, so the count stays 1.
std::vector<char> SpacingForOneFont() {
  std::vector<char> tail;
  Append<int32_t>(&tail, 1); // reserved
  Append<int32_t>(&tail, 1); // size_used
  Append<int32_t>(&tail, 0); // vec_size
  return tail;
}

// Bytes after a wrapped name length. ReadIntTemplates keeps parsing if the
// length is rejected without being consumed, so this is a valid continuation
// plus a payload that must not be copied into the name allocation.
std::vector<char> TailAfterWrappedName(int version) {
  std::vector<char> tail;
  if (version >= 5) {
    std::vector<char> spacing = SpacingForOneFont();
    AppendBytes(&tail, spacing.data(), spacing.size());
  }
  std::vector<char> fontset = EmptyFontSet();
  AppendBytes(&tail, fontset.data(), fontset.size());
  std::vector<char> marker = Marker();
  AppendBytes(&tail, marker.data(), marker.size());
  return tail;
}

std::vector<char> WrappedNameRecord(int version) {
  std::vector<char> record;
  Append<uint32_t>(&record, 0xffffffffu);
  std::vector<char> tail = TailAfterWrappedName(version);
  AppendBytes(&record, tail.data(), tail.size());
  return record;
}

std::vector<char> ShortNameRecord() {
  std::vector<char> record;
  const char name[] = "Font";
  Append<uint32_t>(&record, 4);
  AppendBytes(&record, name, 4);
  Append<uint32_t>(&record, 0); // properties
  return record;
}

// inttemp with zero classes so parsing reaches the font table.
// stored_version is the on-disk value (negative); the reader negates it.
std::vector<char> IntTempHeader(int32_t stored_version) {
  static_assert(sizeof(unsigned) == 4, "inttemp class counts are 4-byte unsigned");
  std::vector<char> out;
  Append<uint32_t>(&out, 0);              // unicharset_size
  Append<int32_t>(&out, stored_version);  // version_id
  Append<uint32_t>(&out, 0);              // NumClassPruners
  Append<uint32_t>(&out, 0);              // NumClasses
  Append<int32_t>(&out, 1);               // font table reserved
  Append<int32_t>(&out, 1);               // font table size_used
  return out;
}

std::vector<char> IntTempWrapped(int version) {
  std::vector<char> out = IntTempHeader(-version);
  std::vector<char> record = WrappedNameRecord(version);
  AppendBytes(&out, record.data(), record.size());
  return out;
}

std::vector<char> IntTempShort(int version) {
  std::vector<char> out = IntTempHeader(-version);
  std::vector<char> record = ShortNameRecord();
  AppendBytes(&out, record.data(), record.size());
  if (version >= 5) {
    std::vector<char> spacing = SpacingForOneFont();
    AppendBytes(&out, spacing.data(), spacing.size());
  }
  std::vector<char> fontset = EmptyFontSet();
  AppendBytes(&out, fontset.data(), fontset.size());
  return out;
}

void ExpectWrappedNameRejected(tesseract::FontInfo *fi, bool ok) {
  CHECK(ok == false);
  CHECK(fi->name == nullptr);
}

void TestReadInfoRejectsWrappedLength() {
  std::vector<char> blob = WrappedNameRecord(4);
  tesseract::TFile fp;
  CHECK(fp.Open(blob.data(), blob.size()));
  tesseract::FontInfo fi;
  bool ok = tesseract::read_info(&fp, &fi);
  ExpectWrappedNameRejected(&fi, ok);
}

void TestDeSerializeRejectsWrappedLength() {
  std::vector<char> blob = WrappedNameRecord(4);
  tesseract::TFile fp;
  CHECK(fp.Open(blob.data(), blob.size()));
  tesseract::FontInfo fi;
  bool ok = fi.DeSerialize(&fp);
  ExpectWrappedNameRejected(&fi, ok);
}

void TestFontInfoTableRejectsWrappedLength() {
  std::vector<char> blob;
  Append<int32_t>(&blob, 1);
  std::vector<char> record = WrappedNameRecord(4);
  AppendBytes(&blob, record.data(), record.size());
  tesseract::TFile fp;
  CHECK(fp.Open(blob.data(), blob.size()));
  tesseract::FontInfoTable table;
  bool ok = table.DeSerialize(&fp);
  CHECK(ok == false);
  if (table.size() > 0) {
    CHECK(table[0].name == nullptr);
  }
}

void ExpectTemplatesRejectedName(tesseract::Classify *classify,
                                 tesseract::INT_TEMPLATES_STRUCT *templates) {
  CHECK(templates != nullptr);
  const tesseract::UnicityTable<tesseract::FontInfo> &fonts = classify->get_fontinfo_table();
  if (fonts.size() == 0) {
    CHECK(true);
  } else {
    CHECK(fonts.at(0).name == nullptr);
  }
  delete templates;
}

void TestReadIntTemplatesRejectsWrappedLength(int version) {
  std::vector<char> blob = IntTempWrapped(version);
  tesseract::TFile fp;
  CHECK(fp.Open(blob.data(), blob.size()));
  tesseract::Classify classify;
  tesseract::INT_TEMPLATES_STRUCT *templates = classify.ReadIntTemplates(&fp);
  ExpectTemplatesRejectedName(&classify, templates);
}

void TestTraineddataComponentRejectsWrappedLength() {
  std::vector<char> inttemp = IntTempWrapped(4);
  tesseract::TessdataManager writer;
  writer.OverwriteEntry(tesseract::TESSDATA_INTTEMP, inttemp.data(),
                        static_cast<int>(inttemp.size()));
  std::vector<char> trained;
  writer.Serialize(&trained);

  tesseract::TessdataManager reader;
  CHECK(reader.LoadMemBuffer("wrapped.traineddata", trained.data(),
                             static_cast<int>(trained.size())));
  tesseract::TFile fp;
  CHECK(reader.GetComponent(tesseract::TESSDATA_INTTEMP, &fp));
  tesseract::Classify classify;
  tesseract::INT_TEMPLATES_STRUCT *templates = classify.ReadIntTemplates(&fp);
  ExpectTemplatesRejectedName(&classify, templates);
}

void TestReadInfoAcceptsShortName() {
  std::vector<char> blob = ShortNameRecord();
  tesseract::TFile fp;
  CHECK(fp.Open(blob.data(), blob.size()));
  tesseract::FontInfo fi;
  CHECK(tesseract::read_info(&fp, &fi));
  CHECK(fi.name != nullptr);
  CHECK(std::strcmp(fi.name, "Font") == 0);
  CHECK(fi.properties == 0);
  delete[] fi.name;
  fi.name = nullptr;
}

void TestReadIntTemplatesAcceptsShortName(int version) {
  std::vector<char> blob = IntTempShort(version);
  tesseract::TFile fp;
  CHECK(fp.Open(blob.data(), blob.size()));
  tesseract::Classify classify;
  tesseract::INT_TEMPLATES_STRUCT *templates = classify.ReadIntTemplates(&fp);
  CHECK(templates != nullptr);
  const tesseract::UnicityTable<tesseract::FontInfo> &fonts = classify.get_fontinfo_table();
  CHECK(fonts.size() >= 1);
  if (fonts.size() >= 1 && fonts.at(0).name != nullptr) {
    CHECK(std::strcmp(fonts.at(0).name, "Font") == 0);
  } else if (fonts.size() >= 1) {
    CHECK(fonts.at(0).name != nullptr);
  }
  delete templates;
}

int RunIsolated(const char *name, void (*fn)()) {
  std::fprintf(stderr, "RUN %s\n", name);
  std::fflush(stderr);
  pid_t pid = fork();
  if (pid < 0) {
    std::perror("fork");
    return 1;
  }
  if (pid == 0) {
    g_failures = 0;
    fn();
    _exit(g_failures == 0 ? 0 : 1);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) {
    std::perror("waitpid");
    return 1;
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    return 0;
  }
  std::fprintf(stderr, "FAIL %s status=%d\n", name, status);
  return 1;
}

} // namespace

int main() {
  g_failures += RunIsolated("TestReadInfoAcceptsShortName", TestReadInfoAcceptsShortName);
  g_failures += RunIsolated("TestReadIntTemplatesAcceptsShortNameV4",
                            []() { TestReadIntTemplatesAcceptsShortName(4); });
  g_failures += RunIsolated("TestReadIntTemplatesAcceptsShortNameV5",
                            []() { TestReadIntTemplatesAcceptsShortName(5); });
  g_failures += RunIsolated("TestReadIntTemplatesRejectsWrappedLengthV4",
                            []() { TestReadIntTemplatesRejectsWrappedLength(4); });
  g_failures += RunIsolated("TestReadIntTemplatesRejectsWrappedLengthV5",
                            []() { TestReadIntTemplatesRejectsWrappedLength(5); });
  g_failures += RunIsolated("TestTraineddataComponentRejectsWrappedLength",
                            TestTraineddataComponentRejectsWrappedLength);
  g_failures += RunIsolated("TestReadInfoRejectsWrappedLength", TestReadInfoRejectsWrappedLength);
  g_failures +=
      RunIsolated("TestDeSerializeRejectsWrappedLength", TestDeSerializeRejectsWrappedLength);
  g_failures +=
      RunIsolated("TestFontInfoTableRejectsWrappedLength", TestFontInfoTableRejectsWrappedLength);

  if (g_failures != 0) {
    std::fprintf(stderr, "%d checks failed\n", g_failures);
    return 1;
  }
  std::printf("fontinfo_name_overflow_test passed\n");
  return 0;
}
