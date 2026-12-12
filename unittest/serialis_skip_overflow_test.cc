// Tests for the training-file reader cursor.
//
// These tests are expected to fail while TFile::Skip advances past the end of
// its buffer and TFile::FRead then copies from that cursor. They pass once a
// skip that would pass the end fails and leaves the cursor inside the buffer,
// and a read whose cursor is already past the end fails without copying.

#include "imagedata.h"
#include "rect.h"
#include "serialis.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace tesseract {
namespace {

void AppendBytes(std::vector<char> *out, const void *data, size_t n) {
  const char *bytes = static_cast<const char *>(data);
  out->insert(out->end(), bytes, bytes + n);
}

void AppendU32(std::vector<char> *out, uint32_t value) {
  AppendBytes(out, &value, sizeof(value));
}

void AppendU8(std::vector<char> *out, uint8_t value) {
  out->push_back(static_cast<char>(value));
}

uint32_t ReadU32(const std::vector<char> &bytes, size_t offset) {
  uint32_t value = 0;
  std::memcpy(&value, bytes.data() + offset, sizeof(value));
  return value;
}

// A length that fits in the 32-bit cursor and still lands past any fixture.
constexpr uint32_t kLengthPastEnd = 0x01000000u;

struct StackSlot {
  int32_t value;
  unsigned char canary[64];
};

StackSlot MakeSlot() {
  StackSlot slot;
  slot.value = 0x5a5a5a5a;
  std::memset(slot.canary, 0xa5, sizeof(slot.canary));
  return slot;
}

bool CanaryIntact(const StackSlot &slot) {
  for (unsigned char byte : slot.canary) {
    if (byte != 0xa5) {
      return false;
    }
  }
  return true;
}

// Run fn in a child. Return 0 when the child exits 0. Return the signal
// number (positive) when the child is killed, or the child's status when it
// exits with a failure code.
int RunIsolated(int (*fn)()) {
  pid_t pid = fork();
  if (pid < 0) {
    return -1;
  }
  if (pid == 0) {
    int code = fn();
    _exit(code);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) {
    return -1;
  }
  if (WIFSIGNALED(status)) {
    return WTERMSIG(status);
  }
  if (WIFEXITED(status)) {
    return WEXITSTATUS(status);
  }
  return -1;
}

std::vector<char> SerializePage(const std::string &image) {
  ImageData *page = ImageData::Build("n", 0, "eng", image.data(),
                                     static_cast<int>(image.size()), "hi", nullptr);
  std::vector<char> bytes;
  TFile writer;
  writer.OpenWrite(&bytes);
  EXPECT_TRUE(page->Serialize(&writer));
  delete page;
  return bytes;
}

// Offsets of the length fields SkipDeSerialize walks, in file order.
struct PageFields {
  size_t filename_len;
  size_t image_len;
  size_t language_len;
  size_t transcription_len;
  size_t box_count;
  size_t box_text_len;
};

bool WalkPage(const std::vector<char> &bytes, PageFields *fields) {
  size_t offset = 0;
  auto take_string = [&](size_t *length_at) -> bool {
    if (offset + 4 > bytes.size()) {
      return false;
    }
    *length_at = offset;
    uint32_t length = ReadU32(bytes, offset);
    offset += 4 + length;
    return offset <= bytes.size();
  };
  if (!take_string(&fields->filename_len)) {
    return false;
  }
  if (offset + 4 > bytes.size()) {
    return false;
  }
  offset += 4;  // page number
  if (!take_string(&fields->image_len)) {
    return false;
  }
  if (!take_string(&fields->language_len)) {
    return false;
  }
  if (!take_string(&fields->transcription_len)) {
    return false;
  }
  if (offset + 4 > bytes.size()) {
    return false;
  }
  fields->box_count = offset;
  uint32_t boxes = ReadU32(bytes, offset);
  offset += 4;
  // Build() writes no boxes, so the serialized count is zero and there is
  // no per-box payload to step over.
  if (boxes != 0 || offset + 4 > bytes.size()) {
    return false;
  }
  uint32_t texts = ReadU32(bytes, offset);
  offset += 4;
  if (texts != 1) {
    return false;
  }
  return take_string(&fields->box_text_len);
}

// Keep a valid prefix and replace one length so the cursor would move past
// the truncated page.
std::vector<char> PageWithPoisonedLength(size_t length_offset, uint32_t poisoned) {
  std::vector<char> page = SerializePage(std::string(200, 'x'));
  PageFields fields;
  EXPECT_TRUE(WalkPage(page, &fields));
  std::vector<char> poisoned_page(page.begin(), page.begin() + length_offset + 4);
  std::memcpy(poisoned_page.data() + length_offset, &poisoned, sizeof(poisoned));
  return poisoned_page;
}

std::string WriteBytes(const std::vector<char> &bytes) {
  char path[] = "/tmp/tess-skip-XXXXXX";
  int fd = mkstemp(path);
  EXPECT_GE(fd, 0);
  FILE *fp = fdopen(fd, "wb");
  EXPECT_EQ(fwrite(bytes.data(), 1, bytes.size(), fp), bytes.size());
  fclose(fp);
  return path;
}

std::vector<char> DocumentWithSecondPage(const std::vector<char> &second_page) {
  std::vector<char> first = SerializePage(std::string(200, 'x'));
  std::vector<char> document;
  AppendU32(&document, 2);
  AppendU8(&document, 1);
  document.insert(document.end(), first.begin(), first.end());
  AppendU8(&document, 1);
  document.insert(document.end(), second_page.begin(), second_page.end());
  return document;
}

// Child status for a loader call: 0 rejected, 1 accepted, signal on crash.
int LoadStatus(const char *path, int64_t max_memory) {
  DocumentData document(path);
  bool loaded = document.LoadDocument(path, 0, max_memory, nullptr);
  return loaded ? 1 : 0;
}

struct LoadArgs {
  std::string path;
  int64_t max_memory;
};

LoadArgs *g_load_args = nullptr;

int LoadDocumentChild() {
  return LoadStatus(g_load_args->path.c_str(), g_load_args->max_memory);
}

}  // namespace

TEST(SerialisSkipOverflow, InBoundsSkipPreservesFollowingField) {
  std::vector<char> bytes;
  AppendU32(&bytes, 4);
  const char payload[] = {'a', 'b', 'c', 'd'};
  AppendBytes(&bytes, payload, sizeof(payload));
  AppendU32(&bytes, 0x12345678u);

  TFile file;
  ASSERT_TRUE(file.Open(bytes.data(), bytes.size()));
  EXPECT_TRUE(file.DeSerializeSkip());
  uint32_t following = 0;
  EXPECT_TRUE(file.DeSerialize(&following));
  EXPECT_EQ(following, 0x12345678u);
}

TEST(SerialisSkipOverflow, OversizeStringSkipIsRejected) {
  std::vector<char> bytes;
  AppendU32(&bytes, kLengthPastEnd);
  TFile file;
  ASSERT_TRUE(file.Open(bytes.data(), bytes.size()));
  EXPECT_FALSE(file.DeSerializeSkip());

  std::vector<char> wrapping;
  AppendU32(&wrapping, 0xffffffffu);
  TFile wrapped;
  ASSERT_TRUE(wrapped.Open(wrapping.data(), wrapping.size()));
  EXPECT_FALSE(wrapped.DeSerializeSkip());
}

TEST(SerialisSkipOverflow, OversizeCountedSkipIsRejected) {
  std::vector<char> bytes;
  // One element already runs past a buffer that holds only the count.
  AppendU32(&bytes, 1);
  TFile file;
  ASSERT_TRUE(file.Open(bytes.data(), bytes.size()));
  EXPECT_FALSE(file.DeSerializeSkip(sizeof(TBOX)));

  std::vector<char> many;
  AppendU32(&many, kLengthPastEnd);
  TFile large;
  ASSERT_TRUE(large.Open(many.data(), many.size()));
  EXPECT_FALSE(large.DeSerializeSkip(sizeof(TBOX)));
}

int ReadAfterSkipChild() {
  std::vector<char> bytes;
  AppendU32(&bytes, kLengthPastEnd);
  TFile file;
  if (!file.Open(bytes.data(), bytes.size())) {
    return 1;
  }
  if (file.DeSerializeSkip()) {
    return 1;
  }
  StackSlot slot = MakeSlot();
  bool read = file.DeSerialize(&slot.value);
  if (!CanaryIntact(slot) || read) {
    return 1;
  }
  // Same sequence with a short overrun. The read must not succeed by copying
  // bytes that sit just past the buffer.
  std::vector<char> short_bytes;
  AppendU32(&short_bytes, 64);
  TFile short_file;
  if (!short_file.Open(short_bytes.data(), short_bytes.size())) {
    return 1;
  }
  if (short_file.DeSerializeSkip()) {
    return 1;
  }
  StackSlot short_slot = MakeSlot();
  bool short_read = short_file.FRead(&short_slot.value, sizeof(short_slot.value), 1) == 1;
  if (!CanaryIntact(short_slot) || short_read) {
    return 1;
  }
  return 0;
}

TEST(SerialisSkipOverflow, ReadAfterOversizeSkipCopiesNothing) {
  int status = RunIsolated(ReadAfterSkipChild);
  if (status > 1) {
    FAIL() << "read after skip died with signal " << status;
  }
  EXPECT_EQ(status, 0);
}

int SkipPageChild(const std::vector<char> &page) {
  TFile file;
  if (!file.Open(page.data(), page.size())) {
    return 1;
  }
  if (ImageData::SkipDeSerialize(&file)) {
    return 1;
  }
  StackSlot slot = MakeSlot();
  bool extra = file.DeSerialize(&slot.value);
  if (!CanaryIntact(slot) || extra) {
    return 1;
  }
  return 0;
}

std::vector<char> g_page;

int SkipPageThunk() {
  return SkipPageChild(g_page);
}

void ExpectPageRejected(const std::vector<char> &page) {
  g_page = page;
  int status = RunIsolated(SkipPageThunk);
  if (status > 1) {
    FAIL() << "SkipDeSerialize died with signal " << status;
  }
  EXPECT_EQ(status, 0);
}

TEST(SerialisSkipOverflow, SkipDeSerializeRejectsEveryOversizeField) {
  std::vector<char> sample = SerializePage(std::string(200, 'x'));
  PageFields fields;
  ASSERT_TRUE(WalkPage(sample, &fields));

  ExpectPageRejected(PageWithPoisonedLength(fields.filename_len, kLengthPastEnd));
  ExpectPageRejected(PageWithPoisonedLength(fields.image_len, kLengthPastEnd));
  ExpectPageRejected(PageWithPoisonedLength(fields.language_len, kLengthPastEnd));
  ExpectPageRejected(PageWithPoisonedLength(fields.transcription_len, kLengthPastEnd));
  ExpectPageRejected(PageWithPoisonedLength(fields.box_count, 1));
  ExpectPageRejected(PageWithPoisonedLength(fields.box_text_len, kLengthPastEnd));
}

TEST(SerialisSkipOverflow, ValidDocumentLoadsWithinBudget) {
  std::vector<char> page = SerializePage(std::string(200, 'x'));
  std::vector<char> document;
  AppendU32(&document, 1);
  AppendU8(&document, 1);
  document.insert(document.end(), page.begin(), page.end());
  std::string path = WriteBytes(document);
  DocumentData loaded(path);
  EXPECT_TRUE(loaded.LoadDocument(path.c_str(), 0, 1000000, nullptr));
  EXPECT_EQ(loaded.PagesSize(), 1u);
  unlink(path.c_str());
}

TEST(SerialisSkipOverflow, BudgetSkipOfTruncatedPageIsRejected) {
  std::vector<char> second;
  AppendU32(&second, kLengthPastEnd);
  std::string path = WriteBytes(DocumentWithSecondPage(second));
  // The first page's image is 200 bytes, so a positive budget below that
  // forces ReCachePages to skip the second page. lstmtraining and lstmeval
  // pass a positive budget (max_image_MB, divided across the file list).
  g_load_args = new LoadArgs();
  g_load_args->path = path;
  g_load_args->max_memory = 50;
  int status = RunIsolated(LoadDocumentChild);
  delete g_load_args;
  g_load_args = nullptr;
  if (status > 1) {
    FAIL() << "LoadDocument died with signal " << status;
  }
  EXPECT_EQ(status, 0);
  unlink(path.c_str());
}

}  // namespace tesseract
