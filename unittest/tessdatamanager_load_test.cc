// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Spec for traineddata offset checks in TessdataManager::LoadMemBuffer.
// A component size taken from the offset table must be rejected before any
// buffer is resized when the offsets are not increasing or the implied
// component is larger than the bytes that remain in the file. Rejection
// returns false, leaves the manager unloaded, and does not throw.

#include "tessdatamanager.h"

#include <tesseract/baseapi.h>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <vector>

#ifndef _WIN32
#  include <sys/wait.h>
#  include <unistd.h>
#endif

namespace {

std::atomic<bool> g_count_alloc{false};
std::atomic<std::size_t> g_max_alloc{0};

struct CountAllocations {
  CountAllocations() {
    g_max_alloc.store(0);
    g_count_alloc.store(true);
  }
  ~CountAllocations() {
    g_count_alloc.store(false);
  }
  std::size_t max() const {
    return g_max_alloc.load();
  }
};

void NoteAlloc(std::size_t n) {
  if (!g_count_alloc.load(std::memory_order_relaxed)) {
    return;
  }
  std::size_t prev = g_max_alloc.load(std::memory_order_relaxed);
  while (n > prev &&
         !g_max_alloc.compare_exchange_weak(prev, n, std::memory_order_relaxed)) {
  }
}

#ifdef __linux__
long VmPeakKb() {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.compare(0, 7, "VmPeak:") == 0) {
      return std::atol(line.c_str() + 7);
    }
  }
  return 0;
}
#endif

void AppendInt(std::vector<char> *out, uint64_t value, int nbytes, bool big_endian) {
  for (int i = 0; i < nbytes; ++i) {
    const int shift = big_endian ? (nbytes - 1 - i) * 8 : i * 8;
    out->push_back(static_cast<char>((value >> shift) & 0xff));
  }
}

// Proprietary traineddata header: uint32 count, then count int64 offsets, then payload.
std::vector<char> MakeTrainedData(const std::vector<int64_t> &offsets, const std::string &payload,
                                  bool big_endian) {
  std::vector<char> buf;
  AppendInt(&buf, static_cast<uint32_t>(offsets.size()), 4, big_endian);
  for (int64_t offset : offsets) {
    AppendInt(&buf, static_cast<uint64_t>(offset), 8, big_endian);
  }
  buf.insert(buf.end(), payload.begin(), payload.end());
  return buf;
}

std::vector<char> MinimalGood(bool big_endian) {
  // One component, "OK", placed immediately after the 12-byte header.
  return MakeTrainedData({12}, "OK", big_endian);
}

std::vector<char> TwoComponents(bool big_endian) {
  // Header is 4 + 16 bytes. Components are "AA" then "BBB".
  return MakeTrainedData({20, 22}, "AABBB", big_endian);
}

std::vector<char> DecreasingOffsets(bool big_endian) {
  // Both offsets sit inside a normal header, but the table is not increasing.
  return MakeTrainedData({30, 20}, "", big_endian);
}

std::vector<char> HugeComponent(bool big_endian) {
  const int64_t start = 20;
  const int64_t end = start + std::numeric_limits<int64_t>::max() / 4;
  return MakeTrainedData({start, end}, "", big_endian);
}

std::vector<char> ComponentLargerThanFile(bool big_endian, int64_t claimed) {
  // The implied component is `claimed` bytes, while the buffer is only the header.
  const int64_t start = 20;
  return MakeTrainedData({start, start + claimed}, "", big_endian);
}

std::vector<char> OffsetPastEnd(bool big_endian) {
  // No following offset, so the size is file_size - offset and is negative.
  return MakeTrainedData({100000}, "", big_endian);
}

void ExpectRejected(const std::vector<char> &buf) {
  tesseract::TessdataManager mgr;
  bool loaded = true;
  {
    CountAllocations counted;
    ASSERT_NO_THROW(loaded = mgr.LoadMemBuffer("crafted", buf.data(), static_cast<int>(buf.size())));
    EXPECT_LT(counted.max(), static_cast<std::size_t>(8 * 1024 * 1024));
  }
  EXPECT_FALSE(loaded);
  EXPECT_FALSE(mgr.is_loaded());
  EXPECT_FALSE(mgr.IsComponentAvailable(tesseract::TESSDATA_LANG_CONFIG));
  EXPECT_FALSE(mgr.IsComponentAvailable(tesseract::TESSDATA_UNICHARSET));
}

std::string MakeTempDir() {
  static std::atomic<int> seq{0};
  const auto dir = std::filesystem::temp_directory_path() /
                   ("tessdata-load-" + std::to_string(seq.fetch_add(1)) + "-" +
                    std::to_string(std::rand()));
  std::filesystem::create_directory(dir);
  return dir.string();
}

std::string WriteTempFile(const std::string &dir, const std::string &name,
                          const std::vector<char> &buf) {
  const std::string path = dir + "/" + name;
  std::ofstream out(path, std::ios::binary);
  EXPECT_TRUE(out.good());
  out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
  EXPECT_TRUE(out.good());
  return path;
}

} // namespace

void *operator new(std::size_t n) {
  NoteAlloc(n);
  if (void *p = std::malloc(n)) {
    return p;
  }
  throw std::bad_alloc();
}

void *operator new[](std::size_t n) {
  return ::operator new(n);
}

void operator delete(void *p) noexcept {
  std::free(p);
}

void operator delete[](void *p) noexcept {
  std::free(p);
}

void operator delete(void *p, std::size_t) noexcept {
  std::free(p);
}

void operator delete[](void *p, std::size_t) noexcept {
  std::free(p);
}

TEST(TessdataManagerLoad, AcceptsMinimalWellFormedBuffer) {
  const std::vector<char> buf = MinimalGood(false);
  tesseract::TessdataManager mgr;
  ASSERT_TRUE(mgr.LoadMemBuffer("ok", buf.data(), static_cast<int>(buf.size())));
  EXPECT_TRUE(mgr.is_loaded());
  EXPECT_TRUE(mgr.IsComponentAvailable(tesseract::TESSDATA_LANG_CONFIG));
  tesseract::TFile fp;
  ASSERT_TRUE(mgr.GetComponent(tesseract::TESSDATA_LANG_CONFIG, &fp));
  char got[2] = {};
  ASSERT_EQ(2u, fp.FRead(got, 1, 2));
  EXPECT_EQ('O', got[0]);
  EXPECT_EQ('K', got[1]);
}

TEST(TessdataManagerLoad, AcceptsTwoIncreasingComponents) {
  const std::vector<char> buf = TwoComponents(false);
  tesseract::TessdataManager mgr;
  ASSERT_TRUE(mgr.LoadMemBuffer("ok", buf.data(), static_cast<int>(buf.size())));
  EXPECT_TRUE(mgr.IsComponentAvailable(tesseract::TESSDATA_LANG_CONFIG));
  EXPECT_TRUE(mgr.IsComponentAvailable(tesseract::TESSDATA_UNICHARSET));
  tesseract::TFile fp;
  ASSERT_TRUE(mgr.GetComponent(tesseract::TESSDATA_UNICHARSET, &fp));
  char got[3] = {};
  ASSERT_EQ(3u, fp.FRead(got, 1, 3));
  EXPECT_EQ('B', got[0]);
  EXPECT_EQ('B', got[1]);
  EXPECT_EQ('B', got[2]);
}

TEST(TessdataManagerLoad, AcceptsBigEndianWellFormedBuffer) {
  const std::vector<char> buf = MinimalGood(true);
  tesseract::TessdataManager mgr;
  ASSERT_TRUE(mgr.LoadMemBuffer("ok-be", buf.data(), static_cast<int>(buf.size())));
  EXPECT_TRUE(mgr.swap());
  tesseract::TFile fp;
  ASSERT_TRUE(mgr.GetComponent(tesseract::TESSDATA_LANG_CONFIG, &fp));
  char got[2] = {};
  ASSERT_EQ(2u, fp.FRead(got, 1, 2));
  EXPECT_EQ('O', got[0]);
  EXPECT_EQ('K', got[1]);
}

TEST(TessdataManagerLoad, RejectsDecreasingOffsetsBeforeResize) {
  ExpectRejected(DecreasingOffsets(false));
}

TEST(TessdataManagerLoad, RejectsSwappedDecreasingOffsetsBeforeResize) {
  ExpectRejected(DecreasingOffsets(true));
}

TEST(TessdataManagerLoad, RejectsHugeComponentBeforeResize) {
  ExpectRejected(HugeComponent(false));
}

TEST(TessdataManagerLoad, RejectsComponentLargerThanFileBeforeResize) {
  const std::vector<char> buf = ComponentLargerThanFile(false, 8 * 1024 * 1024);
#ifdef __linux__
  const long before = VmPeakKb();
#endif
  ExpectRejected(buf);
#ifdef __linux__
  const long after = VmPeakKb();
  // An 8MiB resize zeros the new buffer and raises the peak even if it is freed.
  EXPECT_LT(after - before, 1024);
#endif
}

TEST(TessdataManagerLoad, RejectsOffsetPastEndBeforeResize) {
  ExpectRejected(OffsetPastEnd(false));
}

TEST(TessdataManagerLoad, InitFileRejectsDecreasingOffsets) {
  const std::string dir = MakeTempDir();
  const std::string path = WriteTempFile(dir, "evil.traineddata", DecreasingOffsets(false));
  tesseract::TessdataManager mgr;
  bool loaded = true;
  ASSERT_NO_THROW(loaded = mgr.Init(path.c_str()));
  EXPECT_FALSE(loaded);
  EXPECT_FALSE(mgr.is_loaded());
  EXPECT_FALSE(mgr.IsComponentAvailable(tesseract::TESSDATA_LANG_CONFIG));
  std::filesystem::remove_all(dir);
}

TEST(TessdataManagerLoad, InitFileRejectsComponentLargerThanFile) {
  const std::string dir = MakeTempDir();
  // Larger than the in-memory case so the peak still grows if that case already ran.
  const int64_t claimed = 16 * 1024 * 1024;
  const std::vector<char> buf = ComponentLargerThanFile(false, claimed);
  const std::string path = WriteTempFile(dir, "evil.traineddata", buf);
#ifdef __linux__
  const long before = VmPeakKb();
#endif
  tesseract::TessdataManager mgr;
  bool loaded = true;
  ASSERT_NO_THROW(loaded = mgr.Init(path.c_str()));
  EXPECT_FALSE(loaded);
  EXPECT_FALSE(mgr.is_loaded());
  EXPECT_FALSE(mgr.IsComponentAvailable(tesseract::TESSDATA_LANG_CONFIG));
#ifdef __linux__
  EXPECT_LT(VmPeakKb() - before, 1024);
#endif
  std::filesystem::remove_all(dir);
}

TEST(TessdataManagerLoad, InitFileAcceptsWellFormedBuffer) {
  const std::string dir = MakeTempDir();
  const std::string path = WriteTempFile(dir, "ok.traineddata", TwoComponents(false));
  tesseract::TessdataManager mgr;
  ASSERT_TRUE(mgr.Init(path.c_str()));
  EXPECT_TRUE(mgr.IsComponentAvailable(tesseract::TESSDATA_LANG_CONFIG));
  EXPECT_TRUE(mgr.IsComponentAvailable(tesseract::TESSDATA_UNICHARSET));
  std::filesystem::remove_all(dir);
}

TEST(TessdataManagerLoad, PublicInitRejectsDecreasingOffsets) {
  const std::vector<char> buf = DecreasingOffsets(false);
  tesseract::TessBaseAPI api;
  int rc = 0;
  ASSERT_NO_THROW(rc = api.Init(buf.data(), static_cast<int>(buf.size()), "zzzdos",
                                tesseract::OEM_TESSERACT_ONLY, nullptr, 0, nullptr, nullptr, true,
                                nullptr));
  EXPECT_NE(rc, 0);
}

#ifndef _WIN32
TEST(TessdataManagerLoad, CliRejectsDecreasingOffsetsWithoutAbort) {
#  ifndef TESSBIN_DIR
#    define TESSBIN_DIR "."
#  endif
  const std::string bin = std::string(TESSBIN_DIR) + "/tesseract";
  const std::string dir = MakeTempDir();
  const std::string trained = WriteTempFile(dir, "evil.traineddata", DecreasingOffsets(false));

  int fds[2];
  ASSERT_EQ(0, pipe(fds));
  const pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    dup2(fds[1], STDERR_FILENO);
    close(fds[0]);
    close(fds[1]);
    if (chdir(dir.c_str()) != 0) {
      _exit(127);
    }
    execl(bin.c_str(), "tesseract", "missing-page.png", "outbase", "--tessdata-dir", dir.c_str(),
          "-l", "evil", static_cast<char *>(nullptr));
    _exit(127);
  }
  close(fds[1]);
  std::string err;
  char tmp[512];
  ssize_t n = 0;
  while ((n = read(fds[0], tmp, sizeof(tmp))) > 0) {
    err.append(tmp, static_cast<std::size_t>(n));
  }
  close(fds[0]);
  int status = 0;
  ASSERT_EQ(pid, waitpid(pid, &status, 0));
  EXPECT_TRUE(WIFEXITED(status)) << err;
  EXPECT_EQ(1, WIFEXITED(status) ? WEXITSTATUS(status) : -1) << err;
  EXPECT_EQ(std::string::npos, err.find("exception:")) << err;

  // The loader must not create or leave any file besides the one the caller wrote.
  EXPECT_NE(access(trained.c_str(), F_OK), -1);
  EXPECT_NE(access((dir + "/outbase.txt").c_str(), F_OK), 0);
  std::filesystem::remove_all(dir);
}
#endif
