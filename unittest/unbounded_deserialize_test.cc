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

// Spec tests for bounded deserialization of strings and raw byte vectors.
//
// TFile::DeSerialize(std::string) and TFile::DeSerialize(std::vector<char>)
// take a 32-bit length from the stream and allocate that many bytes before
// checking that the component still contains them. These tests fail while
// that behavior remains. A fix must reject the length, without allocating it,
// when it exceeds the bytes still in the buffer or the same element cap
// already applied to other deserialized vectors (50000000 in serialis.h).
// Checking the whole buffer size, or the size from before the length prefix
// was consumed, is not enough: the length has to be bounded by the bytes that
// remain after the prefix is read, and the allocation has to happen only
// after that check.

#include "imagedata.h"
#include "lstmrecognizer.h"
#include "network.h"
#include "params.h"
#include "serialis.h"
#include "tessdatamanager.h"

#include <tesseract/baseapi.h>
#include <tesseract/publictypes.h>

#include "gtest/gtest.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

// Any request at or above this size during a rejected read is the bug.
constexpr size_t kTripThreshold = 1u << 20;
// Large enough that a tiny component must not honor it, small enough to
// allocate if the bug is still present and the hook misses it.
constexpr uint32_t kHugeLength = 8u * 1024u * 1024u;
// serialis.h rejects other vectors above this many elements.
constexpr uint32_t kElementCap = 50000000u;

bool g_armed = false;
size_t g_trip = 0;
bool g_tripped = false;
size_t g_max_seen = 0;
int g_marker_fd = -1;
int g_in_new = 0;

void NoteAndMaybeTrip(size_t n) {
  if (n > g_max_seen) {
    g_max_seen = n;
  }
  if (g_armed && n >= g_trip) {
    g_tripped = true;
    if (g_marker_fd >= 0) {
      const char mark = 'X';
      (void)::write(g_marker_fd, &mark, 1);
    }
    throw std::bad_alloc();
  }
}

void *Allocate(size_t n, size_t alignment) {
  if (g_in_new > 0) {
    void *p = nullptr;
    if (alignment <= sizeof(void *)) {
      p = std::malloc(n == 0 ? 1 : n);
    } else if (posix_memalign(&p, alignment, n == 0 ? alignment : n) != 0) {
      p = nullptr;
    }
    if (p == nullptr) {
      throw std::bad_alloc();
    }
    return p;
  }
  struct Depth {
    Depth() {
      ++g_in_new;
    }
    ~Depth() {
      --g_in_new;
    }
  } depth;
  NoteAndMaybeTrip(n);
  void *p = nullptr;
  if (alignment <= sizeof(void *)) {
    p = std::malloc(n == 0 ? 1 : n);
  } else if (posix_memalign(&p, alignment, n == 0 ? alignment : n) != 0) {
    p = nullptr;
  }
  if (p == nullptr) {
    throw std::bad_alloc();
  }
  return p;
}

void AppendU8(std::vector<char> *out, uint8_t value) {
  out->push_back(static_cast<char>(value));
}

void AppendU32(std::vector<char> *out, uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    out->push_back(static_cast<char>((value >> shift) & 0xff));
  }
}

void WriteU32(std::vector<char> *out, size_t offset, uint32_t value) {
  for (int i = 0; i < 4; ++i) {
    (*out)[offset + i] = static_cast<char>((value >> (8 * i)) & 0xff);
  }
}

class TripGuard {
public:
  TripGuard() {
    g_tripped = false;
    g_max_seen = 0;
    g_trip = kTripThreshold;
    g_armed = true;
  }
  ~TripGuard() {
    g_armed = false;
  }
  TripGuard(const TripGuard &) = delete;
  TripGuard &operator=(const TripGuard &) = delete;
};

template <typename Fn>
void ExpectRejected(const Fn &fn) {
  bool threw = false;
  {
    TripGuard guard;
    try {
      fn();
    } catch (const std::bad_alloc &) {
      threw = true;
    }
  }
  EXPECT_FALSE(threw) << "allocation of " << g_max_seen << " bytes was attempted";
  EXPECT_FALSE(g_tripped) << "allocation of " << g_max_seen << " bytes was attempted";
}

std::vector<char> LayerHeader(uint32_t name_length) {
  std::vector<char> bytes;
  AppendU8(&bytes, 1);  // NT_INPUT, so the type-name string is not read.
  AppendU8(&bytes, 0);  // training
  AppendU8(&bytes, 0);  // needs_to_backprop
  AppendU32(&bytes, 0); // network_flags
  AppendU32(&bytes, 1); // ni
  AppendU32(&bytes, 1); // no
  AppendU32(&bytes, 0); // num_weights
  AppendU32(&bytes, name_length);
  return bytes;
}

void AppendShape(std::vector<char> *bytes) {
  AppendU32(bytes, 0); // batch
  AppendU32(bytes, 1); // height
  AppendU32(bytes, 0); // width
  AppendU32(bytes, 1); // depth
  AppendU32(bytes, 0); // loss
}

std::string TempPath(const char *name) {
  std::string path = "/tmp/tess-unbounded-";
  path += std::to_string(static_cast<long long>(getpid()));
  path += "-";
  path += name;
  return path;
}

bool WriteFile(const std::string &path, const std::vector<char> &bytes) {
  FILE *fp = std::fopen(path.c_str(), "wb");
  if (fp == nullptr) {
    return false;
  }
  const bool ok = bytes.empty() ||
                  std::fwrite(bytes.data(), 1, bytes.size(), fp) == bytes.size();
  std::fclose(fp);
  return ok;
}

} // namespace

void *operator new(std::size_t n) {
  return Allocate(n, sizeof(void *));
}

void *operator new[](std::size_t n) {
  return Allocate(n, sizeof(void *));
}

void *operator new(std::size_t n, std::align_val_t alignment) {
  return Allocate(n, static_cast<size_t>(alignment));
}

void *operator new[](std::size_t n, std::align_val_t alignment) {
  return Allocate(n, static_cast<size_t>(alignment));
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

void operator delete(void *p, std::align_val_t) noexcept {
  std::free(p);
}

void operator delete[](void *p, std::align_val_t) noexcept {
  std::free(p);
}

void operator delete(void *p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}

void operator delete[](void *p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}

namespace {

TEST(AllocationHook, ObservesStdStringResize) {
  bool threw = false;
  {
    TripGuard guard;
    try {
      std::string sample;
      sample.resize(kTripThreshold + 64);
    } catch (const std::bad_alloc &) {
      threw = true;
    }
  }
  ASSERT_TRUE(g_tripped);
  ASSERT_TRUE(threw);
}

TEST(TFileString, RejectsLengthBeyondBytesRemaining) {
  std::vector<char> raw;
  AppendU32(&raw, kHugeLength);
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  std::string value = "sentinel";
  ExpectRejected([&] {
    EXPECT_FALSE(fp.DeSerialize(value));
    EXPECT_LT(value.size(), kTripThreshold);
  });
}

TEST(TFileString, RejectsLengthPastBytesRemainingAfterPrefix) {
  // The length equals the whole buffer and is four bytes larger than the
  // payload that remains after the length prefix. A check against the
  // original buffer size still allocates.
  std::vector<char> raw(4 + kHugeLength, '\0');
  WriteU32(&raw, 0, kHugeLength + 4);
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  std::string value = "sentinel";
  ExpectRejected([&] {
    EXPECT_FALSE(fp.DeSerialize(value));
    EXPECT_LT(value.size(), kTripThreshold);
  });
}

TEST(TFileString, RejectsLengthAboveVectorElementCap) {
  std::vector<char> raw(4u + static_cast<size_t>(kElementCap) + 1u, '\0');
  WriteU32(&raw, 0, kElementCap + 1);
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  std::string value = "sentinel";
  ExpectRejected([&] {
    EXPECT_FALSE(fp.DeSerialize(value));
    EXPECT_LT(value.size(), kTripThreshold);
  });
}

TEST(TFileString, AcceptsPayloadThatFits) {
  std::vector<char> raw;
  AppendU32(&raw, 4);
  raw.insert(raw.end(), {'w', 'o', 'r', 'd'});
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  std::string value = "sentinel";
  ASSERT_TRUE(fp.DeSerialize(value));
  EXPECT_EQ(value, "word");
}

TEST(TFileByteVector, RejectsLengthBeyondBytesRemaining) {
  std::vector<char> raw;
  AppendU32(&raw, kHugeLength);
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  std::vector<char> value{'s'};
  ExpectRejected([&] {
    EXPECT_FALSE(fp.DeSerialize(value));
    EXPECT_LT(value.size(), kTripThreshold);
  });
}

TEST(TFileByteVector, RejectsLengthPastBytesRemainingAfterPrefix) {
  std::vector<char> raw(4 + kHugeLength, '\0');
  WriteU32(&raw, 0, kHugeLength + 4);
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  std::vector<char> value{'s'};
  ExpectRejected([&] {
    EXPECT_FALSE(fp.DeSerialize(value));
    EXPECT_LT(value.size(), kTripThreshold);
  });
}

TEST(TFileByteVector, RejectsLengthAboveVectorElementCap) {
  std::vector<char> raw(4u + static_cast<size_t>(kElementCap) + 1u, '\0');
  WriteU32(&raw, 0, kElementCap + 1);
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  std::vector<char> value{'s'};
  ExpectRejected([&] {
    EXPECT_FALSE(fp.DeSerialize(value));
    EXPECT_LT(value.size(), kTripThreshold);
  });
}

TEST(TFileByteVector, AcceptsPayloadThatFits) {
  std::vector<char> raw;
  AppendU32(&raw, 3);
  raw.insert(raw.end(), {'p', 'n', 'g'});
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  std::vector<char> value;
  ASSERT_TRUE(fp.DeSerialize(value));
  ASSERT_EQ(value.size(), 3u);
  EXPECT_EQ(value[0], 'p');
  EXPECT_EQ(value[1], 'n');
  EXPECT_EQ(value[2], 'g');
}

TEST(TFileStringVector, RejectsElementLengthBeyondBytesRemaining) {
  std::vector<char> raw;
  AppendU32(&raw, 1); // one string
  AppendU32(&raw, kHugeLength);
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  std::vector<std::string> values;
  ExpectRejected([&] {
    EXPECT_FALSE(fp.DeSerialize(values));
    if (!values.empty()) {
      EXPECT_LT(values[0].size(), kTripThreshold);
    }
  });
}

TEST(NetworkCreateFromFile, RejectsLayerNameLengthBeyondComponent) {
  std::vector<char> raw = LayerHeader(kHugeLength);
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  tesseract::Network *network = nullptr;
  ExpectRejected([&] {
    network = tesseract::Network::CreateFromFile(&fp);
    EXPECT_EQ(network, nullptr);
  });
  delete network;
}

TEST(NetworkCreateFromFile, RejectsTypeNameLengthBeyondComponent) {
  std::vector<char> raw;
  AppendU8(&raw, 0); // NT_NONE selects the type-name string
  AppendU32(&raw, kHugeLength);
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  tesseract::Network *network = nullptr;
  ExpectRejected([&] {
    network = tesseract::Network::CreateFromFile(&fp);
    EXPECT_EQ(network, nullptr);
  });
  delete network;
}

TEST(LstmTraineddataFile, RejectsLayerNameLengthOnLoad) {
  const std::string path = TempPath("layer.traineddata");
  std::vector<char> component = LayerHeader(kHugeLength);
  tesseract::TessdataManager writer;
  writer.OverwriteEntry(tesseract::TESSDATA_LSTM, component.data(),
                        static_cast<int>(component.size()));
  ASSERT_TRUE(writer.SaveFile(path.c_str(), nullptr));

  tesseract::TessdataManager reader;
  ASSERT_TRUE(reader.Init(path.c_str()));
  ASSERT_TRUE(reader.IsLSTMAvailable());
  tesseract::ParamsVectors params;
  tesseract::LSTMRecognizer recognizer("eng.");
  ExpectRejected([&] {
    EXPECT_FALSE(recognizer.Load(&params, "", &reader));
  });
  std::remove(path.c_str());
}

TEST(LstmTraineddataFile, RejectsNetworkStringLengthOnLoad) {
  const std::string path = TempPath("netstr.traineddata");
  std::vector<char> component = LayerHeader(1);
  component.push_back('x');
  AppendShape(&component);
  AppendU32(&component, kHugeLength);
  const char charset_stub[] = "x";
  tesseract::TessdataManager writer;
  writer.OverwriteEntry(tesseract::TESSDATA_LSTM, component.data(),
                        static_cast<int>(component.size()));
  // Both charset components present => the recognizer reads network_str_
  // before the separate charset components.
  writer.OverwriteEntry(tesseract::TESSDATA_LSTM_UNICHARSET, charset_stub, 1);
  writer.OverwriteEntry(tesseract::TESSDATA_LSTM_RECODER, charset_stub, 1);
  ASSERT_TRUE(writer.SaveFile(path.c_str(), nullptr));

  tesseract::TessdataManager reader;
  ASSERT_TRUE(reader.Init(path.c_str()));
  tesseract::ParamsVectors params;
  tesseract::LSTMRecognizer recognizer("eng.");
  ExpectRejected([&] {
    EXPECT_FALSE(recognizer.Load(&params, "", &reader));
  });
  std::remove(path.c_str());
}

TEST(ImageData, RejectsFilenameLength) {
  std::vector<char> raw;
  AppendU32(&raw, kHugeLength);
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  tesseract::ImageData image;
  ExpectRejected([&] {
    EXPECT_FALSE(image.DeSerialize(&fp));
    EXPECT_LT(image.imagefilename().size(), kTripThreshold);
  });
}

TEST(ImageData, RejectsEmbeddedImageBlobLength) {
  std::vector<char> raw;
  AppendU32(&raw, 1);
  raw.push_back('f');
  AppendU32(&raw, 0); // page number
  AppendU32(&raw, kHugeLength);
  tesseract::TFile fp;
  ASSERT_TRUE(fp.Open(raw.data(), raw.size()));
  tesseract::ImageData image;
  ExpectRejected([&] {
    EXPECT_FALSE(image.DeSerialize(&fp));
    EXPECT_LT(image.image_data().size(), kTripThreshold);
  });
}

TEST(DocumentData, RejectsLstmfFilenameLength) {
  const std::string path = TempPath("sample.lstmf");
  std::vector<char> raw;
  AppendU32(&raw, 1); // one page; small enough that DeSerializeSize keeps it
  AppendU8(&raw, 1);  // non-null page
  AppendU32(&raw, kHugeLength);
  ASSERT_TRUE(WriteFile(path, raw));

  tesseract::DocumentData document(path);
  ExpectRejected([&] {
    EXPECT_FALSE(document.LoadDocument(path.c_str(), 0, 0, nullptr));
  });
  std::remove(path.c_str());
}

TEST(TessBaseAPI, InitDoesNotAllocateLayerNameFromTraineddata) {
  const std::string dir = TempPath("tessdata");
  ASSERT_EQ(mkdir(dir.c_str(), 0700), 0);
  const std::string path = dir + "/boom.traineddata";
  std::vector<char> component = LayerHeader(kHugeLength);
  tesseract::TessdataManager writer;
  writer.OverwriteEntry(tesseract::TESSDATA_LSTM, component.data(),
                        static_cast<int>(component.size()));
  ASSERT_TRUE(writer.SaveFile(path.c_str(), nullptr));

  const std::string marker = TempPath("marker");
  const pid_t pid = fork();
  ASSERT_NE(pid, -1);
  if (pid == 0) {
    const int fd = ::open(marker.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    g_marker_fd = fd;
    g_tripped = false;
    g_max_seen = 0;
    g_trip = kTripThreshold;
    g_armed = true;
    int rc = -1;
    try {
      tesseract::TessBaseAPI api;
      rc = api.Init(dir.c_str(), "boom", tesseract::OEM_LSTM_ONLY);
    } catch (const std::bad_alloc &) {
      // The marker byte was written by operator new before this throw.
      _exit(2);
    } catch (...) {
      _exit(3);
    }
    g_armed = false;
    if (fd >= 0) {
      char buf[64];
      const int n = std::snprintf(buf, sizeof(buf), "returned %d\n", rc);
      if (n > 0) {
        (void)::write(fd, buf, static_cast<size_t>(n));
      }
      ::close(fd);
    }
    _exit(0);
  }

  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  std::string marker_bytes;
  FILE *marker_fp = std::fopen(marker.c_str(), "rb");
  if (marker_fp != nullptr) {
    char buf[128];
    const size_t n = std::fread(buf, 1, sizeof(buf), marker_fp);
    marker_bytes.assign(buf, buf + n);
    std::fclose(marker_fp);
  }
  std::remove(marker.c_str());
  std::remove(path.c_str());
  rmdir(dir.c_str());

  EXPECT_EQ(marker_bytes.find('X'), std::string::npos)
      << "Init allocated the claimed layer-name length (" << marker_bytes << ")";
  // A refused model must not come back as a successful init. Failed loads
  // abort in init_tesseract_lang_data via ASSERT_HOST; returning would mean
  // the crafted component was never read.
  EXPECT_FALSE(WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
               marker_bytes.find("returned") != std::string::npos)
      << "Init returned without reading the layer name";
}

} // namespace
