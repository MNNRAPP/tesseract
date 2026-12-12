// (C) Copyright 2026, tesseract-ocr community.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Spec for the LSTM recoder length check.
//
// RecodedCharID stores at most kMaxCodeLen integers. Its deserializer takes
// the element count from the model file and copies that many integers into
// code_. These tests fail while that count is used unchecked: an in-file
// length outside 0..kMaxCodeLen must be rejected before any of those integers
// are written, including when the copy would otherwise report a short read.
// A legal length, including the boundary value kMaxCodeLen, must still load.
//
// The count that is checked has to be the count that is copied. One case
// places a legal length immediately before a second integer large enough to
// overflow, followed by that many payload integers. Re-reading the length
// from the file between the check and the copy still overflows.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "input.h"
#include "lstmrecognizer.h"
#include "serialis.h"
#include "tessdatamanager.h"
#include "unicharcompress.h"
#include "unicharset.h"

namespace tesseract {
namespace {

constexpr uint8_t kGuardByte = 0xA5;
constexpr int32_t kOverflowWord = 0x41414141;
constexpr size_t kGuardBytes = 512;

// RecodedCharID followed by a guard region in the same buffer. Writes past
// the object land in the guard instead of neighboring memory.
class RecodedCharProbe {
public:
  RecodedCharProbe() {
    std::memset(raw_, kGuardByte, sizeof(raw_));
    id_ = new (raw_) RecodedCharID();
  }
  ~RecodedCharProbe() {
    id_->~RecodedCharID();
  }

  RecodedCharID *id() {
    return id_;
  }
  bool GuardIntact() const {
    const unsigned char *guard = raw_ + sizeof(RecodedCharID);
    for (size_t i = 0; i < kGuardBytes; ++i) {
      if (guard[i] != kGuardByte) {
        return false;
      }
    }
    return true;
  }

private:
  alignas(RecodedCharID) unsigned char raw_[sizeof(RecodedCharID) + kGuardBytes];
  RecodedCharID *id_;
};

std::vector<char> MakeRecoder(int32_t claimed_length, const std::vector<int32_t> &codes) {
  std::vector<char> data;
  TFile fp;
  fp.OpenWrite(&data);
  uint32_t count = 1;
  int8_t self_normalized = 1;
  EXPECT_TRUE(fp.Serialize(&count));
  EXPECT_TRUE(fp.Serialize(&self_normalized));
  EXPECT_TRUE(fp.Serialize(&claimed_length));
  if (!codes.empty()) {
    EXPECT_TRUE(fp.Serialize(codes.data(), codes.size()));
  }
  return data;
}

std::vector<int32_t> Codes(int n, int32_t fill) {
  std::vector<int32_t> codes(n, fill);
  if (n > 0) {
    codes[0] = 0;
  }
  return codes;
}

std::vector<char> SerializeRecodedChar(int32_t claimed_length, const std::vector<int32_t> &codes) {
  std::vector<char> data;
  TFile fp;
  fp.OpenWrite(&data);
  int8_t self_normalized = 1;
  EXPECT_TRUE(fp.Serialize(&self_normalized));
  EXPECT_TRUE(fp.Serialize(&claimed_length));
  if (!codes.empty()) {
    EXPECT_TRUE(fp.Serialize(codes.data(), codes.size()));
  }
  return data;
}

bool DeserializeRecodedChar(RecodedCharID *id, const std::vector<char> &data) {
  TFile fp;
  fp.Open(data.data(), data.size());
  return id->DeSerialize(&fp);
}

std::string MinimalUnicharsetText() {
  UNICHARSET unicharset;
  std::string text;
  EXPECT_TRUE(unicharset.save_to_string(text));
  return text;
}

// Network bytes plus the LSTMRecognizer tail. When embed_charsets is set, the
// unicharset text and recoder blob are inside the LSTM component, which is the
// layout used when the traineddata has no separate recoder entry.
std::vector<char> MakeLstmComponent(const std::vector<char> *recoder, bool embed_charsets) {
  Input input("in", 1, 1);
  input.SetEnableTraining(TS_DISABLED);
  std::vector<char> data;
  TFile fp;
  fp.OpenWrite(&data);
  EXPECT_TRUE(input.Serialize(&fp));
  if (embed_charsets) {
    std::string unicharset = MinimalUnicharsetText();
    EXPECT_TRUE(fp.Serialize(unicharset.data(), unicharset.size()));
  }
  std::string network_str;
  EXPECT_TRUE(fp.Serialize(network_str));
  int32_t flags = TF_COMPRESS_UNICHARSET;
  int32_t zero = 0;
  float fzero = 0.0f;
  EXPECT_TRUE(fp.Serialize(&flags));
  EXPECT_TRUE(fp.Serialize(&zero));
  EXPECT_TRUE(fp.Serialize(&zero));
  EXPECT_TRUE(fp.Serialize(&zero));
  EXPECT_TRUE(fp.Serialize(&fzero));
  EXPECT_TRUE(fp.Serialize(&fzero));
  EXPECT_TRUE(fp.Serialize(&fzero));
  if (embed_charsets && recoder != nullptr && !recoder->empty()) {
    EXPECT_TRUE(fp.Serialize(recoder->data(), recoder->size()));
  }
  return data;
}

// Writes a traineddata file and loads it the way language initialization does:
// TessdataManager reads the file, then LSTMRecognizer::Load reads the LSTM
// component and, when present, the separate unicharset and recoder components.
bool LoadTraineddataFile(const std::string &path, const std::vector<char> &lstm,
                         const std::vector<char> *unicharset, const std::vector<char> *recoder) {
  TessdataManager writer;
  writer.OverwriteEntry(TESSDATA_LSTM, lstm.data(), static_cast<int>(lstm.size()));
  if (unicharset != nullptr) {
    writer.OverwriteEntry(TESSDATA_LSTM_UNICHARSET, unicharset->data(),
                          static_cast<int>(unicharset->size()));
  }
  if (recoder != nullptr) {
    writer.OverwriteEntry(TESSDATA_LSTM_RECODER, recoder->data(),
                          static_cast<int>(recoder->size()));
  }
  writer.SetVersionString("4.0.0");
  if (!writer.SaveFile(path.c_str(), nullptr)) {
    return false;
  }
  TessdataManager loaded;
  if (!loaded.Init(path.c_str())) {
    return false;
  }
  LSTMRecognizer recognizer;
  return recognizer.Load(nullptr, "", &loaded);
}

TEST(RecodedCharIdOverflow, LegalLengthsCopyNothingPastTheArray) {
  for (int length : {0, 1, RecodedCharID::kMaxCodeLen}) {
    RecodedCharProbe probe;
    std::vector<char> data = SerializeRecodedChar(length, Codes(length, 1));
    EXPECT_TRUE(DeserializeRecodedChar(probe.id(), data)) << "length=" << length;
    EXPECT_TRUE(probe.GuardIntact()) << "length=" << length;
  }
}

TEST(RecodedCharIdOverflow, LengthAboveMaxIsRejectedBeforeCopy) {
  const int length = RecodedCharID::kMaxCodeLen + 1;
  RecodedCharProbe probe;
  std::vector<int32_t> codes = Codes(length, kOverflowWord);
  std::vector<char> data = SerializeRecodedChar(length, codes);
  EXPECT_FALSE(DeserializeRecodedChar(probe.id(), data));
  EXPECT_TRUE(probe.GuardIntact());
}

TEST(RecodedCharIdOverflow, NegativeLengthIsRejectedBeforeCopy) {
  RecodedCharProbe probe;
  // More payload than code_ can hold. The read reports failure after copying
  // every remaining byte, so a check that runs after the copy is too late.
  std::vector<char> data = SerializeRecodedChar(-1, Codes(16, kOverflowWord));
  EXPECT_FALSE(DeserializeRecodedChar(probe.id(), data));
  EXPECT_TRUE(probe.GuardIntact());
}

TEST(RecodedCharIdOverflow, OverlongClaimWithShortPayloadIsRejectedBeforeCopy) {
  RecodedCharProbe probe;
  std::vector<char> data = SerializeRecodedChar(100, Codes(20, kOverflowWord));
  EXPECT_FALSE(DeserializeRecodedChar(probe.id(), data));
  EXPECT_TRUE(probe.GuardIntact());
}

TEST(RecodedCharIdOverflow, CheckedLengthIsNotRereadFromTheFollowingWord) {
  // A legal length, then a word that would overflow if used as the copy count,
  // then that many integers. The length that was accepted has to be the count
  // that is copied.
  const int legal = 4;
  const int reread = 40;
  std::vector<int32_t> codes(1 + reread, kOverflowWord);
  codes[0] = reread;
  RecodedCharProbe probe;
  std::vector<char> data = SerializeRecodedChar(legal, codes);
  EXPECT_TRUE(DeserializeRecodedChar(probe.id(), data));
  EXPECT_TRUE(probe.GuardIntact());
  EXPECT_EQ(legal, probe.id()->length());
  EXPECT_EQ(reread, (*probe.id())(0));
}

TEST(UnicharCompressOverflow, SeparateVectorEntryRejectsOversizedCode) {
  const int length = RecodedCharID::kMaxCodeLen + 1;
  std::vector<char> data = MakeRecoder(length, Codes(length, kOverflowWord));
  TFile fp;
  fp.Open(data.data(), data.size());
  UnicharCompress compress;
  EXPECT_FALSE(compress.DeSerialize(&fp));
}

TEST(UnicharCompressOverflow, LegalCodeStillDeserializes) {
  const int length = RecodedCharID::kMaxCodeLen;
  std::vector<char> data = MakeRecoder(length, Codes(length, 1));
  TFile fp;
  fp.Open(data.data(), data.size());
  UnicharCompress compress;
  ASSERT_TRUE(compress.DeSerialize(&fp));
  RecodedCharID code;
  EXPECT_EQ(length, compress.EncodeUnichar(0, &code));
  EXPECT_EQ(0, code(0));
}

TEST(LstmRecoderFileOverflow, SeparateRecoderComponentRejectsOversizedLength) {
  const std::string path = "/tmp/tesseract-recoder-overflow-component.traineddata";
  std::string unicharset_text = MinimalUnicharsetText();
  std::vector<char> unicharset(unicharset_text.begin(), unicharset_text.end());
  const int length = RecodedCharID::kMaxCodeLen + 1;
  std::vector<char> recoder = MakeRecoder(length, Codes(length, kOverflowWord));
  std::vector<char> lstm = MakeLstmComponent(nullptr, false);
  EXPECT_FALSE(LoadTraineddataFile(path, lstm, &unicharset, &recoder));
}

TEST(LstmRecoderFileOverflow, SeparateRecoderComponentAcceptsMaxLength) {
  const std::string path = "/tmp/tesseract-recoder-overflow-component-ok.traineddata";
  std::string unicharset_text = MinimalUnicharsetText();
  std::vector<char> unicharset(unicharset_text.begin(), unicharset_text.end());
  const int length = RecodedCharID::kMaxCodeLen;
  std::vector<char> recoder = MakeRecoder(length, Codes(length, 1));
  std::vector<char> lstm = MakeLstmComponent(nullptr, false);
  EXPECT_TRUE(LoadTraineddataFile(path, lstm, &unicharset, &recoder));
}

TEST(LstmRecoderFileOverflow, EmbeddedRecoderRejectsOversizedLength) {
  const std::string path = "/tmp/tesseract-recoder-overflow-embedded.traineddata";
  const int length = RecodedCharID::kMaxCodeLen + 1;
  std::vector<char> recoder = MakeRecoder(length, Codes(length, kOverflowWord));
  std::vector<char> lstm = MakeLstmComponent(&recoder, true);
  EXPECT_FALSE(LoadTraineddataFile(path, lstm, nullptr, nullptr));
}

TEST(LstmRecoderFileOverflow, EmbeddedRecoderAcceptsMaxLength) {
  const std::string path = "/tmp/tesseract-recoder-overflow-embedded-ok.traineddata";
  const int length = RecodedCharID::kMaxCodeLen;
  std::vector<char> recoder = MakeRecoder(length, Codes(length, 1));
  std::vector<char> lstm = MakeLstmComponent(&recoder, true);
  EXPECT_TRUE(LoadTraineddataFile(path, lstm, nullptr, nullptr));
}

} // namespace
} // namespace tesseract
