// Spec for the unbounded character-token scans in the legacy .tr reader.
//
// These tests fail while the scans can write past their stack buffers.
// They pass once each overlong token is rejected and a token that fits,
// including its trailing NUL, is still accepted.
//
// cntraining calls ReadTrainingSamples with feature name "cn", a sample cap
// of 100, and a null unicharset (src/training/cntraining.cpp). mftraining
// reaches the same feature-name scan through MasterTrainer::ReadTrainingSamples.
// mftraining also reaches AddSpacingInfo's unbounded character scans.

#include "include_gunit.h"

#include "commontraining.h"
#include "featdefs.h"
#include "mastertrainer.h"
#include "normalis.h"
#include "oldlist.h"
#include "unicharset.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <new>
#include <string>
#include <vector>

// CHAR_DESC_STRUCT leaves its feature-set pointers uninitialized, and
// ReadTrainingSamples deletes the ones it did not just read. A fresh process
// often gets zeroed pages from the allocator, which is why cntraining can read
// a normal file. This test replaces allocation so those untouched pointers are
// null. The scans under test are unchanged. Every new/delete goes through
// malloc/free so a sanitized build still tracks the heap.
void *operator new(std::size_t n) {
  if (void *p = std::malloc(n == 0 ? 1 : n)) {
    std::memset(p, 0, n == 0 ? 1 : n);
    return p;
  }
  throw std::bad_alloc();
}
void *operator new(std::size_t n, const std::nothrow_t &) noexcept {
  if (void *p = std::malloc(n == 0 ? 1 : n)) {
    std::memset(p, 0, n == 0 ? 1 : n);
    return p;
  }
  return nullptr;
}
void *operator new[](std::size_t n) {
  return operator new(n);
}
void *operator new[](std::size_t n, const std::nothrow_t &tag) noexcept {
  return operator new(n, tag);
}
void operator delete(void *p) noexcept {
  std::free(p);
}
void operator delete(void *p, std::size_t) noexcept {
  std::free(p);
}
void operator delete[](void *p) noexcept {
  std::free(p);
}
void operator delete[](void *p, std::size_t) noexcept {
  std::free(p);
}

namespace {

constexpr int kLegacyTokenBytes = UNICHAR_LEN + 1; // unichar[UNICHAR_LEN + 1]
constexpr int kFeatureNameBytes = FEAT_NAME_SIZE;  // ShortName[FEAT_NAME_SIZE]
constexpr int kSpacingTokenBytes = UNICHAR_LEN;    // uch[UNICHAR_LEN]

std::string Repeated(char ch, int count) {
  return std::string(count, ch);
}

// One legacy cntraining sample. The header line is what ReadTrainingSamples
// scans; the following lines are the character-normalization feature block
// ReadCharDescription consumes afterwards.
std::string LegacySample(const std::string &font, const std::string &character) {
  return font + " " + character + "\n1\ncn 1\n0.25 0.50 0.75 1.0\n";
}

std::string FeatureDescription(const std::string &short_name) {
  return "1\n" + short_name + " 1\n0.25 0.50 0.75 1.0\n";
}

FILE *MemFile(const std::string &text, std::vector<char> *storage) {
  storage->assign(text.begin(), text.end());
  return fmemopen(storage->data(), storage->size(), "r");
}

tesseract::FEATURE_DEFS_STRUCT FeatureDefs() {
  tesseract::FEATURE_DEFS_STRUCT defs;
  tesseract::InitFeatureDefs(&defs);
  return defs;
}

std::map<std::string, int> ReadLegacySamples(const std::string &text) {
  auto defs = FeatureDefs();
  std::vector<char> storage;
  FILE *fp = MemFile(text, &storage);
  EXPECT_NE(fp, nullptr);
  tesseract::LIST samples = nullptr;
  // Same arguments cntraining passes for every training page.
  tesseract::ReadTrainingSamples(defs, "cn", 100, nullptr, fp, &samples);
  fclose(fp);

  std::map<std::string, int> counts;
  tesseract::LIST it = samples;
  iterate(it) {
    auto *node = reinterpret_cast<tesseract::LABELEDLIST>(it->first_node());
    counts[node->Label] += node->SampleCount;
  }
  tesseract::FreeTrainingSamples(samples);
  return counts;
}

bool DescriptionRejected(tesseract::CHAR_DESC_STRUCT *desc) {
  if (desc == nullptr) {
    return true;
  }
  for (size_t i = 0; i < desc->NumFeatureSets; ++i) {
    if (desc->FeatureSets[i] != nullptr) {
      delete desc;
      return false;
    }
  }
  delete desc;
  return true;
}

std::string TempPath(const std::string &name) {
  return std::string("/tmp/tr-char-scan-") + name;
}

void WriteFile(const std::string &path, const std::string &text) {
  std::ofstream out(path, std::ios::binary);
  ASSERT_TRUE(out.is_open()) << path;
  out << text;
  ASSERT_TRUE(out.good());
}

std::string UnicharsetFile(const std::vector<std::string> &chars) {
  std::string text = std::to_string(chars.size() + 1) + "\n";
  text += "NULL 0 Common 0\n";
  for (const std::string &ch : chars) {
    text += ch + " 0 Latin 0\n";
  }
  const std::string path = TempPath("test.unicharset");
  WriteFile(path, text);
  return path;
}

const tesseract::FontInfo *FontNamed(tesseract::MasterTrainer &trainer, const char *font_name) {
  const int id = trainer.GetFontInfoId(font_name);
  EXPECT_GE(id, 0) << font_name;
  if (id < 0) {
    return nullptr;
  }
  const tesseract::FontInfoTable &table = trainer.GetSamples()->fontinfo_table();
  EXPECT_LT(id, table.size());
  if (id >= table.size()) {
    return nullptr;
  }
  return &table.at(id);
}

} // namespace

TEST(LegacyTrainingSampleScan, AcceptsCharacterTokenThatFitsWithItsNul) {
  const std::string fitted(UNICHAR_LEN, 'B'); // 30 bytes; NUL still fits.
  ASSERT_EQ(fitted.size(), static_cast<size_t>(kLegacyTokenBytes - 1));
  const auto counts = ReadLegacySamples(LegacySample("Font", "A") + LegacySample("Font", fitted));
  EXPECT_EQ(counts.at("A"), 1);
  EXPECT_EQ(counts.at(fitted), 1);
  EXPECT_EQ(counts.size(), 2u);
}

TEST(LegacyTrainingSampleScan, RejectsCharacterTokenLongerThanTheBuffer) {
  const std::string fitted(UNICHAR_LEN, 'B');
  const std::string one_past(UNICHAR_LEN + 1, 'Q'); // 31 bytes plus a NUL.
  const std::string long_token(400, 'W');
  const std::string near_line_limit(2000, 'L'); // still inside the 2048-byte line.
  ASSERT_GT(one_past.size(), static_cast<size_t>(kLegacyTokenBytes - 1));
  ASSERT_LT(near_line_limit.size() + 8, 2047u);

  const std::string text = LegacySample("Font", "A") + LegacySample("Font", fitted) +
                           LegacySample("Font", one_past) + LegacySample("Font", long_token) +
                           LegacySample("Font", near_line_limit) + LegacySample("Font", "Z");
  const auto counts = ReadLegacySamples(text);

  EXPECT_EQ(counts.at("A"), 1);
  EXPECT_EQ(counts.at(fitted), 1);
  EXPECT_EQ(counts.at("Z"), 1);
  EXPECT_EQ(counts.find(one_past), counts.end());
  EXPECT_EQ(counts.find(one_past.substr(0, UNICHAR_LEN)), counts.end());
  EXPECT_EQ(counts.find(long_token), counts.end());
  EXPECT_EQ(counts.find(long_token.substr(0, UNICHAR_LEN)), counts.end());
  EXPECT_EQ(counts.find(near_line_limit), counts.end());
  EXPECT_EQ(counts.find(near_line_limit.substr(0, UNICHAR_LEN)), counts.end());
  EXPECT_EQ(counts.size(), 3u);
}

TEST(FeatureShortNameScan, AcceptsKnownNameThatFits) {
  auto defs = FeatureDefs();
  std::vector<char> storage;
  FILE *fp = MemFile(FeatureDescription("cn"), &storage);
  ASSERT_NE(fp, nullptr);
  tesseract::CHAR_DESC_STRUCT *desc = tesseract::ReadCharDescription(defs, fp);
  fclose(fp);
  ASSERT_NE(desc, nullptr);
  const int cn_type = tesseract::ShortNameToFeatureType(defs, "cn");
  ASSERT_NE(desc->FeatureSets[cn_type], nullptr);
  EXPECT_EQ(desc->FeatureSets[cn_type]->NumFeatures, 1);
  delete desc;
}

TEST(FeatureShortNameScan, RejectsShortNameThatDoesNotFit) {
  auto defs = FeatureDefs();
  const std::string one_past(FEAT_NAME_SIZE, 'Z'); // 80 bytes; buffer is 80.
  const std::string long_name(200, 'Y');
  ASSERT_GE(one_past.size(), static_cast<size_t>(kFeatureNameBytes));

  for (const std::string &name : {one_past, long_name}) {
    std::vector<char> storage;
    FILE *fp = MemFile(FeatureDescription(name), &storage);
    ASSERT_NE(fp, nullptr);
    tesseract::CHAR_DESC_STRUCT *desc = tesseract::ReadCharDescription(defs, fp);
    fclose(fp);
    EXPECT_TRUE(DescriptionRejected(desc)) << name.size();
  }
}

TEST(MasterTrainerFeatureScan, AcceptsSampleWithFittingFeatureName) {
  const std::string unicharset = UnicharsetFile({"A"});
  tesseract::MasterTrainer trainer(tesseract::NM_CHAR_ANISOTROPIC, false, false, 0);
  trainer.LoadUnicharset(unicharset.c_str());
  const std::string tr = TempPath("ok.tr");
  WriteFile(tr, "FontA A 0 0 10 10 0\n" + FeatureDescription("cn"));
  auto defs = FeatureDefs();
  trainer.ReadTrainingSamples(tr.c_str(), defs, false);
  EXPECT_EQ(trainer.GetSamples()->num_samples(), 1);
}

TEST(MasterTrainerFeatureScan, RejectsSampleWithOverlongFeatureName) {
  const std::string unicharset = UnicharsetFile({"A"});
  tesseract::MasterTrainer trainer(tesseract::NM_CHAR_ANISOTROPIC, false, false, 0);
  trainer.LoadUnicharset(unicharset.c_str());
  const std::string overlong(FEAT_NAME_SIZE + 40, 'Z');
  const std::string tr = TempPath("overlong-feature.tr");
  // The character token is a single fitting byte. The overflow is the
  // feature short name ReadCharDescription scans from the same .tr file.
  WriteFile(tr, "FontA A 0 0 10 10 0\n" + FeatureDescription(overlong));
  auto defs = FeatureDefs();
  trainer.ReadTrainingSamples(tr.c_str(), defs, false);
  EXPECT_EQ(trainer.GetSamples()->num_samples(), 0);
  EXPECT_FALSE(trainer.unicharset().contains_unichar(overlong.c_str()));
}

class SpacingScanTest : public testing::Test {
protected:
  static constexpr const char *kFont = "SpacingFont";

  void SetUp() override {
    const std::string font_props = TempPath("font_properties");
    const std::string xheights = TempPath("xheights");
    WriteFile(font_props, std::string(kFont) + " 0 0 0 0 0\n");
    WriteFile(xheights, std::string(kFont) + " 128\n");
    ASSERT_TRUE(trainer_.LoadFontInfo(font_props.c_str()));
    ASSERT_TRUE(trainer_.LoadXHeights(xheights.c_str()));
    ASSERT_GE(trainer_.GetFontInfoId(kFont), 0);
  }

  // Returns false when the call itself aborts (stack smash or sanitizer).
  bool LoadSpacing(const std::string &body) {
    const std::string path = TempPath(std::string(kFont) + ".spacing");
    WriteFile(path, body);
    return trainer_.AddSpacingInfo(path.c_str());
  }

  tesseract::MasterTrainer trainer_{tesseract::NM_CHAR_ANISOTROPIC, false, false, 0};
};

TEST_F(SpacingScanTest, AcceptsCharacterTokenThatFitsWithItsNul) {
  const std::string fitted(kSpacingTokenBytes - 1, 'A');
  const std::string unicharset = UnicharsetFile({fitted});
  trainer_.LoadUnicharset(unicharset.c_str());
  ASSERT_TRUE(trainer_.unicharset().contains_unichar(fitted.c_str()));

  ASSERT_TRUE(LoadSpacing("1\n" + fitted + " 5 7 0\n"));
  const tesseract::FontInfo *font = FontNamed(trainer_, kFont);
  ASSERT_NE(font, nullptr);
  const int id = trainer_.unicharset().unichar_to_id(fitted.c_str());
  const tesseract::FontSpacingInfo *spacing = font->get_spacing(id);
  ASSERT_NE(spacing, nullptr);
  // xheight is kBlnXHeight, so the stored gaps are the file values.
  EXPECT_EQ(spacing->x_gap_before, 5);
  EXPECT_EQ(spacing->x_gap_after, 7);
  EXPECT_TRUE(spacing->kerned_unichar_ids.empty());
}

TEST_F(SpacingScanTest, RejectsCharacterTokenLongerThanTheBuffer) {
  const std::string fitted(kSpacingTokenBytes - 1, 'A');
  const std::string one_past = fitted + "Q"; // 30 bytes; buffer holds 29 plus NUL.
  const std::string long_token = fitted + Repeated('Q', 180);
  const std::string unicharset = UnicharsetFile({fitted});
  trainer_.LoadUnicharset(unicharset.c_str());
  const int id = trainer_.unicharset().unichar_to_id(fitted.c_str());
  ASSERT_GE(id, 0);

  // A scan limited to the buffer size would keep the fitting prefix and
  // record spacing for it. Skipping the token, or rejecting the file, must
  // leave that prefix without spacing. The call must return either way.
  for (const std::string &token : {one_past, long_token}) {
    LoadSpacing("1\n" + token + " 5 7 0\n");
    const tesseract::FontInfo *font = FontNamed(trainer_, kFont);
    ASSERT_NE(font, nullptr);
    EXPECT_EQ(font->get_spacing(id), nullptr) << token.size();
  }
}

TEST_F(SpacingScanTest, RejectsKernedCharacterTokenLongerThanTheBuffer) {
  const std::string primary(kSpacingTokenBytes - 1, 'A');
  const std::string kern_prefix(kSpacingTokenBytes - 1, 'B');
  const std::string overlong_kern = kern_prefix + Repeated('K', 400);
  const std::string unicharset = UnicharsetFile({primary, kern_prefix});
  trainer_.LoadUnicharset(unicharset.c_str());
  const int primary_id = trainer_.unicharset().unichar_to_id(primary.c_str());
  const int kern_id = trainer_.unicharset().unichar_to_id(kern_prefix.c_str());
  ASSERT_GE(primary_id, 0);
  ASSERT_GE(kern_id, 0);

  LoadSpacing("1\n" + primary + " 5 7 1\n" + overlong_kern + " 3\n");
  const tesseract::FontInfo *font = FontNamed(trainer_, kFont);
  ASSERT_NE(font, nullptr);
  const tesseract::FontSpacingInfo *spacing = font->get_spacing(primary_id);
  if (spacing != nullptr) {
    for (tesseract::UNICHAR_ID kerned : spacing->kerned_unichar_ids) {
      EXPECT_NE(kerned, kern_id);
    }
    EXPECT_TRUE(spacing->kerned_unichar_ids.empty());
  }
}
