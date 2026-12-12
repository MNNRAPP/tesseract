// Tests for unbounded font-spacing scans in MasterTrainer::AddSpacingInfo.
//
// shapeclustering and mftraining both call LoadTrainingData, which opens the
// .fontinfo file next to each .tr page and passes it to AddSpacingInfo. That
// importer scans character names with "%s" into a UNICHAR_LEN (30) byte stack
// buffer, and does the same for each kerned name. A token longer than 29 bytes
// overwrites the stack. These tests require the importer to reject any token
// that does not fit, including one whose extra byte is a digit that a
// width-limited scan would otherwise treat as the next integer, and to keep
// accepting tokens that do fit.
//
// They fail while the unbounded scans are present.

#ifndef DISABLED_LEGACY_ENGINE

#include "include_gunit.h"

#include "commontraining.h"
#include "mastertrainer.h"
#include "tesseract/unichar.h"

#include <memory>
#include <string>

namespace {

constexpr char kFontName[] = "TestFont";

std::string Repeat(char c, size_t count) {
  return std::string(count, c);
}

class FontSpacingOverflowTest : public testing::Test {
protected:
  void SetUp() override {
    file::MakeTmpdir();
    font_props_ = file::JoinPath(FLAGS_test_tmpdir, "font_properties");
    xheights_ = file::JoinPath(FLAGS_test_tmpdir, "xheights");
    // LoadTrainingData turns "eng.TestFont.exp0.tr" into "eng.TestFont.exp0.fontinfo".
    page_ = file::JoinPath(FLAGS_test_tmpdir, "eng.TestFont.exp0.tr");
    fontinfo_ = file::JoinPath(FLAGS_test_tmpdir, "eng.TestFont.exp0.fontinfo");
    file::WriteStringToFile(std::string(kFontName) + " 0 0 0 0 0\n", font_props_);
    file::WriteStringToFile(std::string(kFontName) + " 64\n", xheights_);
    file::WriteStringToFile("", page_);
  }

  // Font properties and xheights are what mftraining/shapeclustering load
  // before the per-page fontinfo scan. The font name has to occur in the
  // fontinfo path or AddSpacingInfo returns before reading any token.
  std::unique_ptr<tesseract::MasterTrainer> MakeTrainer() {
    auto trainer = std::make_unique<tesseract::MasterTrainer>(
        tesseract::NM_CHAR_ANISOTROPIC, false, false, 0);
    trainer->LoadUnicharset("");
    if (!trainer->LoadFontInfo(font_props_.c_str()) ||
        !trainer->LoadXHeights(xheights_.c_str())) {
      ADD_FAILURE() << "failed to load font properties or xheights";
      return nullptr;
    }
    if (trainer->GetBestMatchingFontInfoId(fontinfo_.c_str()) < 0) {
      ADD_FAILURE() << "fontinfo path does not match the loaded font";
      return nullptr;
    }
    return trainer;
  }

  void WriteFontinfo(const std::string &contents) {
    file::WriteStringToFile(contents, fontinfo_);
  }

  std::string font_props_;
  std::string xheights_;
  std::string page_;
  std::string fontinfo_;
};

TEST_F(FontSpacingOverflowTest, AcceptsNamesThatFitInTheUnicharBuffer) {
  const std::string name = Repeat('A', UNICHAR_LEN - 1);
  const std::string kerned = Repeat('B', UNICHAR_LEN - 1);
  WriteFontinfo("1\n" + name + " 1 2 1\n" + kerned + " 4\n");
  auto trainer = MakeTrainer();
  ASSERT_NE(trainer, nullptr);
  EXPECT_TRUE(trainer->AddSpacingInfo(fontinfo_.c_str()));
}

TEST_F(FontSpacingOverflowTest, RejectsCharacterNameThatDoesNotFit) {
  // 29 letters and a trailing digit. The unbounded scan keeps the digit in
  // the name and still converts the three integers. A 29-wide scan that does
  // not notice the truncated token lets that digit become the first integer
  // and still converts three integers (the last of which is the kerning
  // count, 0). The file has to be rejected in both cases.
  const std::string name = Repeat('A', UNICHAR_LEN - 1) + "5";
  ASSERT_EQ(name.size(), static_cast<size_t>(UNICHAR_LEN));
  WriteFontinfo("1\n" + name + " 1 0 0\n");
  auto trainer = MakeTrainer();
  ASSERT_NE(trainer, nullptr);
  EXPECT_FALSE(trainer->AddSpacingInfo(fontinfo_.c_str()));
}

TEST_F(FontSpacingOverflowTest, RejectsLongCharacterName) {
  const std::string name = Repeat('C', 256);
  WriteFontinfo("1\n" + name + " 1 2 0\n");
  auto trainer = MakeTrainer();
  ASSERT_NE(trainer, nullptr);
  EXPECT_FALSE(trainer->AddSpacingInfo(fontinfo_.c_str()));
}

TEST_F(FontSpacingOverflowTest, RejectsKernedNameThatDoesNotFit) {
  // The first character name fits. The kerned name is 29 letters plus a
  // digit, then a gap. Both an unbounded scan and a 29-wide scan that does
  // not check truncation convert two fields and would keep the file.
  const std::string kerned = Repeat('B', UNICHAR_LEN - 1) + "5";
  ASSERT_EQ(kerned.size(), static_cast<size_t>(UNICHAR_LEN));
  WriteFontinfo("1\na 1 2 1\n" + kerned + " 9\n");
  auto trainer = MakeTrainer();
  ASSERT_NE(trainer, nullptr);
  EXPECT_FALSE(trainer->AddSpacingInfo(fontinfo_.c_str()));
}

TEST_F(FontSpacingOverflowTest, RejectsLongKernedName) {
  const std::string kerned = Repeat('D', 256);
  WriteFontinfo("1\na 1 2 1\n" + kerned + " 3\n");
  auto trainer = MakeTrainer();
  ASSERT_NE(trainer, nullptr);
  EXPECT_FALSE(trainer->AddSpacingInfo(fontinfo_.c_str()));
}

TEST_F(FontSpacingOverflowTest, ShapeClusteringReachesTheFontinfoScan) {
  const std::string name = Repeat('E', 256);
  WriteFontinfo("1\n" + name + " 1 2 0\n");
  tesseract::FLAGS_F = font_props_;
  tesseract::FLAGS_X = xheights_;
  tesseract::FLAGS_U = "";
  tesseract::FLAGS_O = "";
  tesseract::FLAGS_D = "";
  tesseract::FLAGS_output_trainer = "";
  const char *filelist[] = {page_.c_str(), nullptr};
  std::string file_prefix;
  // shapeclustering passes a null shape table.
  auto trainer = tesseract::LoadTrainingData(filelist, false, nullptr, file_prefix);
  ASSERT_NE(trainer, nullptr);
  EXPECT_FALSE(trainer->AddSpacingInfo(fontinfo_.c_str()));
}

TEST_F(FontSpacingOverflowTest, MftrainingReachesTheFontinfoScan) {
  const std::string kerned = Repeat('F', 256);
  WriteFontinfo("1\na 1 2 1\n" + kerned + " 3\n");
  tesseract::FLAGS_F = font_props_;
  tesseract::FLAGS_X = xheights_;
  tesseract::FLAGS_U = "";
  tesseract::FLAGS_O = "";
  tesseract::FLAGS_D = "";
  tesseract::FLAGS_output_trainer = "";
  const char *filelist[] = {page_.c_str(), nullptr};
  std::string file_prefix;
  tesseract::ShapeTable *shape_table = nullptr;
  // mftraining passes a shape-table pointer. The sibling fontinfo is still read.
  auto trainer = tesseract::LoadTrainingData(filelist, false, &shape_table, file_prefix);
  ASSERT_NE(trainer, nullptr);
  EXPECT_FALSE(trainer->AddSpacingInfo(fontinfo_.c_str()));
  delete shape_table;
}

} // namespace

#endif // DISABLED_LEGACY_ENGINE
