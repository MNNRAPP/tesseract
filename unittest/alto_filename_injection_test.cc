// Tests that the input name is markup-escaped before it is written into
// XML OCR output. These tests fail while the name is inserted raw.

#include "gtest/gtest.h"

#include <tesseract/baseapi.h>
#include <tesseract/renderer.h>

#include <allheaders.h>

#include <fstream>
#include <filesystem>
#include <string>
#include <unistd.h>

namespace tesseract {
namespace {

// Same replacements as HOcrEscape in src/api/baseapi.cpp. That helper is not
// exported from the shared library, so the expected text is computed here.
std::string MarkupEscape(const char *text) {
  std::string ret;
  for (const char *ptr = text; *ptr != '\0'; ++ptr) {
    switch (*ptr) {
      case '<':
        ret += "&lt;";
        break;
      case '>':
        ret += "&gt;";
        break;
      case '&':
        ret += "&amp;";
        break;
      case '"':
        ret += "&quot;";
        break;
      case '\'':
        ret += "&#39;";
        break;
      default:
        ret += *ptr;
        break;
    }
  }
  return ret;
}

std::string ReadFile(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string MakeTempDir() {
  std::string tmpl = (std::filesystem::temp_directory_path() / "tess-xml-XXXXXX").string();
  if (mkdtemp(tmpl.data()) == nullptr) {
    return {};
  }
  return tmpl;
}

Pix *BlankImage() {
  Pix *pix = pixCreate(64, 32, 8);
  if (pix != nullptr) {
    pixSetAll(pix);
  }
  return pix;
}

testing::AssertionResult MarkupEscaped(const std::string &xml, const std::string &needle,
                                          const std::string &expected) {
  if (xml.empty()) {
    return testing::AssertionFailure() << "renderer produced no output";
  }
  const auto at = xml.find(needle);
  if (at == std::string::npos) {
    return testing::AssertionFailure() << "missing " << needle << " in:\n" << xml;
  }
  const auto pos = at + needle.size();
  if (xml.size() < pos + expected.size() + 1) {
    return testing::AssertionFailure() << "truncated value in:\n" << xml;
  }
  const char closer = needle.back() == '"' ? '"' : '<';
  if (xml.compare(pos, expected.size(), expected) != 0 || xml[pos + expected.size()] != closer) {
    return testing::AssertionFailure() << "input name was not markup-escaped in:\n" << xml;
  }
  if (xml.find("<InjectedMarker") != std::string::npos ||
      xml.find("</fileName><InjectedMarker") != std::string::npos) {
    return testing::AssertionFailure() << "injected markup parsed as an element in:\n" << xml;
  }
  return testing::AssertionSuccess();
}

class XmlFilenameInjectionTest : public testing::Test {
protected:
  static void SetUpTestSuite() {
    api_ = new TessBaseAPI();
    init_ok_ = api_->Init(TESSDATA_DIR, "eng", OEM_LSTM_ONLY) == 0;
    dir_ = MakeTempDir();
  }

  static void TearDownTestSuite() {
    delete api_;
    api_ = nullptr;
    if (!dir_.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(dir_, ec);
    }
  }

  void SetUp() override {
    ASSERT_TRUE(init_ok_) << "Init failed; eng.traineddata must be in " << TESSDATA_DIR;
    ASSERT_FALSE(dir_.empty());
    api_->Clear();
    api_->SetPageSegMode(PSM_RAW_LINE);
  }

  // Recognize a blank page and render it. The input name is whatever is set
  // on the api when the renderer runs.
  std::string Render(TessResultRenderer *renderer, const char *input_name) {
    Pix *pix = BlankImage();
    EXPECT_TRUE(pix != nullptr);
    api_->SetImage(pix);
    api_->SetSourceResolution(70);
    api_->SetInputName(input_name);
    EXPECT_EQ(0, api_->Recognize(nullptr));
    EXPECT_TRUE(renderer->happy());
    EXPECT_TRUE(renderer->BeginDocument("filename-injection"));
    EXPECT_TRUE(renderer->AddImage(api_));
    EXPECT_TRUE(renderer->EndDocument());
    pixDestroy(&pix);
    return ReadFile(std::string(dir_) + "/out." + renderer->file_extension());
  }

  static TessBaseAPI *api_;
  static bool init_ok_;
  static std::string dir_;
};

TessBaseAPI *XmlFilenameInjectionTest::api_ = nullptr;
bool XmlFilenameInjectionTest::init_ok_ = false;
std::string XmlFilenameInjectionTest::dir_;

TEST_F(XmlFilenameInjectionTest, AltoSetInputNameIsEscaped) {
  // Closes the fileName element and inserts a sibling element, then comments
  // out the rest of the document the renderer still writes.
  const char name[] = "scan&<>\"'</fileName><InjectedMarker id=\"alto\"/><!--";
  const std::string outbase = dir_ + "/out";
  TessAltoRenderer renderer(outbase.c_str());
  const std::string xml = Render(&renderer, name);
  EXPECT_TRUE(MarkupEscaped(xml, "<fileName>", MarkupEscape(name)));
}

TEST_F(XmlFilenameInjectionTest, AltoProcessPagesUsesImagePath) {
  // A single path component cannot contain '/'. Splitting the payload across
  // a directory boundary still yields "</fileName>" in the full path, which
  // is the string ProcessPages stores as the input name.
  const std::string parent = dir_ + "/scan&<>\"'";
  std::error_code ec;
  std::filesystem::create_directory(parent, ec);
  ASSERT_FALSE(ec);
  const std::string image = parent + "/fileName><InjectedMarker id=\"alto\"><!--.png";
  Pix *pix = BlankImage();
  ASSERT_TRUE(pix != nullptr);
  ASSERT_EQ(0, pixWrite(image.c_str(), pix, IFF_PNG)) << image;
  pixDestroy(&pix);

  const std::string outbase = dir_ + "/pages";
  TessAltoRenderer renderer(outbase.c_str());
  ASSERT_TRUE(renderer.happy());
  ASSERT_TRUE(api_->ProcessPages(image.c_str(), nullptr, 0, &renderer));

  const std::string xml = ReadFile(outbase + ".xml");
  EXPECT_TRUE(MarkupEscaped(xml, "<fileName>", MarkupEscape(image.c_str())));
}

TEST_F(XmlFilenameInjectionTest, PageInputNameIsEscapedInAttributes) {
  // URL prefix selects the externalRef attribute. Quotes break out of both
  // that attribute and imageFilename.
  const char name[] =
      "https://attacker.test/scan&<>\"'</fileName><InjectedMarker id=\"page\"/>";
  const std::string outbase = dir_ + "/out";
  TessPAGERenderer renderer(outbase.c_str());
  const std::string xml = Render(&renderer, name);
  const std::string expected = MarkupEscape(name);
  EXPECT_TRUE(MarkupEscaped(xml, "externalRef=\"", expected));
  EXPECT_TRUE(MarkupEscaped(xml, "imageFilename=\"", expected));
}

} // namespace
} // namespace tesseract
