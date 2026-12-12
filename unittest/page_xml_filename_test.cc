// SPDX-License-Identifier: Apache-2.0
// Spec for XML escaping of the input name in PAGE (and ALTO) output.
// These tests fail while the name is copied into the document unescaped.

#include <gtest/gtest.h>

#include <allheaders.h>
#include <tesseract/baseapi.h>
#include <tesseract/renderer.h>

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

std::string TessdataDir() {
  if (const char *from_env = std::getenv("PAGE_XML_TEST_TESSDATA")) {
    return from_env;
  }
#ifdef TESSDATA_DIR
  return TESSDATA_DIR;
#else
  return "tessdata";
#endif
}

std::string ReadFile(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Decode XML character data. Raw '<' or '&' is rejected: both break markup.
bool DecodeXmlText(const std::string &in, std::string *out, std::string *error) {
  out->clear();
  for (size_t i = 0; i < in.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(in[i]);
    if (c == '<') {
      *error = "unescaped '<' in XML text";
      return false;
    }
    if (c != '&') {
      out->push_back(static_cast<char>(c));
      continue;
    }
    const size_t semi = in.find(';', i + 1);
    if (semi == std::string::npos) {
      *error = "unterminated character reference";
      return false;
    }
    const std::string ref = in.substr(i + 1, semi - (i + 1));
    char decoded = 0;
    bool ok = true;
    if (ref == "lt") {
      decoded = '<';
    } else if (ref == "gt") {
      decoded = '>';
    } else if (ref == "amp") {
      decoded = '&';
    } else if (ref == "quot") {
      decoded = '"';
    } else if (ref == "apos") {
      decoded = '\'';
    } else if (!ref.empty() && ref[0] == '#') {
      unsigned long code = 0;
      if (ref.size() > 1 && (ref[1] == 'x' || ref[1] == 'X')) {
        if (ref.size() == 2) {
          ok = false;
        } else {
          for (size_t k = 2; k < ref.size(); ++k) {
            const char h = ref[k];
            if (!std::isxdigit(static_cast<unsigned char>(h))) {
              ok = false;
              break;
            }
          }
          if (ok) {
            code = std::strtoul(ref.c_str() + 2, nullptr, 16);
          }
        }
      } else {
        if (ref.size() == 1) {
          ok = false;
        } else {
          for (size_t k = 1; k < ref.size(); ++k) {
            if (!std::isdigit(static_cast<unsigned char>(ref[k]))) {
              ok = false;
              break;
            }
          }
          if (ok) {
            code = std::strtoul(ref.c_str() + 1, nullptr, 10);
          }
        }
      }
      if (!ok || code == 0 || code > 0x10FFFF) {
        *error = "bad numeric character reference &" + ref + ";";
        return false;
      }
      if (code > 0x7F) {
        *error = "test decoder only accepts ASCII character references";
        return false;
      }
      decoded = static_cast<char>(code);
    } else {
      *error = "unknown character reference &" + ref + ";";
      return false;
    }
    out->push_back(decoded);
    i = semi;
  }
  return true;
}

// Pull every double-quoted occurrence of attr="...". Entities stay intact
// until decoded, so a quote inside a value cannot end the attribute.
bool ExtractAttrValues(const std::string &xml, const std::string &attr,
                       std::vector<std::string> *values, std::string *error) {
  values->clear();
  const std::string key = attr + "=\"";
  size_t pos = 0;
  while ((pos = xml.find(key, pos)) != std::string::npos) {
    size_t i = pos + key.size();
    const size_t start = i;
    while (i < xml.size() && xml[i] != '"') {
      if (xml[i] == '&') {
        const size_t semi = xml.find(';', i + 1);
        if (semi == std::string::npos) {
          *error = "unterminated character reference in " + attr;
          return false;
        }
        i = semi + 1;
        continue;
      }
      ++i;
    }
    if (i >= xml.size()) {
      *error = "unclosed attribute " + attr;
      return false;
    }
    std::string decoded;
    if (!DecodeXmlText(xml.substr(start, i - start), &decoded, error)) {
      return false;
    }
    values->push_back(decoded);
    pos = i + 1;
  }
  return true;
}

void ExpectSingleAttr(const std::string &xml, const std::string &attr,
                      const std::string &expected) {
  std::string error;
  std::vector<std::string> values;
  ASSERT_TRUE(ExtractAttrValues(xml, attr, &values, &error)) << error << "\n" << xml;
  ASSERT_EQ(values.size(), 1u) << attr << " count in:\n" << xml;
  EXPECT_EQ(values[0], expected) << attr << " in:\n" << xml;
  EXPECT_EQ(xml.find("<Injected"), std::string::npos) << xml;
}

void ExpectAttrAbsent(const std::string &xml, const std::string &attr) {
  std::string error;
  std::vector<std::string> values;
  ASSERT_TRUE(ExtractAttrValues(xml, attr, &values, &error)) << error << "\n" << xml;
  EXPECT_TRUE(values.empty()) << attr << " unexpectedly present in:\n" << xml;
}

void ExpectFileNameElement(const std::string &xml, const std::string &expected) {
  const std::string open = "<fileName>";
  const size_t pos = xml.find(open);
  ASSERT_NE(pos, std::string::npos) << xml;
  size_t i = pos + open.size();
  std::string decoded;
  std::string error;
  if (xml.compare(i, 9, "<![CDATA[") == 0) {
    i += 9;
    const size_t end = xml.find("]]>", i);
    ASSERT_NE(end, std::string::npos) << xml;
    decoded = xml.substr(i, end - i);
    i = end + 3;
  } else {
    const size_t lt = xml.find('<', i);
    ASSERT_NE(lt, std::string::npos) << xml;
    ASSERT_EQ(xml.compare(lt, 11, "</fileName>"), 0)
        << "fileName element was closed by other markup:\n"
        << xml.substr(pos, 200);
    ASSERT_TRUE(DecodeXmlText(xml.substr(i, lt - i), &decoded, &error)) << error << "\n" << xml;
    i = lt + 11;
  }
  EXPECT_EQ(decoded, expected) << xml;
  EXPECT_EQ(xml.find("<Injected"), std::string::npos) << xml;
  // The name is written once, as element text, not repeated in a later tag.
  EXPECT_EQ(xml.find(open, i), std::string::npos) << xml;
}

std::string RenderWith(tesseract::TessResultRenderer *renderer, tesseract::TessBaseAPI *api,
                       const std::string &output_path) {
  {
    // Destructor closes the output file.
    std::unique_ptr<tesseract::TessResultRenderer> owned(renderer);
    EXPECT_TRUE(owned->happy()) << output_path;
    EXPECT_TRUE(owned->BeginDocument("page-xml-filename"));
    EXPECT_TRUE(owned->AddImage(api));
    EXPECT_TRUE(owned->EndDocument());
  }
  return ReadFile(output_path);
}

class PageXmlFilenameTest : public testing::Test {
protected:
  static void SetUpTestSuite() {
    char tmpl[] = "/tmp/tesspagexmlXXXXXX";
    ASSERT_NE(mkdtemp(tmpl), nullptr);
    dir_ = tmpl;
    // Quote closes imageFilename and adds an attribute a parser will accept.
    image_path_ = dir_ + "/scan\" injected=\"controlled.png";
    // The slash in "</fileName>" is a real directory separator, so this path
    // exists on disk and still contains the markup when written out as text.
    alto_path_ = dir_ + "/a</fileName><Injected marker=\"1\"/><fileName>b.png";
    std::filesystem::create_directories(std::filesystem::path(alto_path_).parent_path());
    Pix *pix = pixCreate(80, 40, 8);
    ASSERT_NE(pix, nullptr);
    pixSetAllGray(pix, 255);
    ASSERT_EQ(pixWrite(image_path_.c_str(), pix, IFF_PNG), 0);
    ASSERT_EQ(pixWrite(alto_path_.c_str(), pix, IFF_PNG), 0);
    pixDestroy(&pix);

    list_path_ = dir_ + "/images.txt";
    {
      std::ofstream list(list_path_);
      list << image_path_ << "\n";
    }

    api_ = new tesseract::TessBaseAPI();
    ASSERT_EQ(api_->Init(TessdataDir().c_str(), "eng", tesseract::OEM_LSTM_ONLY), 0)
        << "Init failed for tessdata at " << TessdataDir();
    api_->SetPageSegMode(tesseract::PSM_AUTO);
  }

  static void TearDownTestSuite() {
    delete api_;
    api_ = nullptr;
    if (!dir_.empty()) {
      std::filesystem::remove_all(dir_);
    }
  }

  static std::string dir_;
  static std::string image_path_;
  static std::string alto_path_;
  static std::string list_path_;
  static tesseract::TessBaseAPI *api_;
};

std::string PageXmlFilenameTest::dir_;
std::string PageXmlFilenameTest::image_path_;
std::string PageXmlFilenameTest::alto_path_;
std::string PageXmlFilenameTest::list_path_;
tesseract::TessBaseAPI *PageXmlFilenameTest::api_ = nullptr;

TEST_F(PageXmlFilenameTest, ProcessPagesEscapesImageFilename) {
  const std::string outbase = dir_ + "/direct";
  tesseract::TessPAGERenderer renderer(outbase.c_str());
  ASSERT_TRUE(renderer.happy());
  ASSERT_TRUE(api_->ProcessPages(image_path_.c_str(), nullptr, 0, &renderer));
  const std::string xml = ReadFile(outbase + ".page.xml");
  ASSERT_NE(xml.find("<PcGts"), std::string::npos) << xml;
  ExpectSingleAttr(xml, "imageFilename", image_path_);
  ExpectAttrAbsent(xml, "injected");
  ExpectAttrAbsent(xml, "externalRef");
  ExpectSingleAttr(xml, "imageWidth", "80");
  ExpectSingleAttr(xml, "imageHeight", "40");
}

TEST_F(PageXmlFilenameTest, FileListSuppliesUnescapedName) {
  const std::string outbase = dir_ + "/fromlist";
  tesseract::TessPAGERenderer renderer(outbase.c_str());
  ASSERT_TRUE(renderer.happy());
  ASSERT_TRUE(api_->ProcessPages(list_path_.c_str(), nullptr, 0, &renderer));
  const std::string xml = ReadFile(outbase + ".page.xml");
  ExpectSingleAttr(xml, "imageFilename", image_path_);
  ExpectAttrAbsent(xml, "injected");
  ExpectAttrAbsent(xml, "externalRef");
}

TEST_F(PageXmlFilenameTest, UrlSchemesEscapeImageFilenameAndExternalRef) {
  // ProcessPages above already recognized the image. The URL is only a name:
  // AddImageHandler reads it again when it writes externalRef and imageFilename.
  const char *schemes[] = {"http", "https", "ftp", "ssh"};
  for (const char *scheme : schemes) {
    const std::string name =
        std::string(scheme) + "://scan.example/a.png\" injected=\"controlled";
    api_->SetInputName(name.c_str());
    const std::string outbase = dir_ + "/url-" + scheme;
    const std::string xml =
        RenderWith(new tesseract::TessPAGERenderer(outbase.c_str()), api_, outbase + ".page.xml");
    SCOPED_TRACE(name);
    ExpectSingleAttr(xml, "imageFilename", name);
    ExpectSingleAttr(xml, "externalRef", name);
    ExpectAttrAbsent(xml, "injected");
  }
}

TEST_F(PageXmlFilenameTest, PageElementBreakoutIsEscaped) {
  // This name is not a filesystem path. SetInputName is the public API
  // ProcessPages uses after it reads a local file or a downloaded URL.
  const std::string name = "http://scan.example/x\"><Injected marker=\"1\"/>";
  api_->SetInputName(name.c_str());
  const std::string outbase = dir_ + "/element";
  const std::string xml =
      RenderWith(new tesseract::TessPAGERenderer(outbase.c_str()), api_, outbase + ".page.xml");
  ExpectSingleAttr(xml, "imageFilename", name);
  ExpectSingleAttr(xml, "externalRef", name);
  EXPECT_EQ(xml.find("<Injected"), std::string::npos) << xml;
}

TEST_F(PageXmlFilenameTest, AltoFileNameElementIsEscaped) {
  const std::string outbase = dir_ + "/alto";
  tesseract::TessAltoRenderer renderer(outbase.c_str());
  ASSERT_TRUE(renderer.happy());
  ASSERT_TRUE(api_->ProcessPages(alto_path_.c_str(), nullptr, 0, &renderer));
  const std::string xml = ReadFile(outbase + ".xml");
  ASSERT_NE(xml.find("<alto"), std::string::npos) << xml;
  ExpectFileNameElement(xml, alto_path_);
}

}  // namespace
