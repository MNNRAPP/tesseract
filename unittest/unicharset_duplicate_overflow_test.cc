// Tests for the unicharset loader writing past the character table when a
// traineddata file repeats a character. These tests fail while that overflow
// is present and pass once a duplicate line is ignored or the load is
// rejected without writing at an index past the table.
//
// Build the library and this binary with bounds checking so the overflow
// fails the test instead of becoming a silent corrupt write:
//   -D_GLIBCXX_ASSERTIONS -fsanitize=address -fno-omit-frame-pointer
// and link with -fsanitize=address.

#include "gtest/gtest.h"

#include "lstmrecognizer.h"
#include "tessdatamanager.h"
#include "tesseractclass.h"
#include "unicharset.h"

#include <cstdio>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

namespace tesseract {
namespace {

// One unicharset body line. properties_hex is consumed with std::hex.
std::string CharacterLine(const char *unichar, const char *properties_hex,
                          int width) {
  std::ostringstream line;
  line.imbue(std::locale::classic());
  line << unichar << ' ' << properties_hex << " 0,255,0,255," << width
       << ",0,0,0,0,0 Latin 0 0 0 " << unichar << '\n';
  return line.str();
}

std::string UnicharsetText(const std::vector<std::string> &lines) {
  std::string text = std::to_string(lines.size()) + "\n";
  for (const std::string &line : lines) {
    text += line;
  }
  return text;
}

// clear() drops the constructed characters but leaves the buffer allocated for
// the special characters the constructor inserted. One duplicate therefore
// lands in spare capacity. Repeating the character this many times forces the
// file index past that allocation.
constexpr int kRepeatsPastCapacity = 64;

std::string RepeatedCharacterText(const std::string &first,
                                  const std::string &duplicate) {
  std::vector<std::string> lines;
  lines.reserve(kRepeatsPastCapacity);
  lines.push_back(first);
  for (int i = 1; i < kRepeatsPastCapacity; ++i) {
    lines.push_back(duplicate);
  }
  return UnicharsetText(lines);
}

// Alpha, width 3. A repeated copy of this line must not change the stored
// character, and must not be written at the file's running index.
std::string AlphaLine(const char *unichar) {
  return CharacterLine(unichar, "1", 3);
}

// Digit, width 9. Used as the attacker-controlled duplicate of a character
// that was already inserted.
std::string DigitLine(const char *unichar) {
  return CharacterLine(unichar, "8", 9);
}

// Alpha, width 4. A distinct character that follows a duplicate.
std::string SecondAlphaLine(const char *unichar) {
  return CharacterLine(unichar, "1", 4);
}

bool LoadViaFile(const std::string &text, UNICHARSET *set) {
  FILE *fp = tmpfile();
  if (fp == nullptr) {
    return false;
  }
  const size_t wrote = fwrite(text.data(), 1, text.size(), fp);
  if (wrote != text.size()) {
    fclose(fp);
    return false;
  }
  rewind(fp);
  // Same wrapper training tools and load_from_file(const char*) use.
  const bool loaded = set->load_from_file(fp, false);
  fclose(fp);
  return loaded;
}

bool LoadViaTFile(const std::string &text, UNICHARSET *set) {
  TFile fp;
  fp.Open(text.data(), text.size());
  // Same wrapper TessdataManager components use.
  return set->load_from_file(&fp, false);
}

std::vector<char> TraineddataWith(TessdataType type, const std::string &text) {
  TessdataManager writer;
  writer.OverwriteEntry(type, text.data(), static_cast<int>(text.size()));
  std::vector<char> packed;
  writer.Serialize(&packed);
  return packed;
}

// The character that was actually inserted keeps the first line's properties.
// A duplicate line must not retarget those fields, and no id may be used
// outside the table the inserts created.
void ExpectFirstOccurrenceKept(const UNICHARSET &set, const char *unichar,
                               bool isalpha, int width) {
  ASSERT_TRUE(set.contains_unichar(unichar));
  const UNICHAR_ID id = set.unichar_to_id(unichar);
  ASSERT_NE(id, INVALID_UNICHAR_ID);
  ASSERT_LT(static_cast<size_t>(id), set.size());
  EXPECT_EQ(set.get_isalpha(id), isalpha);
  EXPECT_FALSE(set.get_isdigit(id));
  float got_width = -1.0f;
  float got_sd = -1.0f;
  set.get_width_stats(id, &got_width, &got_sd);
  EXPECT_FLOAT_EQ(got_width, static_cast<float>(width));
}

// Accept either a rejected file or a load that ignored duplicates. Both must
// leave every stored character inside the table, with first-seen properties.
void ExpectDuplicateHandled(const UNICHARSET &set, bool loaded,
                            const char *first, const char *second) {
  if (set.contains_unichar(first)) {
    ExpectFirstOccurrenceKept(set, first, true, 3);
  } else {
    EXPECT_FALSE(loaded);
  }
  if (second != nullptr && set.contains_unichar(second)) {
    const UNICHAR_ID id = set.unichar_to_id(second);
    ASSERT_LT(static_cast<size_t>(id), set.size());
    // A later distinct character may be omitted when the loader stops at the
    // duplicate. If it was stored, it keeps its own line, not the duplicate's.
    EXPECT_TRUE(set.get_isalpha(id));
    EXPECT_FALSE(set.get_isdigit(id));
    float got_width = -1.0f;
    float got_sd = -1.0f;
    set.get_width_stats(id, &got_width, &got_sd);
    EXPECT_FLOAT_EQ(got_width, 4.0f);
  }
  // Two source characters, one of them repeated, cannot grow a third slot.
  EXPECT_LE(set.size(), 2u);
}

TEST(UnicharsetDuplicateOverflowTest, DistinctCharactersLoad) {
  const std::string text =
      UnicharsetText({AlphaLine("A"), SecondAlphaLine("B")});
  UNICHARSET from_file;
  ASSERT_TRUE(LoadViaFile(text, &from_file));
  EXPECT_EQ(from_file.size(), 2u);
  ExpectFirstOccurrenceKept(from_file, "A", true, 3);
  ExpectFirstOccurrenceKept(from_file, "B", true, 4);

  UNICHARSET from_tfile;
  ASSERT_TRUE(LoadViaTFile(text, &from_tfile));
  EXPECT_EQ(from_tfile.size(), 2u);
  ExpectFirstOccurrenceKept(from_tfile, "A", true, 3);
  ExpectFirstOccurrenceKept(from_tfile, "B", true, 4);
}

TEST(UnicharsetDuplicateOverflowTest, RepeatedCharacterFileAndTFile) {
  // Header count is far above the number of inserted characters. Each
  // repeated line carries different property fields and does not grow the
  // table, so the file index walks off the allocation.
  const std::string text = RepeatedCharacterText(AlphaLine("A"), DigitLine("A"));

  UNICHARSET from_file;
  const bool file_loaded = LoadViaFile(text, &from_file);
  ExpectDuplicateHandled(from_file, file_loaded, "A", nullptr);

  UNICHARSET from_tfile;
  const bool tfile_loaded = LoadViaTFile(text, &from_tfile);
  ExpectDuplicateHandled(from_tfile, tfile_loaded, "A", nullptr);
}

TEST(UnicharsetDuplicateOverflowTest, DuplicateThenAnotherCharacter) {
  // A distinct character follows enough duplicates to pass the allocation.
  // Stopping when the file index leaves the table leaves B unloaded. Writing
  // at the file index walks off the allocation before B is stored.
  std::vector<std::string> lines;
  lines.reserve(kRepeatsPastCapacity + 1);
  lines.push_back(AlphaLine("A"));
  for (int i = 1; i < kRepeatsPastCapacity; ++i) {
    lines.push_back(DigitLine("A"));
  }
  lines.push_back(SecondAlphaLine("B"));
  const std::string text = UnicharsetText(lines);

  UNICHARSET from_file;
  const bool file_loaded = LoadViaFile(text, &from_file);
  ExpectDuplicateHandled(from_file, file_loaded, "A", "B");

  UNICHARSET from_tfile;
  const bool tfile_loaded = LoadViaTFile(text, &from_tfile);
  ExpectDuplicateHandled(from_tfile, tfile_loaded, "A", "B");
}

TEST(UnicharsetDuplicateOverflowTest, RepeatedNullBecomesOneSpace) {
  // "NULL" is stored as a space. Further NULL lines are duplicate inserts.
  const std::string text = RepeatedCharacterText(CharacterLine("NULL", "1", 3),
                                                 CharacterLine("NULL", "8", 9));
  UNICHARSET set;
  const bool loaded = LoadViaTFile(text, &set);
  if (set.contains_unichar(" ")) {
    ExpectFirstOccurrenceKept(set, " ", true, 3);
  } else {
    EXPECT_FALSE(loaded);
  }
  EXPECT_LE(set.size(), 1u);
}

TEST(UnicharsetDuplicateOverflowTest, LegacyTraineddataLanguageLoad) {
  const std::string text =
      RepeatedCharacterText(AlphaLine("A"), DigitLine("A"));
  const std::vector<char> packed =
      TraineddataWith(TESSDATA_UNICHARSET, text);
  ASSERT_FALSE(packed.empty());

  TessdataManager mgr;
  ASSERT_TRUE(mgr.LoadMemBuffer("dup.traineddata", packed.data(),
                                static_cast<int>(packed.size())));
  ASSERT_TRUE(mgr.IsComponentAvailable(TESSDATA_UNICHARSET));

  // init_tesseract_lang_data is what TessBaseAPI::Init calls for a language.
  // OEM_TESSERACT_ONLY takes the legacy unicharset component.
  Tesseract tess;
  const bool loaded = tess.init_tesseract_lang_data(
      "", "dup", OEM_TESSERACT_ONLY, nullptr, 0, nullptr, nullptr, false, &mgr);
  ExpectDuplicateHandled(tess.unicharset, loaded, "A", "B");
}

TEST(UnicharsetDuplicateOverflowTest, LstmUnicharsetComponent) {
  const std::string text =
      RepeatedCharacterText(AlphaLine("A"), DigitLine("A"));
  const std::vector<char> packed =
      TraineddataWith(TESSDATA_LSTM_UNICHARSET, text);
  ASSERT_FALSE(packed.empty());

  TessdataManager mgr;
  ASSERT_TRUE(mgr.LoadMemBuffer("dup.traineddata", packed.data(),
                                static_cast<int>(packed.size())));
  ASSERT_TRUE(mgr.IsComponentAvailable(TESSDATA_LSTM_UNICHARSET));

  // LoadCharsets is what LSTMRecognizer::DeSerialize calls when the LSTM
  // unicharset is a separate traineddata component.
  LSTMRecognizer recognizer;
  const bool loaded = recognizer.LoadCharsets(&mgr);
  ExpectDuplicateHandled(recognizer.GetUnicharset(), loaded, "A", "B");
}

}  // namespace
}  // namespace tesseract
