// Spec for the reconfig/maxpool/convolve scale checks.
// These tests fail while a traineddata file can carry a non-positive scale
// or a scale whose product with the input depth overflows int32, and then
// recognition divides by that scale or copies with it. They pass once model
// load rejects those values before any forward pass.

#include "convolve.h"
#include "gtest/gtest.h"
#include "imagedata.h"
#include "input.h"
#include "lstmrecognizer.h"
#include "maxpool.h"
#include "reconfig.h"
#include "series.h"
#include "tessdatamanager.h"
#include "unicharset.h"

#include <allheaders.h>

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <sys/wait.h>
#include <vector>

namespace tesseract {
namespace {

enum class LayerKind { kReconfig, kMaxpool, kConvolve };

// Child status when load rejects the model. That is the required fix.
constexpr int kRejected = 0;
// Child status when load accepted the model and recognition returned.
constexpr int kAccepted = 2;

// Builds a one-page traineddata whose LSTM component is a series of an input
// layer and one reconfig, maxpool, or convolve layer, then loads it the same
// way recognition does (TessdataManager::Init + LSTMRecognizer::Load) and, if
// load succeeds, recognizes a small image.
//
// x_scale/y_scale are the reconfig or maxpool scales. For convolve they are
// half_x/half_y.
int LoadAndRecognize(LayerKind kind, int32_t x_scale, int32_t y_scale, int depth,
                     const std::string &path) {
  const int height = 4;
  StaticShape shape;
  shape.SetShape(0, height, 0, depth);

  auto *series = new Series("net");
  series->SetEnableTraining(TS_DISABLED);
  series->AddToStack(new Input("in", shape));
  if (kind == LayerKind::kReconfig) {
    series->AddToStack(new Reconfig("reconfig", depth, x_scale, y_scale));
  } else if (kind == LayerKind::kMaxpool) {
    series->AddToStack(new Maxpool("maxpool", depth, x_scale, y_scale));
  } else {
    series->AddToStack(new Convolve("convolve", depth, x_scale, y_scale));
  }
  series->SetEnableTraining(TS_DISABLED);

  std::vector<char> lstm;
  {
    TFile fp;
    fp.OpenWrite(&lstm);
    if (!series->Serialize(&fp)) {
      delete series;
      return 4;
    }
    UNICHARSET unicharset;
    unicharset.unichar_insert("a");
    if (!unicharset.save_to_file(&fp)) {
      delete series;
      return 4;
    }
    std::string network_str = "reconfig-scale";
    int32_t training_flags = 0;
    int32_t training_iteration = 0;
    int32_t sample_iteration = 0;
    int32_t null_char = 0;
    float adam_beta = 0.0f;
    float learning_rate = 0.0f;
    float momentum = 0.0f;
    if (!fp.Serialize(network_str) || !fp.Serialize(&training_flags) ||
        !fp.Serialize(&training_iteration) || !fp.Serialize(&sample_iteration) ||
        !fp.Serialize(&null_char) || !fp.Serialize(&adam_beta) ||
        !fp.Serialize(&learning_rate) || !fp.Serialize(&momentum)) {
      delete series;
      return 4;
    }
  }
  delete series;

  TessdataManager writer;
  writer.OverwriteEntry(TESSDATA_LSTM, lstm.data(), static_cast<int>(lstm.size()));
  if (!writer.SaveFile(path.c_str(), nullptr)) {
    return 4;
  }

  // Same entry the API uses: open the traineddata file, then load the LSTM.
  TessdataManager mgr;
  if (!mgr.Init(path.c_str())) {
    return 5;
  }
  LSTMRecognizer recognizer;
  if (!recognizer.Load(nullptr, "", &mgr)) {
    return kRejected;
  }

  Image pix = pixCreate(8, 8, 8);
  ImageData image(false, pix);
  float scale_factor = 0.0f;
  NetworkIO inputs;
  NetworkIO outputs;
  bool recognized = recognizer.RecognizeLine(image, 0.0f, false, false, false, &scale_factor,
                                             &inputs, &outputs);
  return recognized ? kAccepted : 3;
}

void ExpectRejected(const char *name, LayerKind kind, int32_t x_scale, int32_t y_scale,
                    int depth) {
  const std::string path = std::string("/tmp/") + name + ".traineddata";
  unlink(path.c_str());
  const pid_t pid = fork();
  ASSERT_GE(pid, 0) << name;
  if (pid == 0) {
    alarm(5);
    const int code = LoadAndRecognize(kind, x_scale, y_scale, depth, path);
    unlink(path.c_str());
    _exit(code);
  }
  int status = 0;
  ASSERT_EQ(pid, waitpid(pid, &status, 0)) << name;
  unlink(path.c_str());
  if (WIFSIGNALED(status)) {
    FAIL() << name << " reached recognition and died with signal " << WTERMSIG(status)
           << "; model load must reject this scale before Forward";
  }
  ASSERT_TRUE(WIFEXITED(status)) << name;
  EXPECT_EQ(kRejected, WEXITSTATUS(status))
      << name << " status " << WEXITSTATUS(status)
      << " (0 = rejected at load, 2 = loaded and recognized, 3 = loaded but recognition returned)";
}

TEST(ReconfigScaleTest, PositiveScalesStillRecognize) {
  const std::string path = "/tmp/reconfig_scale_ok.traineddata";
  unlink(path.c_str());
  EXPECT_EQ(kAccepted, LoadAndRecognize(LayerKind::kReconfig, 2, 2, 1, path));
  unlink(path.c_str());
}

TEST(MaxpoolScaleTest, PositiveScalesStillRecognize) {
  const std::string path = "/tmp/maxpool_scale_ok.traineddata";
  unlink(path.c_str());
  EXPECT_EQ(kAccepted, LoadAndRecognize(LayerKind::kMaxpool, 2, 2, 1, path));
  unlink(path.c_str());
}

TEST(ConvolveScaleTest, PositiveWindowStillRecognizes) {
  const std::string path = "/tmp/convolve_scale_ok.traineddata";
  unlink(path.c_str());
  EXPECT_EQ(kAccepted, LoadAndRecognize(LayerKind::kConvolve, 0, 0, 1, path));
  unlink(path.c_str());
}

TEST(ReconfigScaleTest, ZeroXScaleIsRejected) {
  ExpectRejected("reconfig_zero_x", LayerKind::kReconfig, 0, 1, 1);
}

TEST(ReconfigScaleTest, ZeroYScaleIsRejected) {
  ExpectRejected("reconfig_zero_y", LayerKind::kReconfig, 1, 0, 1);
}

TEST(ReconfigScaleTest, NegativeScalesAreRejected) {
  ExpectRejected("reconfig_neg_x", LayerKind::kReconfig, -2, 2, 1);
  ExpectRejected("reconfig_neg_y", LayerKind::kReconfig, 2, -2, 1);
}

// 64 * 1 * 67108864 = 2^32, which wraps the output depth. x scale stays 1 so
// recognition does not reject the image as too narrow, then the copy uses the
// raw y scale.
TEST(ReconfigScaleTest, OverflowingProductIsRejected) {
  ExpectRejected("reconfig_overflow", LayerKind::kReconfig, 1, 67108864, 64);
}

TEST(MaxpoolScaleTest, ZeroScaleIsRejected) {
  ExpectRejected("maxpool_zero_y", LayerKind::kMaxpool, 1, 0, 1);
  ExpectRejected("maxpool_zero_x", LayerKind::kMaxpool, 0, 1, 1);
}

TEST(MaxpoolScaleTest, OverflowingScaleIsRejected) {
  ExpectRejected("maxpool_overflow", LayerKind::kMaxpool, 1, 67108864, 64);
}

// half_y = 16384 -> window 32769. 65536 * 32769 overflows the output depth
// used as the copy length.
TEST(ConvolveScaleTest, OverflowingWindowIsRejected) {
  ExpectRejected("convolve_overflow", LayerKind::kConvolve, 0, 16384, 65536);
}

} // namespace
} // namespace tesseract
