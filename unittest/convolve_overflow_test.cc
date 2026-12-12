// Tests for overflowing convolution and reconfig sizes.
//
// These tests fail while the vulnerability is present: a crafted traineddata
// component loads, then the layer writes past the output row. They pass once
// loading that component is rejected (or the stored depth is the true depth
// and the forward/backward passes stay inside it).

#include "lstmrecognizer.h"

#include "convolve.h"
#include "helpers.h"
#include "include_gunit.h"
#include "input.h"
#include "network.h"
#include "networkio.h"
#include "reconfig.h"
#include "serialis.h"
#include "series.h"
#include "stridemap.h"
#include "tessdatamanager.h"

#include <allheaders.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

// 1431655766 * 3 = 2^32 + 2. The product does not fit in a signed 32-bit
// output count; a wrapping multiply stores 2.
constexpr int kOverflowInputs = 1431655766;
constexpr int kScale = 3;
constexpr int kHalfX = 1; // 2 * half + 1 == kScale
constexpr int kHalfY = 0;
constexpr int64_t kTrueDepth = static_cast<int64_t>(kOverflowInputs) * kScale;

static_assert(kHalfX * 2 + 1 == kScale, "kernel width");
static_assert(kTrueDepth == (int64_t{1} << 32) + 2, "product wraps to 2");

// A recognizer subclass so the test can run the same Forward the recognizer
// uses after DeSerialize, without the beam search that follows it.
class LoadedRecognizer : public tesseract::LSTMRecognizer {
public:
  using LSTMRecognizer::DeSerialize;
  tesseract::Network *loaded_network() const {
    return network_;
  }
};

// Special codes must occupy ids 0..2 or UNICHARSET::get_fragment asserts.
const char kUnicharset[] = "3\n"
                           "NULL 0 NULL\n"
                           "Joined 0 NULL\n"
                           "|Broken|0|1 0 NULL\n";

std::vector<char> SerializeNetwork(tesseract::Network *network) {
  std::vector<char> data;
  tesseract::TFile writer;
  writer.OpenWrite(&data);
  EXPECT_TRUE(network->Serialize(&writer));
  // Fields LSTMRecognizer::DeSerialize reads after the network.
  std::string spec = "overflow";
  int32_t zero = 0;
  float zerof = 0.0f;
  EXPECT_TRUE(writer.Serialize(spec));
  EXPECT_TRUE(writer.Serialize(&zero)); // training_flags_
  EXPECT_TRUE(writer.Serialize(&zero)); // training_iteration_
  EXPECT_TRUE(writer.Serialize(&zero)); // sample_iteration_
  EXPECT_TRUE(writer.Serialize(&zero)); // null_char_
  EXPECT_TRUE(writer.Serialize(&zerof)); // adam_beta_
  EXPECT_TRUE(writer.Serialize(&zerof)); // learning_rate_
  EXPECT_TRUE(writer.Serialize(&zerof)); // momentum_
  return data;
}

// Input depth 1, followed by a layer whose input count is `layer_inputs`.
// The two counts that Plumbing::AddToStack compares are equal, so the series
// check does not reject the file.
std::vector<char> SerializeConvolveSeries(int layer_inputs, int half_x, int half_y) {
  tesseract::Series series("ocr");
  series.AddToStack(new tesseract::Input("in", 1, layer_inputs));
  series.AddToStack(new tesseract::Convolve("conv", layer_inputs, half_x, half_y));
  return SerializeNetwork(&series);
}

std::vector<char> SerializeReconfigSeries(int layer_inputs, int x_scale, int y_scale) {
  tesseract::Series series("ocr");
  series.AddToStack(new tesseract::Input("in", 1, layer_inputs));
  series.AddToStack(new tesseract::Reconfig("re", layer_inputs, x_scale, y_scale));
  return SerializeNetwork(&series);
}

std::unique_ptr<LoadedRecognizer> LoadTraineddata(const std::vector<char> &lstm) {
  tesseract::TessdataManager writer;
  writer.OverwriteEntry(tesseract::TESSDATA_LSTM, lstm.data(), static_cast<int>(lstm.size()));
  writer.OverwriteEntry(tesseract::TESSDATA_LSTM_UNICHARSET, kUnicharset,
                        static_cast<int>(sizeof(kUnicharset) - 1));
  const char recoder[] = "x";
  writer.OverwriteEntry(tesseract::TESSDATA_LSTM_RECODER, recoder, 1);
  std::vector<char> trained;
  writer.Serialize(&trained);

  auto mgr = std::make_unique<tesseract::TessdataManager>();
  if (!mgr->LoadMemBuffer("crafted.traineddata", trained.data(),
                          static_cast<int>(trained.size()))) {
    return nullptr;
  }
  tesseract::TFile fp;
  if (!mgr->GetComponent(tesseract::TESSDATA_LSTM, &fp)) {
    return nullptr;
  }
  auto recognizer = std::make_unique<LoadedRecognizer>();
  // Keep mgr alive for the duration of DeSerialize. Components are copied
  // into the recognizer, so mgr can die afterwards.
  if (!recognizer->DeSerialize(mgr.get(), &fp)) {
    return nullptr;
  }
  return recognizer;
}

tesseract::NetworkIO OneRowInput(int width, int features) {
  tesseract::NetworkIO input;
  tesseract::StrideMap map;
  map.SetStride({{1, width}});
  input.ResizeToMap(false, map, features);
  return input;
}

// Runs `body` in a child. Returns true when the child exits 0.
// A signal (the overflowing write) makes the caller fail the test.
bool ChildExitsCleanly(const std::function<void()> &body) {
  pid_t pid = fork();
  if (pid < 0) {
    ADD_FAILURE() << "fork failed";
    return false;
  }
  if (pid == 0) {
    alarm(15);
    body();
    _exit(0);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) {
    ADD_FAILURE() << "waitpid failed";
    return false;
  }
  if (WIFSIGNALED(status)) {
    ADD_FAILURE() << "layer pass died with signal " << WTERMSIG(status)
                  << " (out-of-bounds access while the overflowing size is loaded)";
    return false;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    ADD_FAILURE() << "layer pass exited " << status;
    return false;
  }
  return true;
}

} // namespace

// A normal odd kernel still loads and its forward pass stays in range.
TEST(ConvolveOverflowTest, BenignKernelLoadsAndForwards) {
  constexpr int kInputs = 2;
  constexpr int kHalf = 1; // 3x3, depth 18, fits in int32
  auto recognizer = LoadTraineddata(SerializeConvolveSeries(kInputs, kHalf, kHalf));
  ASSERT_NE(recognizer, nullptr);
  tesseract::Network *network = recognizer->loaded_network();
  ASSERT_NE(network, nullptr);
  EXPECT_EQ(network->NumOutputs(), kInputs * 3 * 3);

  tesseract::NetworkIO input = OneRowInput(1, 1);
  tesseract::NetworkScratch scratch;
  tesseract::NetworkIO output;
  network->Forward(false, input, nullptr, &scratch, &output);
  EXPECT_EQ(output.NumFeatures(), kInputs * 3 * 3);
}

// Convolution radii from a traineddata file: the signed 32-bit product of
// input depth and kernel area wraps, Forward sizes the row from that wrapped
// count, and Randomize/CopyTimeStepGeneral walk the true kernel.
TEST(ConvolveOverflowTest, WrappedConvolutionDepthIsNotWritten) {
  auto recognizer =
      LoadTraineddata(SerializeConvolveSeries(kOverflowInputs, kHalfX, kHalfY));
  if (recognizer == nullptr) {
    // Fixed loader rejects the component.
    return;
  }
  tesseract::Network *network = recognizer->loaded_network();
  ASSERT_NE(network, nullptr);
  // The true depth does not fit in the stored output count. A wrapping
  // 32-bit multiply stores 2.
  EXPECT_EQ(network->NumOutputs(), 2);
  EXPECT_NE(static_cast<int64_t>(network->NumOutputs()), kTrueDepth);

  tesseract::NetworkIO input = OneRowInput(1, 1);
  bool clean = ChildExitsCleanly([&]() {
    tesseract::NetworkScratch scratch;
    tesseract::NetworkIO output;
    // Same call LSTMRecognizer::RecognizeLine makes after the image is packed.
    network->Forward(false, input, nullptr, &scratch, &output);
  });
  if (clean) {
    FAIL() << "forward returned for a convolution whose true depth " << kTrueDepth
           << " does not fit in the stored output count " << network->NumOutputs();
  }
}

// Backward reads the in-image kernel tap at an offset based on the radii,
// not on the wrapped output count.
TEST(ConvolveOverflowTest, WrappedConvolutionBackwardStaysInRange) {
  auto recognizer =
      LoadTraineddata(SerializeConvolveSeries(kOverflowInputs, kHalfX, kHalfY));
  if (recognizer == nullptr) {
    return;
  }
  tesseract::Network *network = recognizer->loaded_network();
  ASSERT_NE(network, nullptr);
  tesseract::NetworkIO fwd = OneRowInput(1, network->NumOutputs() > 0 ? network->NumOutputs() : 1);
  bool clean = ChildExitsCleanly([&]() {
    tesseract::NetworkScratch scratch;
    tesseract::NetworkIO back;
    network->Backward(false, fwd, &scratch, &back);
  });
  if (clean) {
    FAIL() << "backward returned for a convolution whose true depth does not fit";
  }
}

// Reconfig uses the same unchecked product and copies that window with
// CopyTimeStepGeneral. A 3-wide row is enough for the first in-image tile.
TEST(ConvolveOverflowTest, WrappedReconfigDepthIsNotWritten) {
  auto recognizer = LoadTraineddata(SerializeReconfigSeries(kOverflowInputs, kScale, 1));
  if (recognizer == nullptr) {
    return;
  }
  tesseract::Network *network = recognizer->loaded_network();
  ASSERT_NE(network, nullptr);
  EXPECT_EQ(network->NumOutputs(), 2);
  EXPECT_NE(static_cast<int64_t>(network->NumOutputs()), kTrueDepth);

  // Width kScale so the scaled map still has one output timestep and the
  // source x offsets 0..kScale-1 are inside the image. Feature depth stays
  // at the image depth (1), which is what PreparePixInput produces.
  tesseract::NetworkIO input = OneRowInput(kScale, 1);
  bool clean = ChildExitsCleanly([&]() {
    tesseract::NetworkScratch scratch;
    tesseract::NetworkIO output;
    network->Forward(false, input, nullptr, &scratch, &output);
    tesseract::NetworkIO back;
    network->Backward(false, output, &scratch, &back);
  });
  if (clean) {
    FAIL() << "reconfig forward returned for true depth " << kTrueDepth
           << " stored as " << network->NumOutputs();
  }
}
