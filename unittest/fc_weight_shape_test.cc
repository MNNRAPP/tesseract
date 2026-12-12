// Tests for mismatched fully connected and LSTM weight shapes.
//
// A model file stores the layer input and output counts in the network header
// and the weight-matrix dimensions in a separate record. These tests build
// that file with the real serializers, then change only the matrix record so
// the header counts no longer match the matrix. They pass only when loading
// rejects the model before a forward pass can use it.
//
// While the mismatch is accepted, the forward pass writes one output per
// weight row into a scratch buffer sized from the header output count, and
// reads one weight-row length from an input buffer sized from the header
// input count. The child process below runs that forward pass, so a check
// that does not cover the multiply still fails these tests.

#include "fullyconnected.h"
#include "imagedata.h"
#include "input.h"
#include "lstm.h"
#include "lstmrecognizer.h"
#include "networkio.h"
#include "series.h"
#include "stridemap.h"
#include "tessdatamanager.h"
#include "unicharset.h"

#include "gtest/gtest.h"

#include <allheaders.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tesseract {
namespace {

constexpr int kOverflowRows = 64;
constexpr int kOverflowInputs = 127;

uint32_t ReadU32(const std::vector<char> &bytes, size_t pos) {
  uint32_t value = 0;
  std::memcpy(&value, bytes.data() + pos, sizeof(value));
  return value;
}

// Byte length of Network::Serialize, which is the prefix of every layer.
size_t SkipNetworkHeader(const std::vector<char> &bytes, size_t pos) {
  pos += sizeof(int8_t); // NT_NONE marker
  uint32_t type_len = ReadU32(bytes, pos);
  pos += sizeof(type_len) + type_len;
  pos += sizeof(int8_t); // training
  pos += sizeof(int8_t); // needs_to_backprop
  pos += sizeof(int32_t); // network_flags
  pos += sizeof(int32_t); // ni
  pos += sizeof(int32_t); // no
  pos += sizeof(int32_t); // num_weights
  uint32_t name_len = ReadU32(bytes, pos);
  pos += sizeof(name_len) + name_len;
  return pos;
}

std::vector<char> SerializeNetwork(Network *network) {
  std::vector<char> bytes;
  TFile fp;
  fp.OpenWrite(&bytes);
  EXPECT_TRUE(network->Serialize(&fp));
  return bytes;
}

void InitFullyConnected(FullyConnected *fc, bool as_int) {
  TRand random;
  random.set_seed(1);
  fc->InitWeights(0.1f, &random);
  fc->SetEnableTraining(TS_DISABLED);
  if (as_int) {
    fc->ConvertToInt();
  }
}

std::vector<char> SerializeFullyConnected(NetworkType type, int ni, int no, bool as_int) {
  FullyConnected fc("fc", ni, no, type);
  InitFullyConnected(&fc, as_int);
  return SerializeNetwork(&fc);
}

// Keeps the header counts from `header` and substitutes the weight-matrix
// record from `weights`. Both must be serializations of the same layer name
// and type, so the header occupies the same number of bytes.
std::vector<char> SpliceWeightRecord(const std::vector<char> &header,
                                     const std::vector<char> &weights) {
  size_t header_weights = SkipNetworkHeader(header, 0);
  size_t donor_weights = SkipNetworkHeader(weights, 0);
  EXPECT_LT(header_weights, header.size());
  EXPECT_LT(donor_weights, weights.size());
  std::vector<char> spliced(header.begin(), header.begin() + header_weights);
  spliced.insert(spliced.end(), weights.begin() + donor_weights, weights.end());
  return spliced;
}

std::vector<char> MismatchedFullyConnected(NetworkType type, bool row_mismatch, bool as_int) {
  std::vector<char> header = SerializeFullyConnected(type, 1, 1, as_int);
  std::vector<char> donor;
  if (row_mismatch) {
    donor = SerializeFullyConnected(type, 1, kOverflowRows, as_int);
  } else {
    donor = SerializeFullyConnected(type, kOverflowInputs, 1, as_int);
  }
  return SpliceWeightRecord(header, donor);
}

// Integer SIMD reads a full input register past the declared input count.
// A copied network row keeps only its declared width, so the matched integer
// model uses a depth that already fills that register. Float multiplies read
// the declared count and can use a single input.
constexpr int kIntInputDepth = 32;

std::vector<char> MatchedSeriesBytes(bool as_int) {
  int inputs = as_int ? kIntInputDepth : 1;
  StaticShape shape;
  shape.SetShape(1, 1, 0, inputs);
  auto *input = new Input("in", shape);
  auto *fc = new FullyConnected("fc", inputs, 1, NT_LINEAR);
  InitFullyConnected(fc, false);
  auto series = std::make_unique<Series>("net");
  series->SetEnableTraining(TS_DISABLED);
  series->AddToStack(input);
  series->AddToStack(fc);
  if (as_int) {
    series->ConvertToInt();
  }
  return SerializeNetwork(series.get());
}

// Input layer, then the fully connected layer. StaticShape is five int32s.
size_t SeriesFullyConnectedWeights(const std::vector<char> &bytes) {
  size_t pos = SkipNetworkHeader(bytes, 0);
  pos += sizeof(uint32_t); // stack count
  pos = SkipNetworkHeader(bytes, pos);
  pos += 5 * sizeof(int32_t);
  return SkipNetworkHeader(bytes, pos);
}

std::vector<char> MismatchedSeries(bool row_mismatch, bool as_int) {
  int inputs = as_int ? kIntInputDepth : 1;
  std::vector<char> series = MatchedSeriesBytes(as_int);
  std::vector<char> donor = row_mismatch
                                ? SerializeFullyConnected(NT_LINEAR, inputs, kOverflowRows, as_int)
                                : SerializeFullyConnected(NT_LINEAR, kOverflowInputs, 1, as_int);
  size_t series_weights = SeriesFullyConnectedWeights(series);
  size_t donor_weights = SkipNetworkHeader(donor, 0);
  std::vector<char> spliced(series.begin(), series.begin() + series_weights);
  spliced.insert(spliced.end(), donor.begin() + donor_weights, donor.end());
  return spliced;
}

void AppendBytes(std::vector<char> *dst, const void *data, size_t size) {
  auto *bytes = static_cast<const char *>(data);
  dst->insert(dst->end(), bytes, bytes + size);
}

std::vector<char> RecognizerBytes(const std::vector<char> &network, bool as_int) {
  UNICHARSET unicharset;
  unicharset.unichar_insert("a");
  std::string charset;
  EXPECT_TRUE(unicharset.save_to_string(charset));
  std::vector<char> bytes = network;
  bytes.insert(bytes.end(), charset.begin(), charset.end());
  uint32_t empty = 0;
  AppendBytes(&bytes, &empty, sizeof(empty)); // network_str
  int32_t training_flags = as_int ? TF_INT_MODE : 0;
  int32_t zero = 0;
  float zerof = 0.0f;
  AppendBytes(&bytes, &training_flags, sizeof(training_flags));
  AppendBytes(&bytes, &zero, sizeof(zero)); // training_iteration
  AppendBytes(&bytes, &zero, sizeof(zero)); // sample_iteration
  AppendBytes(&bytes, &zero, sizeof(zero)); // null_char
  AppendBytes(&bytes, &zerof, sizeof(zerof)); // adam_beta
  AppendBytes(&bytes, &zerof, sizeof(zerof)); // learning_rate
  AppendBytes(&bytes, &zerof, sizeof(zerof)); // momentum
  return bytes;
}

bool LoadRecognizer(const std::vector<char> &lstm_component, LSTMRecognizer *recognizer) {
  TessdataManager mgr;
  mgr.OverwriteEntry(TESSDATA_LSTM, lstm_component.data(), lstm_component.size());
  return recognizer->Load(nullptr, "", &mgr);
}

void RecognizeTinyLine(LSTMRecognizer *recognizer) {
  Pix *pix = pixCreate(16, 8, 8);
  pixSetAll(pix);
  ImageData image(false, Image(pix));
  float scale = 1.0f;
  NetworkIO inputs;
  NetworkIO outputs;
  recognizer->RecognizeLine(image, 0.0f, false, false, false, &scale, &inputs, &outputs);
}

void ForwardTiny(Network *network, bool as_int, int features) {
  std::vector<std::pair<int, int>> shape{{1, 1}};
  StrideMap stride;
  stride.SetStride(shape);
  NetworkIO input;
  input.ResizeToMap(as_int, stride, features);
  input.Zero();
  NetworkIO output;
  NetworkScratch scratch;
  network->Forward(false, input, nullptr, &scratch, &output);
}

void ExpectMatrix(const std::vector<char> &bytes, size_t weight_at, int rows, int cols) {
  ASSERT_LT(weight_at + 1 + 2 * sizeof(int32_t), bytes.size());
  int32_t dim1 = 0;
  int32_t dim2 = 0;
  std::memcpy(&dim1, bytes.data() + weight_at + 1, sizeof(dim1));
  std::memcpy(&dim2, bytes.data() + weight_at + 1 + sizeof(dim1), sizeof(dim2));
  EXPECT_EQ(dim1, rows);
  EXPECT_EQ(dim2, cols);
}

void ExpectRejectedNetwork(const std::vector<char> &bytes, bool as_int, int features) {
  TFile fp;
  ASSERT_TRUE(fp.Open(bytes.data(), bytes.size()));
  std::unique_ptr<Network> network(Network::CreateFromFile(&fp));
  // Loading must fail before any forward use of the matrix. Running forward
  // when load still succeeds overflows the scratch buffer sized from the header.
  if (network != nullptr) {
    ForwardTiny(network.get(), as_int, features);
  }
  EXPECT_EQ(network, nullptr);
}

void ExpectRejectedRecognizer(const std::vector<char> &network, bool as_int) {
  LSTMRecognizer recognizer;
  bool loaded = LoadRecognizer(RecognizerBytes(network, as_int), &recognizer);
  if (loaded) {
    RecognizeTinyLine(&recognizer);
  }
  EXPECT_FALSE(loaded);
}

std::vector<char> SerializeLstm(int ni, int ns, int no, bool two_d, NetworkType type, bool as_int) {
  LSTM lstm("lstm", ni, ns, no, two_d, type);
  TRand random;
  random.set_seed(1);
  lstm.InitWeights(0.1f, &random);
  lstm.SetEnableTraining(TS_DISABLED);
  if (as_int) {
    lstm.ConvertToInt();
  }
  return SerializeNetwork(&lstm);
}

int LstmNa(int ni, int ns, int no, bool two_d, NetworkType type) {
  int na = ni + ns;
  if (two_d) {
    na += ns;
  }
  if (type == NT_LSTM_SOFTMAX) {
    na += no;
  } else if (type == NT_LSTM_SOFTMAX_ENCODED) {
    int nf = 0;
    int value = no;
    while (value > 1) {
      value >>= 1;
      ++nf;
    }
    if (no != (1 << nf)) {
      ++nf;
    }
    na += nf;
  }
  return na;
}

// Replaces one gate's weight record. Gates are stored sequentially and, for a
// network this helper builds, each gate has the same serialized size.
std::vector<char> SpliceLstmGate(const std::vector<char> &lstm, int gate_index, int gate_count,
                                 const std::vector<char> &donor_fc) {
  size_t weights = SkipNetworkHeader(lstm, 0) + sizeof(int32_t);
  size_t gate_bytes = lstm.size() - weights;
  EXPECT_EQ(gate_bytes % gate_count, 0u);
  size_t gate_size = gate_bytes / gate_count;
  size_t donor = SkipNetworkHeader(donor_fc, 0);
  std::vector<char> spliced(lstm.begin(), lstm.begin() + weights + gate_index * gate_size);
  spliced.insert(spliced.end(), donor_fc.begin() + donor, donor_fc.end());
  spliced.insert(spliced.end(), lstm.begin() + weights + (gate_index + 1) * gate_size, lstm.end());
  return spliced;
}

size_t WeightRecordSize(int rows, int cols, bool as_int) {
  std::vector<char> fc = SerializeFullyConnected(NT_LINEAR, cols - 1, rows, as_int);
  return fc.size() - SkipNetworkHeader(fc, 0);
}

// Replaces the built-in softmax layer that LSTM::Serialize writes after the
// gate records. `softmax_fc` is a complete FullyConnected serialization.
std::vector<char> SpliceLstmSoftmax(const std::vector<char> &lstm, int gate_rows, int gate_cols,
                                    int gate_count, bool as_int,
                                    const std::vector<char> &softmax_fc) {
  size_t weights = SkipNetworkHeader(lstm, 0) + sizeof(int32_t);
  size_t tail = weights + static_cast<size_t>(gate_count) * WeightRecordSize(gate_rows, gate_cols, as_int);
  EXPECT_LT(tail, lstm.size());
  std::vector<char> spliced(lstm.begin(), lstm.begin() + tail);
  spliced.insert(spliced.end(), softmax_fc.begin(), softmax_fc.end());
  return spliced;
}

} // namespace

TEST(FullyConnectedWeightShape, MatchedFloatForwardSucceeds) {
  std::vector<char> bytes = SerializeFullyConnected(NT_LINEAR, 1, 1, false);
  TFile fp;
  ASSERT_TRUE(fp.Open(bytes.data(), bytes.size()));
  std::unique_ptr<Network> network(Network::CreateFromFile(&fp));
  ASSERT_NE(network, nullptr);
  ForwardTiny(network.get(), false, 1);
  EXPECT_EQ(network->NumInputs(), 1);
  EXPECT_EQ(network->NumOutputs(), 1);
}

TEST(FullyConnectedWeightShape, MatchedTraineddataRecognizeLineSucceeds) {
  std::vector<char> bytes = RecognizerBytes(MatchedSeriesBytes(false), false);
  LSTMRecognizer recognizer;
  ASSERT_TRUE(LoadRecognizer(bytes, &recognizer));
  RecognizeTinyLine(&recognizer);
}

TEST(FullyConnectedWeightShape, MatchedIntTraineddataRecognizeLineSucceeds) {
  std::vector<char> bytes = RecognizerBytes(MatchedSeriesBytes(true), true);
  LSTMRecognizer recognizer;
  ASSERT_TRUE(LoadRecognizer(bytes, &recognizer));
  RecognizeTinyLine(&recognizer);
}

TEST(FullyConnectedWeightShape, RejectsMismatchedShapeOnLoad) {
  const NetworkType types[] = {NT_LINEAR,     NT_RELU,   NT_TANH,          NT_LOGISTIC,
                               NT_POSCLIP,    NT_SYMCLIP, NT_SOFTMAX,       NT_SOFTMAX_NO_CTC};
  for (bool as_int : {false, true}) {
    for (NetworkType type : types) {
      std::vector<char> rows = MismatchedFullyConnected(type, true, as_int);
      std::vector<char> cols = MismatchedFullyConnected(type, false, as_int);
      size_t weights = SkipNetworkHeader(rows, 0);
      ExpectMatrix(rows, weights, kOverflowRows, 2);
      ExpectMatrix(cols, weights, 1, kOverflowInputs + 1);
      ExpectRejectedNetwork(rows, as_int, 1);
      ExpectRejectedNetwork(cols, as_int, 1);
    }
  }
}

TEST(FullyConnectedWeightShape, TraineddataRecognizeLineRejectsMismatchedShape) {
  for (bool as_int : {false, true}) {
    for (bool row_mismatch : {true, false}) {
      ExpectRejectedRecognizer(MismatchedSeries(row_mismatch, as_int), as_int);
    }
  }
}

TEST(LstmWeightShape, RejectsMismatchedGateShape) {
  const int ni = 1;
  const int ns = 1;
  const int no = 1;
  for (bool as_int : {false, true}) {
    std::vector<char> lstm = SerializeLstm(ni, ns, no, false, NT_LSTM, as_int);
    int na = LstmNa(ni, ns, no, false, NT_LSTM);
    // GI is the second gate. Extra rows overflow the scratch line sized from
    // the cell-input gate. Extra columns read past the na_ input vector.
    std::vector<char> wide_rows =
        SpliceLstmGate(lstm, 1, 4, SerializeFullyConnected(NT_LINEAR, na, kOverflowRows, as_int));
    std::vector<char> wide_cols = SpliceLstmGate(
        lstm, 1, 4, SerializeFullyConnected(NT_LINEAR, kOverflowInputs, ns, as_int));
    ExpectRejectedNetwork(wide_rows, as_int, ni);
    ExpectRejectedNetwork(wide_cols, as_int, ni);
  }
}

TEST(LstmWeightShape, RejectsMismatched2dForgetGate) {
  std::vector<char> lstm = SerializeLstm(1, 1, 1, true, NT_LSTM, false);
  int na = LstmNa(1, 1, 1, true, NT_LSTM);
  // GFS is the fifth gate and only present for a 2-d LSTM.
  std::vector<char> wide = SpliceLstmGate(
      lstm, 4, 5, SerializeFullyConnected(NT_LINEAR, na, kOverflowRows, false));
  ExpectRejectedNetwork(wide, false, 1);
}

TEST(LstmWeightShape, RejectsMismatchedSoftmaxShape) {
  for (bool as_int : {false, true}) {
    std::vector<char> lstm = SerializeLstm(1, 1, 1, false, NT_LSTM_SOFTMAX, as_int);
    int na = LstmNa(1, 1, 1, false, NT_LSTM_SOFTMAX);
    auto named = [&](int ni, int no) {
      FullyConnected fc("LSTM Softmax", ni, no, NT_SOFTMAX);
      InitFullyConnected(&fc, as_int);
      return SerializeNetwork(&fc);
    };
    // Header counts stay at the LSTM state/output sizes. Only the matrix
    // record grows, which is what LSTM::Forward multiplies into a buffer
    // sized from the LSTM output count.
    std::vector<char> row_layer = SpliceWeightRecord(named(1, 1), named(1, kOverflowRows));
    std::vector<char> col_layer = SpliceWeightRecord(named(1, 1), named(kOverflowInputs, 1));
    ExpectRejectedNetwork(SpliceLstmSoftmax(lstm, 1, na + 1, 4, as_int, row_layer), as_int, 1);
    ExpectRejectedNetwork(SpliceLstmSoftmax(lstm, 1, na + 1, 4, as_int, col_layer), as_int, 1);
  }
}

} // namespace tesseract
