// Glue of the high-level flow target: the shared support header, nominal
// records, source-owned module headers, the typed DUT and the generated
// simulation main.
//
// One Step of the generated model is one clock cycle over two-state values.
// Events and the final result follow the hardware runner's records, so both
// targets produce comparable traces.
#include "FinalEmitFlow.h"
#include "FlowEmitContext.h"
#include "FinalCppNames.h"
#include "FinalSourceMap.h"
#include "HardwareEmitCommon.h"
#include "pycircuit/Dialect/ACIR/SourceUnitValidation.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
namespace acir::compiler {
namespace {

// Runtime support shared by every generated module.
constexpr llvm::StringLiteral flowSupport = R"pyc(#pragma once
#include <gfsim/bits.h>
#include <gfsim/flow/SimModule.h>
#include <gfsim/flow/SimQueue.h>
#include <gfsim/flow/SimSystem.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using pyc_bit = gfsim::Bits<1>;
template <class T, std::size_t N> using pyc_table = std::array<T, N>;

// Visit two-state leaves in the packed port layout order, high bits first.
template <unsigned W, class Visitor>
void pyc_for_each_bits(gfsim::Bits<W> &bits, Visitor &visit) {
  visit(bits);
}
template <class T, std::size_t N, class Visitor>
void pyc_for_each_bits(pyc_table<T, N> &table, Visitor &visit) {
  for (auto &element : table)
    pyc_for_each_bits(element, visit);
}

template <unsigned W>
constexpr gfsim::Bits<W> pyc_bits(std::uint64_t value) {
  // Parentheses select the word constructor; braces would pick the
  // non-constexpr initializer-list constructor.
  return gfsim::Bits<W>(value);
}

inline constexpr pyc_bit pyc_true = pyc_bits<1>(1);
inline constexpr pyc_bit pyc_false = pyc_bits<1>(0);

// A literal wider than 64 bits, given as its high then its low word.
template <unsigned W>
gfsim::Bits<W> pyc_bits_wide(std::uint64_t high, std::uint64_t low) {
  static_assert(W > 64 && W <= 128, "pyc_bits_wide needs a width of 65..128");
  gfsim::Bits<W> result{};
  result.setWord(0, low);
  result.setWord(1, high);
  return result;
}

inline pyc_bit pyc_bool(bool value) { return pyc_bit{value ? 1u : 0u}; }
inline pyc_bit pyc_or(pyc_bit a, pyc_bit b) { return a | b; }

// The transaction of the Rule being evaluated. A queue or a memory stages
// into it, once per resource, the journal that resource had when this Rule
// first touched it; a Rule that fails restores all of them, whichever
// instance owns the resource, and a Rule that fires keeps them all.
class pyc_flow_tx {
public:
  pyc_flow_tx() : previous_(current_) { current_ = this; }
  pyc_flow_tx(const pyc_flow_tx &) = delete;
  pyc_flow_tx &operator=(const pyc_flow_tx &) = delete;
  ~pyc_flow_tx() { current_ = previous_; }
  static pyc_flow_tx *current() { return current_; }
  // `undo` restores the journal the resource had before this Rule's first
  // staging into it; it is recorded once per resource.
  void touch(const void *resource, std::function<void()> undo) {
    if (std::find(resources_.begin(), resources_.end(), resource) !=
        resources_.end())
      return;
    resources_.push_back(resource);
    undo_.push_back(std::move(undo));
  }
  void rollback() {
    for (auto it = undo_.rbegin(); it != undo_.rend(); ++it)
      (*it)();
    undo_.clear();
    resources_.clear();
  }

private:
  static thread_local pyc_flow_tx *current_;
  pyc_flow_tx *previous_ = nullptr;
  std::vector<const void *> resources_;
  std::vector<std::function<void()>> undo_;
};
inline thread_local pyc_flow_tx *pyc_flow_tx::current_ = nullptr;

// One verified pyCircuit FIFO. Work reads the committed SimQueue and stages
// a transfer. The owning module commits only after the whole-step checks.
template <class T> class pyc_flow_fifo {
public:
  pyc_flow_fifo(std::string name, std::uint32_t depth, bool downstreamPop)
      : queue_(std::move(name)), downstreamPop_(downstreamPop) {
    queue_.InitMaxSize(depth);
    queue_.Setlatency(1);
  }

  pyc_bit local_capacity() const { return pyc_bool(!queue_.Full()); }
  pyc_bit valid() const { return pyc_bool(!queue_.Empty()); }
  const T &data() const {
    static const T empty{};
    return queue_.Empty() ? empty : queue_.Peek();
  }
  // Input ready is a free slot after this edge, counting the transfers that
  // land on it: the pushes Rules and methods staged, and under downstream_pop
  // the pops that free a slot. local_occupancy credits no pop.
  pyc_bit ready(pyc_bit outReady) const {
    return pyc_bool(room(outReady.toBool()));
  }

  // prepare latches the bound sides of this Work() round. Whether the input
  // lands waits for commit, when every staged transfer of the step is known.
  void prepare(pyc_bit reset, pyc_bit inValid, const T &data, pyc_bit outReady) {
    reset_ = reset.toBool();
    outReady_ = !reset_ && outReady.toBool();
    pop_ = outReady_ && !queue_.Empty();
    inValid_ = !reset_ && inValid.toBool();
    if (!inValid_)
      return;
    if (push_)
      *push_ = data;
    else
      push_ = std::make_shared<T>(data);
  }

  void commit() {
    if (reset_) {
      reset();
      return;
    }
    // Every pop lands before every push: a full FIFO replaces its head at
    // this edge whichever side takes it, and the bound input only lands
    // when a slot is left for it. Credit served the passes; the commit
    // counts real transfers only.
    creditPops_ = 0;
    const bool push = inValid_ && room(outReady_);
    if (pop_)
      queue_.Pop();
    while (stagedPops_ > 0 && !queue_.Empty())
      queue_.Pop(), --stagedPops_;
    if (push)
      queue_.Write(Wrap(*push_));
    for (const T &staged : stagedPushes_)
      queue_.Write(Wrap(staged));
    queue_.Work();
    pop_ = false;
    inValid_ = false;
    stagedPops_ = 0;
    stagedPushes_.clear();
  }

  // One staged transfer from an ordered body: push queues the payload and
  // pop removes the head, both applied by commit on this cycle's edge.
  // The Rule being evaluated owns every transfer its body and the Methods
  // it calls stage, whatever instance holds the queue: a Rule that fails
  // restores the journal of each queue it touched, and transfers that
  // other Rules or the parent staged stay.
  // The bound output side and the staged transfers share one pop port.
  bool tx_pop_ok() const {
    return queue_.Size() > stagedPops_ + (pop_ ? 1u : 0u);
  }
  // A refused push is remembered for the pass: a pop staged later in the
  // pass can make room for it only in the next one.
  bool tx_push_ok() {
    const bool left = room(outReady_);
    if (!left)
      pushRefused_ = true;
    return left;
  }
  void stage_push(const T &data) {
    touch();
    stagedPushes_.push_back(data);
  }
  void stage_pop() {
    touch();
    ++stagedPops_;
  }
  // A push may spend a pop that another transaction stages later in the
  // step. The root evaluates the step in passes: each pass credits the pops
  // that survived the previous one, and a pass whose credited pops did not
  // all happen overflows. A pass without credit never overflows.
  bool tx_overflow() const {
    uint32_t pops = stagedPops_ + (pop_ ? 1u : 0u);
    if (pops > queue_.Size())
      pops = queue_.Size();
    return queue_.Size() + queue_.SizeW() - pops + stagedPushes_.size() >
           (uint32_t)queue_.MaxSize();
  }
  // The pops that survived this pass become the next pass's credit;
  // the journal is only cleared once the next pass is certain.
  void tx_credit_pops() { creditPops_ = stagedPops_; }
  void tx_clear_journal() {
    stagedPops_ = 0;
    stagedPushes_.clear();
    pushRefused_ = false;
  }
  void tx_drop_credits() { creditPops_ = 0; }
  // True when this pass refused a push and staged, after that, a pop the
  // credit did not know: the next pass may admit more than this one did.
  // Every continued pass stages one pop more, so the passes end.
  bool tx_progress() const { return pushRefused_ && stagedPops_ > creditPops_; }

  void reset() {
    queue_.Reset();
    push_.reset();
    pop_ = reset_ = false;
    inValid_ = outReady_ = false;
    stagedPops_ = 0;
    stagedPushes_.clear();
    creditPops_ = 0;
    pushRefused_ = false;
  }

private:
  // The Rule being evaluated records, once per queue, the journal this
  // queue had when the Rule first staged into it.
  void touch() {
    if (pyc_flow_tx *tx = pyc_flow_tx::current())
      tx->touch(this, [this, pops = stagedPops_, pushes = stagedPushes_.size()] {
        stagedPops_ = pops;
        stagedPushes_.resize(pushes);
      });
  }
  // True when one more element fits after this edge. The staged pushes take
  // their slots first; only a downstream_pop FIFO spends a pop that lands on
  // this edge, from the bound output side, a credited or a staged transfer.
  bool room(bool outReady) const {
    uint32_t pops = downstreamPop_
                        ? stagedPops_ + creditPops_ +
                              (outReady && !queue_.Empty() ? 1u : 0u)
                        : 0u;
    if (pops > queue_.Size())
      pops = queue_.Size();
    return queue_.Size() + queue_.SizeW() - pops + stagedPushes_.size() <
           (uint32_t)queue_.MaxSize();
  }
  using Packet = typename gfsim::flow::SimQueue<T>::Packet;
  static Packet Wrap(const T &data) {
    if constexpr (std::is_same_v<Packet, T>)
      return data;
    else
      return std::make_shared<typename Packet::element_type>(data);
  }

  gfsim::flow::SimQueue<T> queue_;
  bool downstreamPop_;
  std::shared_ptr<T> push_;
  bool pop_ = false;
  bool reset_ = false;
  bool inValid_ = false;
  bool outReady_ = false;
  uint32_t stagedPops_ = 0;
  std::vector<T> stagedPushes_;
  uint32_t creditPops_ = 0;
  bool pushRefused_ = false;
};

// One synchronous memory. Work stages the accesses of ordered bodies; the
// owning module commits them on the edge, a write after the read it feeds.
// A response outlives its request by two idle edges: the first retains it,
// the second invalidates it after Work. Reset drops the response, keeps the
// RAM. An out-of-range read returns zero and an out-of-range write is void.
template <class T> class pyc_flow_memory {
public:
  pyc_flow_memory(std::string name, std::uint32_t depth)
      : name_(std::move(name)), depth_(depth), storage_(depth, T{}) {}

  // One access per port per step: a second one inhibits its Rule.
  bool tx_request_ok() const { return !request_; }
  void stage_request(std::uint64_t address) {
    touch();
    request_ = true;
    address_ = address;
  }
  bool tx_write_ok() const { return !write_; }
  void stage_write(std::uint64_t address, const T &data) {
    touch();
    write_ = true;
    writeAddress_ = address;
    writeData_ = data;
  }
  // A reached result without a response inhibits its Rule.
  bool tx_result_ok() const { return valid_; }
  const T &result() const { return response_; }
  // A byte memory reads the committed storage as it stands.
  const T &read(std::uint64_t address) const {
    static const T zero{};
    return address < depth_ ? storage_[address] : zero;
  }

  void commit() {
    if (request_) {
      response_ = read(address_);
      valid_ = true;
      idle_ = 0;
    } else if (valid_ && ++idle_ >= 2) {
      valid_ = false;
    }
    if (write_ && writeAddress_ < depth_)
      storage_[writeAddress_] = writeData_;
    clear();
  }

  // The Rule being evaluated scopes its accesses like its queue transfers.
  void tx_clear_journal() { clear(); }

  void reset() {
    valid_ = false;
    idle_ = 0;
    clear();
  }

private:
  // The Rule records, once per memory, the accesses this memory had when
  // the Rule first staged into it.
  void touch() {
    if (pyc_flow_tx *tx = pyc_flow_tx::current())
      tx->touch(this, [this, request = request_, write = write_] {
        request_ = request;
        write_ = write;
      });
  }
  void clear() {
    request_ = write_ = false;
  }
  std::string name_;
  std::uint32_t depth_;
  std::vector<T> storage_;
  T response_{};
  T writeData_{};
  std::uint64_t address_ = 0, writeAddress_ = 0;
  bool valid_ = false;
  unsigned idle_ = 0;
  bool request_ = false, write_ = false;
};

// select: the first value when the condition is true.
template <class T> T pyc_choose(pyc_bit condition, T whenTrue, T whenFalse) {
  return condition.toBool() ? whenTrue : whenFalse;
}

// Two-state comparisons. case_eq is equality here: no value is X or Z.
template <unsigned W>
pyc_bit pyc_eq(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return gfsim::eq(a, b);
}
template <unsigned W>
pyc_bit pyc_ne(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return ~gfsim::eq(a, b);
}
template <unsigned W>
pyc_bit pyc_ult(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return gfsim::ult(a, b);
}
template <unsigned W>
pyc_bit pyc_ule(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return ~gfsim::ult(b, a);
}
template <unsigned W>
pyc_bit pyc_ugt(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return gfsim::ult(b, a);
}
template <unsigned W>
pyc_bit pyc_uge(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return ~gfsim::ult(a, b);
}
template <unsigned W>
pyc_bit pyc_slt(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return pyc_bool(gfsim::slt(a, b));
}
template <unsigned W>
pyc_bit pyc_sle(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return pyc_bool(!gfsim::slt(b, a));
}
template <unsigned W>
pyc_bit pyc_sgt(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return pyc_bool(gfsim::slt(b, a));
}
template <unsigned W>
pyc_bit pyc_sge(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return pyc_bool(!gfsim::slt(a, b));
}

// A shift count of Width or more saturates exactly like the runtime helpers.
template <unsigned W> unsigned pyc_shift_amount(gfsim::Bits<W> amount) {
  if constexpr (W > 64)
    if (gfsim::extract<W - 64>(amount, 64) != gfsim::Bits<W - 64>{})
      return W;
  const std::uint64_t low = amount.value();
  return low >= W ? W : static_cast<unsigned>(low);
}
template <unsigned W>
gfsim::Bits<W> pyc_shl(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return gfsim::shl<W>(a, pyc_shift_amount(b));
}
template <unsigned W>
gfsim::Bits<W> pyc_lshr(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return gfsim::lshr<W>(a, pyc_shift_amount(b));
}
template <unsigned W>
gfsim::Bits<W> pyc_ashr(gfsim::Bits<W> a, gfsim::Bits<W> b) {
  return gfsim::ashr<W>(a, pyc_shift_amount(b));
}

// One observation descriptor, in the runner protocol's field order.
struct pyc_flow_observation {
  std::uint32_t stableOrdinal;
  std::string_view kind;
  std::string_view instance;
  std::string_view registration;
  std::string_view site;
  std::string_view specJson;
  bool hasValue;
  std::string_view reportName;
  std::uint32_t groupIndex;
  std::uint32_t groupSize;
};

struct pyc_flow_event {
  std::uint32_t ordinal;
  bool boolean;
  std::uint64_t bits;
};

// The first source check that failed in a step.
struct pyc_flow_failure {
  std::string message;
  std::string instance;
  std::string source;
  std::string checkId;
};

// Publication state shared by every module of one model.
struct pyc_flow_sink {
  std::vector<pyc_flow_event> staged;
  pyc_flow_failure failure;
  bool failed = false;
};

// Base of every generated module. Work() stages events; Xfer() publishes
// them only after the whole model committed the step.
class pyc_flow_module : public gfsim::flow::SimModule {
public:
  using gfsim::flow::SimModule::SimModule;

  void pyc_bind(pyc_flow_sink *sink, std::string instance,
                std::uint64_t observationBase) {
    pyc_sink_ = sink;
    pyc_instance_ = std::move(instance);
    pyc_observation_base_ = observationBase;
  }
  template <unsigned W>
  void pyc_stage_bits(std::uint64_t ordinal, gfsim::Bits<W> value,
                      bool active) {
    static_assert(W <= 64, "flow observations carry at most 64 bits");
    if (active)
      pyc_events_.push_back({static_cast<std::uint32_t>(ordinal), W == 1,
                             gfsim::zext<64>(value).value()});
  }
  // Work() opens a step or one round of a parent that settles its children.
  // Nothing from an earlier run counts, so the last run decides.
  void pyc_begin_round() {
    pyc_events_.clear();
    pyc_failed_ = false;
  }
  // Records the first source check that failed in this Work(), like the
  // hardware target, which stops at the first failing check.
  void pyc_fail(std::string_view message, std::string_view source,
                std::string_view checkId) {
    if (pyc_failed_)
      return;
    pyc_failure_.message = std::string(message);
    pyc_failure_.source = std::string(source);
    pyc_failure_.checkId = std::string(checkId);
    pyc_failed_ = true;
  }
  // Moves the pending failure of this whole subtree into the shared sink.
  // The root calls it in Xfer() before anything commits: this module first,
  // then its children in instance order, and only the first one is kept.
  void pyc_publish_failure() {
    if (pyc_failed_ && pyc_sink_ != nullptr && !pyc_sink_->failed) {
      pyc_sink_->failed = true;
      pyc_sink_->failure = {pyc_failure_.message, pyc_instance_,
                            pyc_failure_.source, pyc_failure_.checkId};
    }
    for (const auto &child : Submodules())
      static_cast<pyc_flow_module *>(child.get())->pyc_publish_failure();
  }
  // True once any module's source check failed in the current step.
  bool pyc_failed() const {
    return pyc_sink_ != nullptr && pyc_sink_->failed;
  }
  void pyc_commit_events() {
    if (pyc_sink_ != nullptr)
      pyc_sink_->staged.insert(pyc_sink_->staged.end(), pyc_events_.begin(),
                               pyc_events_.end());
  }
  std::vector<pyc_flow_event> pyc_events_;

protected:
  pyc_flow_sink *pyc_sink_ = nullptr;
  std::string pyc_instance_;
  std::uint64_t pyc_observation_base_ = 0;
  // The first failure of this module's current Work(), awaiting publication.
  pyc_flow_failure pyc_failure_;
  bool pyc_failed_ = false;
};
)pyc";

// Generated main of a closed System: one step per clock cycle.
constexpr llvm::StringLiteral flowSimulationMain = R"pyc(#include "pycircuit_system.hpp"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr char pyc_slash = R"(\)"[0];

// The runtime runner's JSON string escaping.
std::string pyc_quote(std::string_view value) {
  constexpr std::string_view hex = "0123456789abcdef";
  std::string text(1, '"');
  for (unsigned char character : value) {
    if (character == '"' || character == pyc_slash)
      text += pyc_slash;
    if (character >= 0x20) {
      text += static_cast<char>(character);
      continue;
    }
    text += pyc_slash;
    switch (character) {
    case 0x08:
      text += 'b';
      break;
    case 0x09:
      text += 't';
      break;
    case 0x0a:
      text += 'n';
      break;
    case 0x0c:
      text += 'f';
      break;
    case 0x0d:
      text += 'r';
      break;
    default:
      text += 'u';
      text += '0';
      text += '0';
      text += hex[character >> 4];
      text += hex[character & 15];
    }
  }
  text += '"';
  return text;
}

std::string pyc_member(std::string_view name, std::string_view raw) {
  return pyc_quote(name) + ":" + std::string(raw);
}

std::string pyc_number(std::uint64_t value) {
  return pyc_quote(std::to_string(value));
}

std::string pyc_statistic(const char *name, const char *kind,
                          std::uint64_t value, std::uint64_t time) {
  std::string text = "{";
  text += pyc_member("buckets", "[]") + "," + pyc_member("count", "0") + "," +
          pyc_member("kind", pyc_quote(kind));
  text += "," +
          pyc_member("last_update",
                     "{" + pyc_member("delta", "0") + "," +
                         pyc_member("time", std::to_string(time)) + "}");
  text += "," + pyc_member("maximum", "0") + "," +
          pyc_member("minimum", "0") + "," + pyc_member("name", pyc_quote(name));
  text += "," + pyc_member("object_path", pyc_quote("@runtime")) + "," +
          pyc_member("sum", "0") + "," +
          pyc_member("value", std::to_string(value));
  return text + "}";
}

bool pyc_cycles(std::string_view text, std::uint64_t &value) {
  if (text.empty())
    return false;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value);
  return result.ec == std::errc{} &&
         result.ptr == text.data() + text.size() && value > 0 &&
         value <= 4611686018427387903ULL;
}

// One cycle's observations as runner event records, grouped and ordered by
// descriptor. An inactive group produces no record.
void pyc_write_events(std::FILE *sink,
                      std::span<const pyc_flow_observation> metadata,
                      std::vector<pyc_flow_event> events,
                      std::uint64_t cycle) {
  std::stable_sort(events.begin(), events.end(),
                   [](const pyc_flow_event &lhs, const pyc_flow_event &rhs) {
                     return lhs.ordinal < rhs.ordinal;
                   });
  for (std::size_t begin = 0; begin < metadata.size();) {
    const pyc_flow_observation &first = metadata[begin];
    const std::size_t count = first.groupSize;
    if (count == 0 || count > metadata.size() - begin)
      break;
    bool active = false;
    std::string values;
    for (std::size_t lane = 0; lane < count; ++lane) {
      const pyc_flow_observation &entry = metadata[begin + lane];
      if (!entry.hasValue)
        continue;
      const auto found = std::find_if(
          events.begin(), events.end(), [&](const pyc_flow_event &event) {
            return event.ordinal == entry.stableOrdinal;
          });
      if (found == events.end())
        continue;
      active = true;
      const std::string value =
          found->boolean ? pyc_member("kind", pyc_quote("bool")) + "," +
                               pyc_member("value",
                                          found->bits ? "true" : "false")
                         : pyc_member("kind", pyc_quote("integer")) + "," +
                               pyc_member("value", pyc_number(found->bits));
      if (!values.empty())
        values += ',';
      values += "{" + value + "}";
    }
    if (active) {
      std::string record = "{";
      record += pyc_member("kind", pyc_quote(first.kind)) + ",";
      record += pyc_member("instance", pyc_quote(first.instance)) + ",";
      record += pyc_member("registration", pyc_quote(first.registration)) +
                ",";
      record += pyc_member("site", pyc_quote(first.site)) + ",";
      record += pyc_member("evaluation_epoch", pyc_number(cycle - 1)) + ",";
      record += pyc_member("commit_epoch", pyc_number(cycle)) + ",";
      record += pyc_member("spec", first.specJson) + ",";
      record += pyc_member("values", "[" + values + "]");
      record += "}\n";
      std::fwrite(record.data(), 1, record.size(), sink);
    }
    begin += count;
  }
  std::fflush(sink);
}
} // namespace

int main(int argc, char **argv) {
  std::uint64_t cycles = 10;
  const char *eventsPath = nullptr;
  for (int index = 1; index < argc; ++index) {
    const std::string_view option = argv[index];
    if (option == "--cycles" && index + 1 < argc &&
        pyc_cycles(argv[++index], cycles))
      continue;
    if (option == "--events" && index + 1 < argc) {
      eventsPath = argv[++index];
      continue;
    }
    std::fputs("usage: pycircuit_system [--cycles N] [--events PATH|-]\n",
               stderr);
    return 2;
  }
  std::FILE *events = stdout;
  if (eventsPath != nullptr && std::string_view(eventsPath) != "-") {
    // Like the runtime runner, the event sink must be a new regular file.
    events = std::fopen(eventsPath, "wx");
    if (events == nullptr) {
      std::fputs("pycircuit_system: events path must be a new regular file\n",
                 stderr);
      return 2;
    }
  }
  const std::span<const pyc_flow_observation> metadata =
      pyc_observation_metadata();
  pyc_dut dut;
  std::string_view status = "TERMINATED";
  std::string error = "null";
  std::uint64_t committed = 0;
  for (std::uint64_t cycle = 1; cycle <= cycles; ++cycle) {
    if (!dut.step()) {
      // A failed cycle commits nothing: like the runtime runner, it is not
      // counted and publishes no observation.
      committed = cycle - 1;
      status = "FAILED";
      const pyc_flow_failure &failure = dut.failure();
      error = "{" +
              pyc_member("code", pyc_quote("source_check_failed")) + "," +
              pyc_member("message", pyc_quote(failure.message)) + "," +
              pyc_member("phase", pyc_quote("check")) + "," +
              pyc_member("instance", failure.instance.empty()
                                         ? std::string("null")
                                         : pyc_quote(failure.instance)) +
              "," + pyc_member("source", failure.source) + "," +
              pyc_member("check_id", failure.checkId) + "}";
      break;
    }
    committed = dut.system().Cycles();
    pyc_write_events(events, metadata, dut.take_events(), committed);
  }
  const std::string statistics =
      "[" + pyc_statistic("cycles", "counter", committed, committed) + "," +
      pyc_statistic("stop_reason", "gauge", 0, 0) + "]";
  std::string result = "{";
  result += pyc_member("kind", pyc_quote("result")) + "," +
            pyc_member("status", pyc_quote(status)) + "," +
            pyc_member("epoch_time", pyc_number(committed)) + "," +
            pyc_member("statistics", statistics) + "," +
            pyc_member("error", error) + "," +
            pyc_member("reset_semantics", pyc_quote(pyc_reset_semantics)) +
            "}\n";
  std::fwrite(result.data(), 1, result.size(), events);
  std::fflush(events);
  if (events != stdout)
    std::fclose(events);
  return status == "FAILED" ? 1 : 0;
}
)pyc";

// Nominal records are plain C++ aggregates of gfsim::Bits.
LogicalResult emitEnum(FlowEmitContext &context, ac::EnumOp declaration,
                       llvm::raw_ostream &out) {
  auto name = context.qualifiedName(declaration.getSymName(), declaration);
  if (failed(name))
    return failure();
  llvm::SmallVector<StringRef> parts;
  StringRef(*name).split(parts, "::");
  for (std::size_t index = 0; index + 1 < parts.size(); ++index)
    out << "namespace " << parts[index] << " {\n";
  out << "struct " << parts.back() << " {\n  gfsim::Bits<"
      << declaration.getWidth().getCanonicalValue() << "> code{};\n"
      << "  bool operator==(const struct " << parts.back()
      << " &) const = default;\n"
      << "};\n";
  out << "template <class Visitor>\nvoid pyc_for_each_bits(" << parts.back()
      << " &value, Visitor &visit) { visit(value.code); }\n";
  for (std::size_t index = 0; index + 1 < parts.size(); ++index)
    out << "}\n";
  return success();
}

LogicalResult emitRecord(FlowEmitContext &context, ac::StructOp record,
                         llvm::raw_ostream &out,
                         llvm::DenseSet<Operation *> &done) {
  if (done.contains(record))
    return success();
  for (auto raw : record.getFields()) {
    auto field = cast<DictionaryAttr>(raw);
    auto nested =
        dyn_cast<ac::StructType>(field.getAs<TypeAttr>("type").getValue());
    if (!nested)
      continue;
    auto declaration = context.analysis.lookupStruct(nested);
    if (!declaration || failed(emitRecord(context, declaration, out, done)))
      return failure();
  }
  done.insert(record);
  auto name = context.qualifiedName(record.getSymName(), record);
  if (failed(name))
    return failure();
  llvm::SmallVector<StringRef> parts;
  StringRef(*name).split(parts, "::");
  for (std::size_t index = 0; index + 1 < parts.size(); ++index)
    out << "namespace " << parts[index] << " {\n";
  out << "struct " << parts.back() << " {\n";
  SmallVector<std::string> members;
  for (auto raw : record.getFields()) {
    auto field = cast<DictionaryAttr>(raw);
    auto fieldType = context.type(field.getAs<TypeAttr>("type").getValue(),
                                  record);
    auto member = legalizeIdentifier(
        field.getAs<StringAttr>("name").getValue(),
        [&] { return record.emitOpError(); });
    if (failed(fieldType) || failed(member))
      return failure();
    out << "  " << *fieldType << ' ' << *member << "{};\n";
    members.push_back(std::move(*member));
  }
  out << "  bool operator==(const struct " << parts.back()
      << " &) const = default;\n"
      << "};\ntemplate <class Visitor>\nvoid pyc_for_each_bits(" << parts.back()
      << " &value, Visitor &visit) {\n  using ::pyc_for_each_bits;\n";
  for (const auto &member : members)
    out << "  pyc_for_each_bits(value." << member << ", visit);\n";
  out << "}\n";
  for (std::size_t index = 0; index + 1 < parts.size(); ++index)
    out << "}\n";
  return success();
}

// The typed DUT of a root definition.
LogicalResult emitDut(FlowEmitContext &context, llvm::raw_ostream &out) {
  const FlowDefinition &root = context.rootDefinition();
  out << "inline constexpr std::string_view pyc_reset_semantics = \""
      << (ac::getHardwareResetSemantics(context.package).value_or(
              ac::HardwareResetSemantics::Strict) ==
                  ac::HardwareResetSemantics::IfOne
              ? "if_one"
              : "strict")
      << "\";\n"
      << "class pyc_dut final {\npublic:\n  struct Inputs {\n";
  for (auto [index, member] : llvm::enumerate(root.inputMembers))
    if (!member.empty())
      out << "    " << root.inputTypes[index] << ' ' << member << "{};\n";
  out << "  };\n  struct Outputs {\n";
  for (auto [type, member] : llvm::zip(root.outputTypes, root.outputMembers))
    out << "    " << type << ' ' << member << "{};\n";
  out << "  };\n"
      << "  pyc_dut() : root_(std::make_shared<pyc_root>(\"root\", &system_)) "
         "{\n"
      << "    root_->pyc_bind(&sink_, \"root\", 0);\n"
      << "    system_.AddModule(root_);\n"
      << "    system_.Build();\n"
      << "  }\n"
      << "  pyc_dut(const pyc_dut &) = delete;\n"
      << "  pyc_dut &operator=(const pyc_dut &) = delete;\n"
      << "  // Control-thread access only, between steps.\n"
      << "  void drive(const Inputs &inputs) {\n";
  for (auto [index, member] : llvm::enumerate(root.inputMembers))
    if (!member.empty())
      out << "    root_->" << member << " = inputs." << member << ";\n";
  out << "  }\n  Outputs sample() const { return {";
  llvm::interleaveComma(
      root.outputMembers, out,
      [&](const std::string &member) { out << "root_->" << member; });
  out << "}; }\n";
  if (context.committedState)
    out << "  const auto &committed_state() const { return "
           "root_->pyc_committed_state(); }\n";
  out << "  // Evaluate without stepping or publishing observations.\n"
       << "  bool evaluate(bool check) {\n"
       << "    root_->Work();\n"
       << "    if (check) root_->pyc_publish_failure();\n"
       << "    return !check || !failed();\n"
       << "  }\n"
       << "  // One Work/Xfer step is one clock cycle. False means a source\n"
      << "  // check failed and nothing committed.\n"
      << "  bool step() {\n    system_.Step();\n    return !failed();\n  }\n"
      << "  bool failed() const { return sink_.failed; }\n"
      << "  const pyc_flow_failure &failure() const { return sink_.failure; "
         "}\n"
      << "  std::vector<pyc_flow_event> take_events() {\n"
      << "    return std::exchange(sink_.staged, {});\n"
      << "  }\n"
      << "  gfsim::flow::SimSystem &system() { return system_; }\n\n"
      << "private:\n  gfsim::flow::SimSystem system_;\n"
      << "  pyc_flow_sink sink_;\n"
      << "  std::shared_ptr<pyc_root> root_;\n};\n";
  return success();
}
} // namespace

llvm::StringRef flowSupportText() { return flowSupport; }
llvm::StringRef flowSimulationMainText() { return flowSimulationMain; }

FailureOr<FinalCppSourceParts>
emitFlowSourceParts(ModuleOp routed, ac::HardwareAnalysis &analysis) {
  FlowEmitContext context(routed, analysis);
  if (failed(context.prepare()))
    return failure();
  const FlowDefinition &root = context.rootDefinition();
  auto emitError = [&] { return routed.emitOpError(); };
  auto units = ac::collectFinalSourceUnits(routed, emitError);
  if (failed(units))
    return failure();
  FinalCppSourceParts parts;
  parts.rootCppName = root.type;
  parts.rootHeaderPath = context.rootNames().header;
  if (context.committedState) {
    auto portMap = context.hardware.rootPortMap(/*rtl=*/false);
    if (failed(portMap))
      return failure();
    parts.portMap = std::move(*portMap);
  }
  parts.simulationConfig =
      "{\"deadlock_window\":null,\"max_domain_cycles\":{},"
      "\"max_ticks\":9223372036854775807,"
      "\"schema\":\"pycircuit-model-config\",\"version\":\"1\"}\n";

  parts.supportHeader = std::string(flowSupport) + "\n";
  {
    llvm::raw_string_ostream out(parts.supportHeader);
    for (auto declaration : routed.getOps<ac::EnumOp>())
      if (failed(emitEnum(context, declaration, out)))
        return failure();
    llvm::DenseSet<Operation *> done;
    for (auto record : analysis.getStructs())
      if (failed(emitRecord(context, record, out, done)))
        return failure();
    out.flush();
  }

  llvm::StringMap<DictionaryAttr> paths;
  for (const ac::FinalSourceUnitView &unit : *units) {
    FinalCppSourceGroup group;
    group.sourceOwner = unit.owner;
    auto owner = sourceOwnerComponents(unit.owner, emitError);
    if (failed(owner))
      return failure();
    auto header = sourcePathName(owner->filePath, ".hpp", emitError);
    auto source = sourcePathName(owner->filePath, ".cpp", emitError);
    if (failed(header) || failed(source))
      return failure();
    group.headerPath = *header;
    group.sourcePath = *source;
    if (!paths.try_emplace(group.headerPath, unit.owner).second)
      return emitError() << "source owner header path collision";
    llvm::StringSet<> includes;
    for (ac::ModuleOp definition : context.closure()) {
      if (definition.getSourceOwner() != unit.owner)
        continue;
      for (const FlowChild &child : context.definition(definition).children) {
        auto childHeader =
            context.names(cast<ac::ModuleOp>(child.callee)).header;
        if (childHeader != group.headerPath)
          includes.insert(childHeader);
      }
    }
    group.header = "#pragma once\n#include \"pycircuit_support.hpp\"\n";
    for (const auto &include : includes)
      group.header += "#include \"" + include.getKey().str() + "\"\n";
    {
      llvm::raw_string_ostream out(group.header);
      for (ac::ModuleOp definition : context.closure())
        if (definition.getSourceOwner() == unit.owner &&
            failed(emitHardwareFlowDefinition(context, definition, out)))
          return failure();
      out.flush();
    }
    group.source = "#include \"" + group.headerPath + "\"\n";
    parts.sourceGroups.push_back(std::move(group));
  }

  parts.systemHeader = "#pragma once\n#include \"" + parts.rootHeaderPath +
                       "\"\nusing pyc_root = " + parts.rootCppName + ";\n";
  // The generated main always reads the observation table; an unobserved
  // design keeps an empty one.
  auto metadata = cppObservationRunnerMetadata(context.hardware,
                                               "pyc_flow_observation");
  if (failed(metadata))
    return failure();
  parts.systemHeader += *metadata;
  {
    llvm::raw_string_ostream out(parts.systemHeader);
    if (failed(emitDut(context, out)))
      return failure();
    out.flush();
  }
  for (ac::ModuleOp definition : context.closure())
    for (Operation &op : definition.getBody().front())
      if (auto check = dyn_cast<ac::SourceExpectOp>(op);
          check && check.getKind() != "guard_known")
        ++parts.sourceCheckCount;
  auto kind = root.op->getAttrOfType<StringAttr>("ac.root_kind");
  if (kind && kind.getValue() == "system")
    parts.simulationMain = std::string(flowSimulationMain);
  return parts;
}

} // namespace acir::compiler
