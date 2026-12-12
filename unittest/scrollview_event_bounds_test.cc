// Spec for the scroll-view TCP event parser (src/viewer/scrollview.cpp).
//
// MessageReceiver reads one line from the peer on port 8461 and stores the
// event in ScrollView::event_table_, which has SVET_COUNT slots. The peer
// chooses the index. These tests open that connection the way a process that
// bound 8461 first would, and require:
//
//   * sscanf must convert seven integers (the wire form used by SVEvent)
//   * the event is queued only when the type is in [0, SVET_COUNT)
//   * any other line closes the connection and is not delivered, including a
//     well-formed event that was already buffered after the bad line
//
// In-range events must still be delivered. The suite fails while an unchecked
// type can write past event_table_.
//
// Every ScrollView window shares this one MessageReceiver and SetEvent path.
// StartEventHandler only walks indices [0, SVET_COUNT) and is not a second
// write. No other translation unit indexes event_table_.

#include "scrollview.h"

#include <atomic>
#include <chrono>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

constexpr int kPort = 8461;
constexpr int kSetup = 3;

enum class Mode { kAccept, kReject };

struct Case {
  const char *name;
  Mode mode;
  // When prefix_window is true, the learned window id and a comma are
  // written in front of `rest`. Reject cases include a second, valid click
  // so a parser that reports an error and keeps reading still fails.
  bool prefix_window;
  const char *rest;
  int expect_type;
  int expect_x;
  int expect_y;
  int expect_command;
};

struct Seen {
  std::mutex mu;
  int count = 0;
  int type = -999;
  int x = 0;
  int y = 0;
  int command_id = 0;
};

class RecordingHandler : public tesseract::SVEventHandler {
public:
  explicit RecordingHandler(Seen *seen) : seen_(seen) {}

  void Notify(const tesseract::SVEvent *sve) override {
    std::lock_guard<std::mutex> lock(seen_->mu);
    seen_->type = static_cast<int>(sve->type);
    seen_->x = sve->x;
    seen_->y = sve->y;
    seen_->command_id = sve->command_id;
    seen_->count += 1;
  }

private:
  Seen *seen_;
};

int ListenOnViewerPort() {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return -1;
  }
  int yes = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(kPort);
  if (inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
    close(fd);
    return -1;
  }
  if (bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
    close(fd);
    return -1;
  }
  if (listen(fd, 1) < 0) {
    close(fd);
    return -1;
  }
  return fd;
}

bool RecvAppend(int fd, std::string *buf, int timeout_ms) {
  pollfd pfd{};
  pfd.fd = fd;
  pfd.events = POLLIN;
  int rc = poll(&pfd, 1, timeout_ms);
  if (rc <= 0) {
    return false;
  }
  char tmp[1024];
  ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
  if (n <= 0) {
    return false;
  }
  buf->append(tmp, tmp + n);
  return true;
}

// Returns true when the peer closes the socket. Bytes the client still had
// buffered are discarded. A timeout or a still-open socket returns false.
bool WaitForPeerClose(int fd, int timeout_ms) {
  auto start = std::chrono::steady_clock::now();
  while (true) {
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - start)
                       .count();
    if (elapsed >= timeout_ms) {
      return false;
    }
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    int rc = poll(&pfd, 1, static_cast<int>(timeout_ms - elapsed));
    if (rc == 0) {
      return false;
    }
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    char tmp[1024];
    ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
    if (n == 0) {
      return true;
    }
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return errno == ECONNRESET;
    }
  }
}

bool SendAll(int fd, const std::string &bytes) {
  size_t off = 0;
  while (off < bytes.size()) {
    ssize_t n = send(fd, bytes.data() + off, bytes.size() - off, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

int ParseWindowId(const std::string &banner) {
  const std::string marker = " = luajava.newInstance";
  auto at = banner.find(marker);
  if (at == std::string::npos || at == 0) {
    return -1;
  }
  size_t end = at;
  size_t begin = end;
  while (begin > 0 &&
         std::isdigit(static_cast<unsigned char>(banner[begin - 1]))) {
    --begin;
  }
  if (begin == end) {
    return -1;
  }
  return std::atoi(banner.c_str() + begin);
}

int SnapshotCount(Seen *seen) {
  std::lock_guard<std::mutex> lock(seen->mu);
  return seen->count;
}

int RunCase(const Case &test) {
  // Die if the client deadlocks inside the bad write instead of returning.
  alarm(8);

  int listen_fd = ListenOnViewerPort();
  if (listen_fd < 0) {
    std::cerr << test.name << ": could not bind 127.0.0.1:" << kPort << ": "
              << std::strerror(errno) << "\n";
    return kSetup;
  }

  Seen seen;
  std::atomic<bool> handler_ready{false};
  int outcome = 1;

  std::thread server([&] {
    int client = accept(listen_fd, nullptr, nullptr);
    if (client < 0) {
      outcome = kSetup;
      return;
    }
    int one = 1;
    setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    std::string banner;
    while (banner.find("luajava.newInstance") == std::string::npos) {
      if (!RecvAppend(client, &banner, 3000)) {
        std::cerr << test.name << ": client never sent the window-create line\n";
        close(client);
        outcome = kSetup;
        return;
      }
    }
    int window_id = ParseWindowId(banner);
    // The first ScrollView window is numbered 1. The payload below uses the
    // id from the create line so the event hits that window.
    if (window_id != 1) {
      std::cerr << test.name << ": expected first window id 1, parsed "
                << window_id << "\n";
      close(client);
      outcome = kSetup;
      return;
    }

    for (int i = 0; i < 100 && !handler_ready.load(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!handler_ready.load()) {
      std::cerr << test.name << ": event handler was not installed\n";
      close(client);
      outcome = kSetup;
      return;
    }

    std::string payload;
    if (test.prefix_window) {
      payload = std::to_string(window_id) + "," + test.rest;
    } else {
      payload = test.rest;
    }
    if (!SendAll(client, payload)) {
      std::cerr << test.name << ": failed to send event line\n";
      close(client);
      outcome = kSetup;
      return;
    }

    if (test.mode == Mode::kReject) {
      if (!WaitForPeerClose(client, 2000)) {
        std::cerr << test.name
                  << ": connection stayed open after a bad event line\n";
        close(client);
        outcome = 2;
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      if (SnapshotCount(&seen) != 0) {
        std::cerr << test.name
                  << ": an event was delivered after a bad event line\n";
        close(client);
        outcome = 1;
        return;
      }
      close(client);
      outcome = 0;
      return;
    }

    auto start = std::chrono::steady_clock::now();
    while (SnapshotCount(&seen) < 1) {
      auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - start)
                         .count();
      if (elapsed > 2000) {
        std::cerr << test.name << ": in-range event was not delivered\n";
        close(client);
        outcome = 2;
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    {
      std::lock_guard<std::mutex> lock(seen.mu);
      if (seen.type != test.expect_type || seen.x != test.expect_x ||
          seen.y != test.expect_y || seen.command_id != test.expect_command) {
        std::cerr << test.name << ": delivered event type=" << seen.type
                  << " x=" << seen.x << " y=" << seen.y
                  << " command=" << seen.command_id
                  << " expected type=" << test.expect_type
                  << " x=" << test.expect_x << " y=" << test.expect_y
                  << " command=" << test.expect_command << "\n";
        close(client);
        outcome = 1;
        return;
      }
    }
    if (WaitForPeerClose(client, 300)) {
      std::cerr << test.name << ": connection dropped after a valid event\n";
      close(client);
      outcome = 1;
      return;
    }
    close(client);
    outcome = 0;
  });

  // Default constructor connects to localhost:8461. The listener above is
  // already bound, so this is the "something is already listening" path.
  auto *view = new tesseract::ScrollView("probe", 0, 0, 100, 100, 200, 200);
  RecordingHandler handler(&seen);
  view->AddEventHandler(&handler);
  handler_ready.store(true);

  server.join();
  close(listen_fd);
  // Skip ScrollView's destructor. It waits for SVET_DESTROY from the peer.
  return outcome;
}

const Case kCases[] = {
    {"accepts_in_range_click", Mode::kAccept, true, "2,10,20,1,1,7,clicked\n",
     tesseract::SVET_CLICK, 9, 19, 7},
    {"accepts_last_defined_menu_event", Mode::kAccept, true,
     "9,5,6,0,0,42,menu\n", tesseract::SVET_MENU, 5, 6, 42},
    {"accepts_svet_any_last_slot", Mode::kAccept, true, "10,4,8,0,0,3,z\n",
     tesseract::SVET_ANY, 4, 8, 3},
    // The finding's line, then a valid click in the same buffer.
    {"rejects_type_100_and_drops_connection", Mode::kReject, true,
     "100,0,0,0,0,0,x\n1,2,10,20,1,1,7,clicked\n", 0, 0, 0, 0},
    {"rejects_type_svet_count", Mode::kReject, true,
     "11,0,0,0,0,0,edge\n1,2,10,20,1,1,7,clicked\n", 0, 0, 0, 0},
    {"rejects_negative_type", Mode::kReject, true,
     "-1,0,0,0,0,0,neg\n1,2,10,20,1,1,7,clicked\n", 0, 0, 0, 0},
    {"rejects_fewer_than_seven_fields", Mode::kReject, false,
     "1,2,3\n1,2,10,20,1,1,7,clicked\n", 0, 0, 0, 0},
};

int WaitChild(pid_t pid, const char *name) {
  int waited_ms = 0;
  int status = 0;
  while (waited_ms < 10000) {
    pid_t got = waitpid(pid, &status, WNOHANG);
    if (got == pid) {
      if (WIFEXITED(status)) {
        int code = WEXITSTATUS(status);
        if (code == 0) {
          std::cout << "PASS " << name << "\n";
          return 0;
        }
        std::cout << "FAIL " << name << " exit " << code << "\n";
        return 1;
      }
      if (WIFSIGNALED(status)) {
        std::cout << "FAIL " << name << " signal " << WTERMSIG(status) << " ("
                  << strsignal(WTERMSIG(status)) << ")\n";
        return 1;
      }
      std::cout << "FAIL " << name << " unknown wait status\n";
      return 1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    waited_ms += 50;
  }
  kill(pid, SIGKILL);
  waitpid(pid, &status, 0);
  std::cout << "FAIL " << name << " timed out\n";
  return 1;
}

} // namespace

int main() {
  std::cout << std::unitbuf;
  std::cerr << std::unitbuf;
  int failures = 0;
  for (const Case &test : kCases) {
    fflush(stdout);
    fflush(stderr);
    pid_t pid = fork();
    if (pid < 0) {
      std::cerr << test.name << ": fork failed\n";
      return 1;
    }
    if (pid == 0) {
      int code = RunCase(test);
      fflush(stdout);
      fflush(stderr);
      _exit(code);
    }
    failures += WaitChild(pid, test.name);
  }
  if (failures != 0) {
    std::cout << failures << " case(s) failed\n";
    return 1;
  }
  std::cout << "all cases passed\n";
  return 0;
}
