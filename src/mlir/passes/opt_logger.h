#ifndef IMAGEFLOW_OPT_LOGGER_H
#define IMAGEFLOW_OPT_LOGGER_H

#include "mlir/IR/Location.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include <string>
#include <vector>
#include <map>

namespace imageflow {

struct OptEvent {
  std::string passName;
  std::string patternName;
  std::string description;
  int64_t line;
};

class OptLogger {
public:
  static void enable(bool on = true) { enabled = on; }
  static bool isEnabled() { return enabled; }

  static void record(llvm::StringRef passName, llvm::StringRef patternName,
                     llvm::StringRef description, mlir::Location loc = mlir::UnknownLoc()) {
    if (!enabled)
      return;

    int64_t line = -1;
    if (auto fileLoc = llvm::dyn_cast<mlir::FileLineColLoc>(loc)) {
      line = fileLoc.getLine();
    } else if (auto fused = llvm::dyn_cast<mlir::FusedLoc>(loc)) {
      for (auto subLoc : fused.getLocations()) {
        if (auto fl = llvm::dyn_cast<mlir::FileLineColLoc>(subLoc)) {
          line = fl.getLine();
          break;
        }
      }
    }

    events.push_back({passName.str(), patternName.str(), description.str(), line});
  }

  static const std::vector<OptEvent> &getEvents() { return events; }

  static void clear() { events.clear(); }

  static void printReport(llvm::raw_ostream &os, llvm::StringRef inputFilename = "") {
    if (!inputFilename.empty()) {
      os << "Optimization Log: " << inputFilename << "\n\n";
    } else {
      os << "Optimization Log\n\n";
    }

    if (events.empty()) {
      os << "No optimizations applied.\n";
      return;
    }

    std::vector<std::string> passOrder;
    std::map<std::string, std::vector<const OptEvent *>> grouped;
    for (const auto &ev : events) {
      if (grouped.find(ev.passName) == grouped.end()) {
        passOrder.push_back(ev.passName);
      }
      grouped[ev.passName].push_back(&ev);
    }

    for (const auto &pass : passOrder) {
      os << pass << ":\n";
      for (const auto *ev : grouped[pass]) {
        os << "  - ";
        if (ev->line > 0)
          os << "line " << ev->line << ": ";
        os << ev->patternName << " (" << ev->description << ")\n";
      }
      os << "\n";
    }

    os << "Total optimizations: " << events.size() << "\n";
  }

private:
  inline static bool enabled = false;
  inline static std::vector<OptEvent> events;
};

}

#endif
