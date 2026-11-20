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
    os << "================================================================================\n";
    os << "                     ImageFlow Domain Optimization Report\n";
    os << "================================================================================\n";
    if (!inputFilename.empty()) {
      os << "Input Source: " << inputFilename << "\n\n";
    }

    if (events.empty()) {
      os << "No domain-specific optimizations were triggered for this pipeline.\n";
    } else {
      std::vector<std::string> passOrder;
      std::map<std::string, std::vector<const OptEvent *>> grouped;
      for (const auto &ev : events) {
        if (grouped.find(ev.passName) == grouped.end()) {
          passOrder.push_back(ev.passName);
        }
        grouped[ev.passName].push_back(&ev);
      }

      for (const auto &pass : passOrder) {
        os << "[" << pass << "]\n";
        for (const auto *ev : grouped[pass]) {
          os << "  * [" << ev->patternName << "]";
          if (ev->line > 0)
            os << " Line " << ev->line;
          os << ":\n";
          os << "    " << ev->description << "\n";
        }
        os << "\n";
      }
    }

    os << "================================================================================\n";
    os << "Optimization Summary:\n";
    os << "  - Total Transformations Applied: " << events.size() << "\n";
    os << "================================================================================\n";
  }

private:
  inline static bool enabled = false;
  inline static std::vector<OptEvent> events;
};

}

#endif
