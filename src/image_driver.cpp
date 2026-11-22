#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string>
#include <vector>

#define DUP dup
#define DUP2 dup2
#define CLOSE close
#define FILENO fileno

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"

extern "C" {
#include "parser/ast.h"
#include "sema/sema.h"
#include "sema/sema_error.h"

// External declarations from lexer and parser
extern int yyparse(void);
extern FILE *yyin;
extern FILE *tokens_out;
extern FILE *parsed_out;
extern int syntax_error_count;
extern int lexical_error_count;
extern void lexer_reset(void);
extern AstNode *imageflow_ast_root;
}

#include "mlir/MLIRGen/MLIRGen.h"
#include "Passes.h"
#include "opt_logger.h"
#include "lowering/Common.h"
#include "MidLevelPasses.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"

// prints CLI usage options
static void printUsage(const char *progName) {
  printf("ImageFlow Compiler Driver (image_driver)\n");
  printf("Usage: %s [options] <input_file.if> [-o <output>]\n\n", progName);
  printf("Options:\n");
  printf("  --compile               Compile end-to-end to a standalone native executable\n");
  printf("  --opt, --simplify       Emit optimized ImageFlow MLIR dialect (fusion, DCE, stencil opts)\n");
  printf("  --lower                 Lower ImageFlow ops to standard MLIR (memref, scf, arith, math)\n");
  printf("  --opt-mid               Run mid-level loop & memory optimizations on standard MLIR dialects\n");
  printf("  --emit-llvm             Lower to MLIR LLVM dialect\n");
  printf("  --emit-llvm-ir          Translate to textual LLVM IR (.ll)\n");
  printf("  --emit-mlir             Emit initial unoptimized ImageFlow MLIR dialect\n");
  printf("  --opt-report            Print domain-specific optimization report to stdout\n");
  printf("  --opt-log <path>        Save domain-specific optimization report to a file\n");
  printf("  --no-opt                Disable all optimizations (compile unoptimized baseline)\n");
  printf("  --no-domain-simp        Disable Pass 1 (algebraic simplification & color reordering)\n");
  printf("  --no-geom-opt           Disable Pass 2 (geometric & coordinate optimizations)\n");
  printf("  --no-fusion             Disable Pass 3 (loop & stencil buffer fusion)\n");
  printf("  --no-mid-opt            Disable mid-level MLIR loop & memory optimizations\n");
  printf("  -o <path>               Output binary or artifact path\n");
}

// locates runtime.o object file for native linking
static std::string findRuntimeObject(const char *argv0) {
  if (const char *env = getenv("IMAGEFLOW_RUNTIME_OBJ")) {
    if (access(env, R_OK) == 0) return std::string(env);
  }
  if (const char *envDir = getenv("IMAGEFLOW_RUNTIME_DIR")) {
    std::string candidate = std::string(envDir) + "/runtime.o";
    if (access(candidate.c_str(), R_OK) == 0) return candidate;
  }
  std::string execPath = llvm::sys::fs::getMainExecutable(argv0, (void *)(intptr_t)findRuntimeObject);
  llvm::SmallString<256> execDir(llvm::sys::path::parent_path(execPath));

  llvm::SmallString<256> p1 = execDir;
  llvm::sys::path::append(p1, "runtime.o");
  if (llvm::sys::fs::exists(p1)) return std::string(p1);

  llvm::SmallString<256> p2 = execDir;
  llvm::sys::path::append(p2, "..", "build", "runtime.o");
  if (llvm::sys::fs::exists(p2)) return std::string(p2);

  return "build/runtime.o";
}

// locates llc executable
static std::string findLLCExecutable() {
  if (const char *env = getenv("LLVM_BUILD")) {
    std::string path = std::string(env) + "/bin/llc";
    if (access(path.c_str(), X_OK) == 0) return path;
  }
#ifdef LLVM_BUILD_DIR
  std::string compiledLLVM = std::string(LLVM_BUILD_DIR) + "/bin/llc";
  if (access(compiledLLVM.c_str(), X_OK) == 0) return compiledLLVM;
#endif
  if (const char *home = getenv("HOME")) {
    std::string candidate = std::string(home) + "/llvm-project/build/bin/llc";
    if (access(candidate.c_str(), X_OK) == 0) return candidate;
  }
  if (auto path = llvm::sys::findProgramByName("llc")) {
    return path.get();
  }
  return "llc";
}

// ensures @main returns i32 0 when declared void
static void ensureMainReturnsI32(mlir::ModuleOp module, mlir::MLIRContext &context) {
  auto mainFunc = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!mainFunc) return;
  if (mainFunc.getFunctionType().getNumResults() != 0) return;

  mlir::OpBuilder builder(&context);
  auto i32Type = builder.getI32Type();
  auto newType = builder.getFunctionType(mainFunc.getFunctionType().getInputs(), {i32Type});
  mainFunc.setFunctionType(newType);

  for (mlir::Block &block : mainFunc.getBody()) {
    if (auto retOp = mlir::dyn_cast<mlir::func::ReturnOp>(block.getTerminator())) {
      builder.setInsertionPoint(retOp);
      mlir::Value zero = builder.create<mlir::arith::ConstantIntOp>(retOp.getLoc(), 0, 32);
      builder.create<mlir::func::ReturnOp>(retOp.getLoc(), zero);
      retOp.erase();
    }
  }
}

// compiles LLVM IR into standalone native binary
static int compileToNativeExecutable(llvm::Module &llvmModule, const std::string &binOut,
                                     const std::string &runtimeObj) {
  std::string llPath = binOut + ".ll";
  std::string objPath = binOut + ".o";
  std::error_code ec;
  llvm::raw_fd_ostream llFile(llPath, ec);
  if (ec) {
    llvm::errs() << "Error opening temporary LLVM IR file: " << ec.message() << "\n";
    return 1;
  }

  llvmModule.print(llFile, nullptr);
  llFile.close();

  std::string llc = findLLCExecutable();
  std::string llcCmd = llc + " -relocation-model=pic -filetype=obj \"" + llPath + "\" -o \"" + objPath + "\"";
  int ret = system(llcCmd.c_str());
  if (ret != 0) {
    llvm::errs() << "Error: llc code generation command failed: " << llcCmd << "\n";
    unlink(llPath.c_str());
    unlink(objPath.c_str());
    return 1;
  }

  std::string linkCmd = "gcc \"" + objPath + "\" \"" + runtimeObj + "\" -lm -lpthread -ldl -no-pie -o \"" + binOut + "\"";
  int linkRet = system(linkCmd.c_str());
  unlink(llPath.c_str());
  unlink(objPath.c_str());

  if (linkRet != 0) {
    llvm::errs() << "Error: Native linking command failed: " << linkCmd << "\n";
    return 1;
  }

  printf("Successfully compiled standalone executable: %s\n", binOut.c_str());
  return 0;
}

int main(int argc, char *argv[]) {
  bool runSimplify = false;
  bool runLower = false;
  bool runEmitLLVM = false;
  bool runEmitLLVMIR = false;
  bool runCompile = false;
  bool runEmitMLIR = false;
  bool optReport = false;
  std::string optLogPath = "";
  bool disableOpt = false;
  bool disableDomainSimp = false;
  bool disableGeomOpt = false;
  bool disableFusion = false;
  bool disableMidOpt = false;
  std::string outputOverride = "";
  std::vector<const char *> positionalArgs;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--simplify" || arg == "--opt" || arg == "-O1") {
      runSimplify = true;
    } else if (arg == "--lower" || arg == "--convert-imageflow-to-std") {
      runLower = true;
    } else if (arg == "--opt-mid") {
      runLower = true;
    } else if (arg == "--emit-llvm") {
      runEmitLLVM = true;
    } else if (arg == "--emit-llvm-ir") {
      runEmitLLVMIR = true;
    } else if (arg == "--compile") {
      runCompile = true;
    } else if (arg == "--emit-mlir") {
      runEmitMLIR = true;
    } else if (arg == "--opt-report") {
      optReport = true;
      imageflow::OptLogger::enable(true);
    } else if (arg == "--opt-log" && i + 1 < argc) {
      optLogPath = argv[++i];
      imageflow::OptLogger::enable(true);
    } else if (arg == "--no-opt" || arg == "-O0") {
      disableOpt = true;
    } else if (arg == "--no-domain-simp") {
      disableDomainSimp = true;
    } else if (arg == "--no-geom-opt") {
      disableGeomOpt = true;
    } else if (arg == "--no-fusion") {
      disableFusion = true;
    } else if (arg == "--no-mid-opt") {
      disableMidOpt = true;
    } else if (arg == "-o" && i + 1 < argc) {
      outputOverride = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      printUsage(argv[0]);
      return 0;
    } else {
      positionalArgs.push_back(argv[i]);
    }
  }

  if (positionalArgs.empty()) {
    printUsage(argv[0]);
    return 1;
  }

  // decide action based on output extension when flags are omitted
  if (!runSimplify && !runLower && !runEmitLLVM && !runEmitLLVMIR && !runCompile && !runEmitMLIR) {
    if (!outputOverride.empty()) {
      if (outputOverride.size() >= 5 && outputOverride.substr(outputOverride.size() - 5) == ".mlir") {
        if (optReport || !optLogPath.empty()) runSimplify = true;
        else runEmitMLIR = true;
      } else if (outputOverride.size() >= 3 && outputOverride.substr(outputOverride.size() - 3) == ".ll") {
        runEmitLLVMIR = true;
      } else {
        runCompile = true;
      }
    } else if (positionalArgs.size() >= 2) {
      std::string snd = positionalArgs[1];
      if (snd.size() >= 5 && snd.substr(snd.size() - 5) == ".mlir") {
        if (optReport || !optLogPath.empty()) runSimplify = true;
        else runEmitMLIR = true;
      } else {
        runCompile = true;
      }
    } else {
      if (optReport || !optLogPath.empty()) runSimplify = true;
      else runCompile = true;
    }
  }

  const char *inputFile = positionalArgs[0];
  const char *tokensFile = (positionalArgs.size() >= 5) ? positionalArgs[1] : nullptr;
  const char *parserFile = (positionalArgs.size() >= 5) ? positionalArgs[2] : nullptr;
  const char *semaFile = (positionalArgs.size() >= 5) ? positionalArgs[3] : nullptr;
  const char *targetOut = !outputOverride.empty() ? outputOverride.c_str() :
                         ((positionalArgs.size() >= 5) ? positionalArgs[4] : ((positionalArgs.size() >= 2) ? positionalArgs[1] : nullptr));

  // open input file
  yyin = fopen(inputFile, "r");
  if (yyin == NULL) {
    printf("Error opening input file: %s\n", inputFile);
    return 1;
  }

  if (tokensFile) {
    tokens_out = fopen(tokensFile, "w");
    if (tokens_out == NULL) {
      printf("Error opening tokens output file: %s\n", tokensFile);
      fclose(yyin);
      return 1;
    }
  } else {
    tokens_out = NULL;
  }

  if (parserFile) {
    parsed_out = fopen(parserFile, "w");
    if (parsed_out == NULL) {
      printf("Error opening parser output file: %s\n", parserFile);
      fclose(yyin);
      if (tokens_out) { fclose(tokens_out); tokens_out = NULL; }
      return 1;
    }
  } else {
    parsed_out = NULL;
  }

  FILE *sema_out = NULL;
  if (semaFile) {
    sema_out = fopen(semaFile, "w");
    if (sema_out == NULL) {
      printf("Error opening semantic output file: %s\n", semaFile);
      fclose(yyin);
      if (tokens_out) { fclose(tokens_out); tokens_out = NULL; }
      if (parsed_out) { fclose(parsed_out); parsed_out = NULL; }
      return 1;
    }
  }

  // reset state before parsing
  imageflow_ast_root = NULL;
  syntax_error_count = 0;
  lexical_error_count = 0;
  lexer_reset();
  sema_error_reset();

  // parsing
  int parse_result = yyparse();
  fclose(yyin);
  yyin = NULL;

  int exit_code = 0;

  if (parse_result == 0 && syntax_error_count == 0 && lexical_error_count == 0 && imageflow_ast_root != NULL) {
    if (parsed_out) {
      fprintf(parsed_out, "Parsing successful!\n");
      fflush(parsed_out);
      fflush(stdout);

      int stdout_fd = DUP(FILENO(stdout));
      if (stdout_fd >= 0 && DUP2(FILENO(parsed_out), FILENO(stdout)) >= 0) {
        printf("\nAbstract Syntax Tree:\n");
        fflush(stdout);
        ast_print(imageflow_ast_root, 0);
        fflush(stdout);
        DUP2(stdout_fd, FILENO(stdout));
      } else {
        fprintf(stderr, "Unable to redirect AST output to parser output file.\n");
        if (stdout_fd >= 0) DUP2(stdout_fd, FILENO(stdout));
      }
      if (stdout_fd >= 0) CLOSE(stdout_fd);
    }

    // semantic analysis
    int sema_result = sema_check_program(imageflow_ast_root);
    if (sema_result == 0 && sema_error_count == 0) {
      if (sema_out) {
        fprintf(sema_out, "Semantic analysis passed.\n");
        fflush(sema_out);
        fflush(stdout);

        int stdout_fd_sema = DUP(FILENO(stdout));
        if (stdout_fd_sema >= 0 && DUP2(FILENO(sema_out), FILENO(stdout)) >= 0) {
          printf("\nAbstract Syntax Tree:\n");
          fflush(stdout);
          ast_print(imageflow_ast_root, 0);
          fflush(stdout);
          DUP2(stdout_fd_sema, FILENO(stdout));
        } else {
          fprintf(stderr, "Unable to redirect AST output to semantic output file.\n");
          if (stdout_fd_sema >= 0) DUP2(stdout_fd_sema, FILENO(stdout));
        }
        if (stdout_fd_sema >= 0) CLOSE(stdout_fd_sema);
      }

      // mlir generation
      mlir::DialectRegistry registry;
      mlir::registerAllToLLVMIRTranslations(registry);
      mlir::MLIRContext context(registry);
      mlir::OwningOpRef<mlir::ModuleOp> module =
          mlir::imageflow::mlirGen(context, imageflow_ast_root, inputFile);

      if (module) {
        // optimization and lowering passes
        if (runSimplify || runLower || runEmitLLVM || runEmitLLVMIR || runCompile) {
          if (runEmitLLVM || runEmitLLVMIR || runCompile) {
            ensureMainReturnsI32(*module, context);
          }

          mlir::PassManager pm(&context);

          // high-level domain passes
          if (!disableOpt) {
            if (!disableDomainSimp)
              pm.addPass(imageflow::createDomainSimplificationPass());
            if (!disableGeomOpt)
              pm.addPass(imageflow::createGeometricOptimizationPass());
            if (!disableFusion)
              pm.addPass(imageflow::createPipelineFusionPass());
          }

          // dialect lowering to standard mlir and mid-level loop opts
          if (runLower || runEmitLLVM || runEmitLLVMIR || runCompile) {
            pm.addPass(imageflow::createLowerImageFlowToStdPass());
            if (!disableOpt && !disableMidOpt) {
              imageflow::midlevel::buildMidLevelOptimizationPipeline(pm);
            }
          }

          // lowering to llvm dialect
          if (runEmitLLVM || runEmitLLVMIR || runCompile) {
            pm.addPass(mlir::createLowerAffinePass());
            pm.addPass(mlir::createSCFToControlFlowPass());
            pm.addPass(mlir::createConvertVectorToLLVMPass());
            pm.addPass(mlir::createConvertMathToLLVMPass());
            pm.addPass(mlir::createArithToLLVMConversionPass());
            pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
            pm.addPass(mlir::createConvertControlFlowToLLVMPass());
            pm.addPass(mlir::createConvertFuncToLLVMPass());
            pm.addPass(mlir::createReconcileUnrealizedCastsPass());
          }

          if (mlir::failed(pm.run(*module))) {
            llvm::errs() << "Error: Passes failed.\n";
            exit_code = 1;
          }

          if (optReport) {
            imageflow::OptLogger::printReport(llvm::outs(), inputFile);
          }
          if (!optLogPath.empty()) {
            std::error_code ec;
            llvm::raw_fd_ostream logFile(optLogPath, ec);
            if (ec) {
              llvm::errs() << "Error opening optimization log file: " << ec.message() << "\n";
            } else {
              imageflow::OptLogger::printReport(logFile, inputFile);
              logFile.close();
            }
          }
        }

        // code generation and output emission
        if (exit_code == 0) {
          if (runCompile || runEmitLLVMIR) {
            llvm::LLVMContext llvmContext;
            std::unique_ptr<llvm::Module> llvmModule =
                mlir::translateModuleToLLVMIR(*module, llvmContext);
            if (!llvmModule) {
              llvm::errs() << "Error: Translation to LLVM IR failed.\n";
              exit_code = 1;
            } else {
              if (runCompile) {
                std::string binOut = !outputOverride.empty() ? outputOverride :
                                     ((targetOut && strcmp(targetOut, "-") != 0) ? targetOut : "app");
                std::string runtimeObj = findRuntimeObject(argv[0]);
                exit_code = compileToNativeExecutable(*llvmModule, binOut, runtimeObj);
              } else {
                if (targetOut) {
                  std::string errorMessage;
                  auto output = mlir::openOutputFile(targetOut, &errorMessage);
                  if (!output) {
                    llvm::errs() << "Error opening LLVM IR output file: " << errorMessage << "\n";
                    exit_code = 1;
                  } else {
                    llvmModule->print(output->os(), nullptr);
                    output->keep();
                    exit_code = 0;
                  }
                } else {
                  llvmModule->print(llvm::outs(), nullptr);
                  exit_code = 0;
                }
              }
            }
          } else {
            if (targetOut) {
              std::string errorMessage;
              auto output = mlir::openOutputFile(targetOut, &errorMessage);
              if (!output) {
                llvm::errs() << "Error opening MLIR output file: " << errorMessage << "\n";
                exit_code = 1;
              } else {
                module->print(output->os());
                output->keep();
                exit_code = 0;
              }
            } else {
              module->print(llvm::outs());
              exit_code = 0;
            }
          }
        }
      } else {
        printf("MLIR generation failed.\n");
        exit_code = 1;
      }

      ast_free(imageflow_ast_root);
      imageflow_ast_root = NULL;
    } else {
      printf("Semantic analysis failed.\n");
      if (sema_out) {
        fprintf(sema_out, "Semantic analysis failed.\n");
      }
      if (imageflow_ast_root) {
        ast_free(imageflow_ast_root);
        imageflow_ast_root = NULL;
      }
      exit_code = 1;
    }
  } else {
    printf("Parsing failed.\n");
    if (parsed_out) {
      fprintf(parsed_out, "Parsing failed.\n");
    }
    if (sema_out) {
      fprintf(sema_out, "Semantic analysis not performed because parsing failed.\n");
    }
    if (imageflow_ast_root) {
      ast_free(imageflow_ast_root);
      imageflow_ast_root = NULL;
    }
    exit_code = 1;
  }

  // cleanup file descriptors
  if (tokens_out) { fclose(tokens_out); tokens_out = NULL; }
  if (parsed_out) { fclose(parsed_out); parsed_out = NULL; }
  if (sema_out) { fclose(sema_out); sema_out = NULL; }

  return exit_code;
}
