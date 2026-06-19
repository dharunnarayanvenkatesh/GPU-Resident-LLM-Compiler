# Makefile for GPU-Resident LLM Compiler (ROCm/HIP)
#
# Build targets:
#   make all       - Build everything
#   make main      - Build test executable
#   make clean     - Remove build artifacts
#   make test      - Build and run tests
#
# Requirements:
#   - ROCm 5.0+ with hipcc
#   - AMD GPU with gfx908, gfx90a, or gfx942 support
#   - make, gcc/g++

# ========================================================================
# 1. COMPILER CONFIGURATION
# ========================================================================

# HIP compiler
HIPCC := hipcc
CC := gcc
CXX := g++

# Target architecture (auto-detect or override)
# Common targets: gfx908 (MI100), gfx90a (MI200), gfx942 (MI300)
GPU_ARCH ?= $(shell rocminfo | grep -m1 'Name:.*gfx' | sed 's/.*gfx/gfx/')

ifeq ($(GPU_ARCH),)
    GPU_ARCH := gfx90a
    $(warning Could not auto-detect GPU architecture, defaulting to $(GPU_ARCH))
else
    $(info Target GPU architecture: $(GPU_ARCH))
endif

# ========================================================================
# 2. COMPILER FLAGS
# ========================================================================

# HIP compilation flags
HIPFLAGS := -O3 -ffast-math -fPIC
HIPFLAGS += --offload-arch=$(GPU_ARCH)
HIPFLAGS += -DAMD_WAVE_SIZE=64
HIPFLAGS += -D__HIP_PLATFORM_AMD__

# Debug build support
ifeq ($(DEBUG),1)
    HIPFLAGS += -g -DDEBUG
    CFLAGS += -g -DDEBUG
else
    HIPFLAGS += -DNDEBUG
    CFLAGS += -DNDEBUG
endif

# C flags
CFLAGS := -O3 -Wall -Wextra -std=c11 -fPIC
CFLAGS += -I. -I/opt/rocm/include

# C++ flags
CXXFLAGS := -O3 -Wall -Wextra -std=c++17 -fPIC
CXXFLAGS += -I. -I/opt/rocm/include

# Linker flags
LDFLAGS := -L/opt/rocm/lib -lamdhip64 -lrocblas
LDFLAGS += -Wl,-rpath,/opt/rocm/lib

# ========================================================================
# 3. SOURCE FILES
# ========================================================================

# C sources (host-side)
C_SOURCES := \
    ir_builder.c \
    decode_setup.c \
    gpu_runtime.c \
    main.c

# C++ sources (codegen backend)
CPP_SOURCES := \
    roc_codegen.cpp

# HIP sources (GPU kernels)
HIP_SOURCES := \
    gpu_interpreter.hip

# Object files
C_OBJECTS := $(C_SOURCES:.c=.o)
CPP_OBJECTS := $(CPP_SOURCES:.cpp=.o)
HIP_OBJECTS := $(HIP_SOURCES:.hip=.o)

ALL_OBJECTS := $(C_OBJECTS) $(CPP_OBJECTS) $(HIP_OBJECTS)

# ========================================================================
# 4. BUILD TARGETS
# ========================================================================

# Default target
.PHONY: all clean test info

all: rocm_llm_compiler

# Main executable
rocm_llm_compiler: $(ALL_OBJECTS)
	@echo "Linking $@..."
	$(HIPCC) $(HIPFLAGS) $(ALL_OBJECTS) -o $@ $(LDFLAGS)
	@echo "Build complete: $@"

# Static library (for integration)
librocm_llm.a: $(ALL_OBJECTS)
	ar rcs $@ $(ALL_OBJECTS)
	@echo "Static library built: $@"

# Shared library (for dynamic loading)
librocm_llm.so: $(ALL_OBJECTS)
	$(HIPCC) -shared $(HIPFLAGS) $(ALL_OBJECTS) -o $@ $(LDFLAGS)
	@echo "Shared library built: $@"

# ========================================================================
# 5. COMPILATION RULES
# ========================================================================

# C files
%.o: %.c %.h unified_types.h
	@echo "CC  $<"
	$(CC) $(CFLAGS) -c $< -o $@

# C++ files
%.o: %.cpp %.h
	@echo "CXX $<"
	$(CXX) $(CXXFLAGS) -c $< -o $@

# HIP files
%.o: %.hip %.h
	@echo "HIP $<"
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

# Special rule for gpu_runtime.c which includes hip headers
gpu_runtime.o: gpu_runtime.c gpu_runtime.h unified_types.h
	@echo "CC  $< (HIP runtime)"
	$(HIPCC) $(HIPFLAGS) -x c $(CFLAGS) -c $< -o $@

# ========================================================================
# 6. HEADER DEPENDENCIES
# ========================================================================

ir_builder.o: ir_builder.c ir_builder.h unified_types.h
ir_builder.c: ir_builder.h unified_types.h

decode_setup.o: decode_setup.c decode_setup.h ir_builder.h unified_types.h gpu_runtime.h
decode_setup.c: decode_setup.h ir_builder.h unified_types.h

gpu_runtime.o: gpu_runtime.c gpu_runtime.h unified_types.h
gpu_runtime.c: gpu_runtime.h unified_types.h

roc_codegen.o: roc_codegen.cpp roc_codegen.h unified_types.h
roc_codegen.cpp: roc_codegen.h unified_types.h

gpu_interpreter.o: gpu_interpreter.hip unified_types.h

main.o: main.c decode_setup.h ir_builder.h unified_types.h gpu_runtime.h

# ========================================================================
# 7. UTILITY TARGETS
# ========================================================================

# Run tests
test: rocm_llm_compiler
	@echo "Running tests..."
	./rocm_llm_compiler

# Clean build artifacts
clean:
	@echo "Cleaning build artifacts..."
	rm -f $(ALL_OBJECTS)
	rm -f rocm_llm_compiler
	rm -f librocm_llm.a librocm_llm.so
	rm -f *.ll *.s *.co
	@echo "Clean complete"

# Print build info
info:
	@echo "GPU-Resident LLM Compiler Build Info"
	@echo "====================================="
	@echo "HIPCC:       $(HIPCC)"
	@echo "GPU Arch:    $(GPU_ARCH)"
	@echo "HIPFLAGS:    $(HIPFLAGS)"
	@echo "CFLAGS:      $(CFLAGS)"
	@echo "LDFLAGS:     $(LDFLAGS)"
	@echo ""
	@echo "Sources:"
	@echo "  C:    $(C_SOURCES)"
	@echo "  C++:  $(CPP_SOURCES)"
	@echo "  HIP:  $(HIP_SOURCES)"

# Verify ROCm installation
verify:
	@echo "Verifying ROCm installation..."
	@which hipcc > /dev/null || (echo "ERROR: hipcc not found in PATH"; exit 1)
	@hipcc --version
	@echo "ROCm verification complete"

# Install (copy to system path)
PREFIX ?= /usr/local
install: all
	@echo "Installing to $(PREFIX)..."
	install -d $(PREFIX)/bin
	install -d $(PREFIX)/lib
	install -d $(PREFIX)/include/rocm_llm
	install -m 755 rocm_llm_compiler $(PREFIX)/bin/
	install -m 644 librocm_llm.a $(PREFIX)/lib/ 2>/dev/null || true
	install -m 644 *.h $(PREFIX)/include/rocm_llm/
	@echo "Installation complete"

# ========================================================================
# 8. ADVANCED TARGETS
# ========================================================================

# Generate LLVM IR from HIP source (for inspection)
llvm-ir: gpu_interpreter.hip
	$(HIPCC) $(HIPFLAGS) -emit-llvm -S $< -o gpu_interpreter.ll
	@echo "LLVM IR generated: gpu_interpreter.ll"

# Generate GCN assembly (for inspection)
amd-asm: gpu_interpreter.hip
	$(HIPCC) $(HIPFLAGS) -S $< -o gpu_interpreter.s
	@echo "GCN assembly generated: gpu_interpreter.s"

# Build with LLVM codegen backend enabled
llvm-backend: CXXFLAGS += -DROC_CODEGEN_ENABLE_LLVM $(shell llvm-config --cxxflags)
llvm-backend: LDFLAGS += $(shell llvm-config --ldflags --libs all) $(shell llvm-config --system-libs)
llvm-backend: all

# ========================================================================
# 9. HELP
# ========================================================================

help:
	@echo "GPU-Resident LLM Compiler - Build System"
	@echo "========================================="
	@echo ""
	@echo "Main targets:"
	@echo "  make all          Build the test executable"
	@echo "  make test         Build and run tests"
	@echo "  make clean        Remove all build artifacts"
	@echo "  make info         Show build configuration"
	@echo "  make verify       Check ROCm installation"
	@echo ""
	@echo "Library targets:"
	@echo "  make librocm_llm.a   Build static library"
	@echo "  make librocm_llm.so  Build shared library"
	@echo ""
	@echo "Advanced targets:"
	@echo "  make llvm-ir      Generate LLVM IR for inspection"
	@echo "  make amd-asm      Generate GCN assembly for inspection"
	@echo "  make llvm-backend Build with LLVM codegen backend"
	@echo "  make install      Install to system (PREFIX=/usr/local)"
	@echo ""
	@echo "Options:"
	@echo "  make GPU_ARCH=gfx942    Target specific architecture"
	@echo "  make DEBUG=1            Enable debug build"
	@echo ""
