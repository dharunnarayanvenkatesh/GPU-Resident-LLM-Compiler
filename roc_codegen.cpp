/**
 * roc_codegen.cpp
 * 
 * AMDGPU LLVM Code Generation Backend Implementation.
 * 
 * This module compiles Unified IR to AMDGPU machine code using LLVM.
 * It serves as the ahead-of-time (AOT) compilation path for maximum
 * performance on AMD GPUs.
 * 
 * Current Status:
 *   - Framework and API defined
 *   - LLVM integration stubbed for future implementation
 *   - Currently falls back to HIP runtime compilation
 * 
 * Future Work:
 *   - Full LLVM C++ API integration
 *   - Custom AMDGPU instruction selection
 *   - MFMA instruction generation for matmul
 *   - Kernel fusion across decode iterations
 *   - Register pressure optimization
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "roc_codegen.h"

/* ========================================================================
 * 1. LLVM INCLUDES (conditional compilation)
 * ======================================================================== */

#ifdef ROC_CODEGEN_ENABLE_LLVM
    #include <llvm/IR/LLVMContext.h>
    #include <llvm/IR/Module.h>
    #include <llvm/IR/IRBuilder.h>
    #include <llvm/IR/Verifier.h>
    #include <llvm/IR/LegacyPassManager.h>
    #include <llvm/Transforms/IPO/PassManagerBuilder.h>
    #include <llvm/Support/TargetRegistry.h>
    #include <llvm/Support/TargetSelect.h>
    #include <llvm/Target/TargetMachine.h>
    #include <llvm/Target/TargetOptions.h>
    #include <llvm/CodeGen/CommandFlags.h>
    #include <llvm/Bitcode/BitcodeWriter.h>
    #include <llvm/Support/raw_ostream.h>
    using namespace llvm;
#endif

/* ========================================================================
 * 2. INTERNAL STATE
 * ======================================================================== */

static bool g_codegen_initialized = false;

#ifdef ROC_CODEGEN_ENABLE_LLVM
static LLVMContext* g_llvm_context = nullptr;
#endif

/* ========================================================================
 * 3. ARCHITECTURE STRINGS
 * ======================================================================== */

static const char* arch_to_string(AMDGPUArch arch) {
    switch (arch) {
        case AMDGPU_GFX900:  return "gfx900";
        case AMDGPU_GFX906:  return "gfx906";
        case AMDGPU_GFX908:  return "gfx908";
        case AMDGPU_GFX90A:  return "gfx90a";
        case AMDGPU_GFX942:  return "gfx942";
        case AMDGPU_GFX1030: return "gfx1030";
        case AMDGPU_GFX1100: return "gfx1100";
        default:             return "gfx900";
    }
}

static const char* arch_features(AMDGPUArch arch) {
    switch (arch) {
        case AMDGPU_GFX90A:
            return "+gfx90a,+mfma,+fp16-insts,+bf16-insts,+dot1-insts,+dot2-insts,+dot5-insts,+dot6-insts,+mai-insts";
        case AMDGPU_GFX942:
            return "+gfx942,+mfma,+fp16-insts,+bf16-insts,+dot1-insts,+dot2-insts,+dot5-insts,+dot6-insts,+mai-insts,+sramecc";
        case AMDGPU_GFX908:
            return "+gfx908,+mfma,+fp16-insts,+dot1-insts,+dot2-insts";
        default:
            return "+fp16-insts";
    }
}

/* ========================================================================
 * 4. INITIALIZATION
 * ======================================================================== */

RocStatus roc_codegen_init(void) {
    if (g_codegen_initialized) {
        return ROC_OK;
    }

    #ifdef ROC_CODEGEN_ENABLE_LLVM
    /* Initialize LLVM targets */
    LLVMInitializeAMDGPUTargetInfo();
    LLVMInitializeAMDGPUTarget();
    LLVMInitializeAMDGPUTargetMC();
    LLVMInitializeAMDGPUAsmPrinter();
    LLVMInitializeAMDGPUAsmParser();

    g_llvm_context = new LLVMContext();
    #endif

    g_codegen_initialized = true;
    return ROC_OK;
}

void roc_codegen_shutdown(void) {
    #ifdef ROC_CODEGEN_ENABLE_LLVM
    if (g_llvm_context) {
        delete g_llvm_context;
        g_llvm_context = nullptr;
    }
    #endif
    g_codegen_initialized = false;
}

/* ========================================================================
 * 5. IR TO LLVM CONVERSION (stub)
 * ======================================================================== */

#ifdef ROC_CODEGEN_ENABLE_LLVM

/* 
 * Convert Unified IR opcodes to LLVM IR instructions.
 * This is the core of the compiler backend.
 */
static Value* emit_llvm_op(IRBuilder<>& builder, const Instruction* instr,
                           std::vector<Value*>& value_map,
                           Module* module) {
    switch (instr->opcode) {
        case OP_ADD: {
            Value* a = value_map[instr->operands[0]];
            Value* b = value_map[instr->operands[1]];
            return builder.CreateFAdd(a, b, "add");
        }
        case OP_SUB: {
            Value* a = value_map[instr->operands[0]];
            Value* b = value_map[instr->operands[1]];
            return builder.CreateFSub(a, b, "sub");
        }
        case OP_MUL: {
            Value* a = value_map[instr->operands[0]];
            Value* b = value_map[instr->operands[1]];
            return builder.CreateFMul(a, b, "mul");
        }
        case OP_DIV: {
            Value* a = value_map[instr->operands[0]];
            Value* b = value_map[instr->operands[1]];
            return builder.CreateFDiv(a, b, "div");
        }
        /* ... more opcodes ... */
        default:
            /* Return undef for unsupported ops */
            return ConstantFP::get(builder.getFloatTy(), 0.0f);
    }
}

/* 
 * Generate LLVM IR module from Unified IR program.
 * Creates a kernel function with the proper AMDGPU calling convention.
 */
static Module* generate_llvm_module(const IRProgram* program,
                                     const CodeGenConfig* config) {
    if (!g_llvm_context) return nullptr;

    Module* module = new Module(program->name, *g_llvm_context);

    /* Set target triple for AMDGPU */
    module->setTargetTriple("amdgcn-amd-amdhsa");

    /* Create kernel function type: void kernel(float** args, DecodeContext* ctx) */
    Type* float_ptr_ty = PointerType::get(Type::getFloatTy(*g_llvm_context), 1);  /* addrspace(1) = global */
    Type* void_ty = Type::getVoidTy(*g_llvm_context);

    FunctionType* func_ty = FunctionType::get(
        void_ty,
        { PointerType::get(float_ptr_ty, 0),  /* args array in global mem */
          PointerType::get(Type::getInt8Ty(*g_llvm_context), 1) },  /* context */
        false
    );

    Function* kernel = Function::Create(
        func_ty, Function::ExternalLinkage, 
        "persistent_decode_kernel", module
    );

    /* Set AMDGPU kernel attributes */
    kernel->setCallingConv(CallingConv::AMDGPU_KERNEL);
    kernel->addFnAttr("amdgpu-flat-work-group-size", "1, 1024");
    kernel->addFnAttr("amdgpu-waves-per-eu", "1");
    kernel->addFnAttr("uniform-work-group-size", "true");

    /* Create entry basic block */
    BasicBlock* entry = BasicBlock::Create(*g_llvm_context, "entry", kernel);
    IRBuilder<> builder(entry);

    /* Allocate register file in LDS (addrspace(3)) */
    /* In production, use proper register allocation */

    /* Emit instructions */
    std::vector<Value*> value_map(program->num_values + 1, nullptr);

    /* Initialize constants */
    for (uint32_t i = 0; i < program->num_values; i++) {
        const Value* v = &program->values[i];
        if (v->kind == VAL_CONST_FLOAT) {
            value_map[v->id] = ConstantFP::get(builder.getFloatTy(), v->const_val.f32_val);
        } else if (v->kind == VAL_CONST_INT) {
            value_map[v->id] = ConstantInt::get(builder.getInt32Ty(), v->const_val.i32_val);
        }
    }

    /* Emit instruction stream */
    for (uint32_t i = 0; i < program->num_instructions; i++) {
        const Instruction* instr = &program->instructions[i];
        Value* result = emit_llvm_op(builder, instr, value_map, module);
        if (instr->result != 0) {
            value_map[instr->result] = result;
        }
    }

    /* Return void */
    builder.CreateRetVoid();

    /* Verify module */
    verifyModule(*module, &errs());

    return module;
}

/* 
 * Compile LLVM module to AMDGPU machine code.
 */
static bool compile_to_amdgpu(Module* module, AMDGPUArch arch,
                               std::string& out_code_object) {
    std::string error;
    const std::string triple = "amdgcn-amd-amdhsa";
    const std::string cpu = arch_to_string(arch);
    const std::string features = arch_features(arch);

    Target* target = TargetRegistry::lookupTarget(triple, error);
    if (!target) {
        fprintf(stderr, "Codegen Error: %s\n", error.c_str());
        return false;
    }

    TargetOptions opt;
    opt.AllowFPOpFusion = FPOpFusion::Fast;
    opt.UnsafeFPMath = true;
    opt.NoInfsFPMath = true;
    opt.NoNaNsFPMath = true;

    TargetMachine* tm = target->createTargetMachine(
        triple, cpu, features,
        opt, Reloc::Model::PIC_,
        CodeModel::Small, CodeGenOpt::Aggressive
    );

    if (!tm) {
        fprintf(stderr, "Codegen Error: Failed to create target machine\n");
        return false;
    }

    /* Set up pass manager */
    legacy::PassManager pm;

    /* Add target-specific passes */
    TargetLibraryInfoImpl tlii(Triple(triple));
    pm.add(new TargetLibraryInfoWrapperPass(tlii));

    /* Code generation passes */
    if (tm->addPassesToEmitFile(pm, 
                                 *new raw_string_ostream(out_code_object),
                                 nullptr, 
                                 CodeGenFileType::ObjectFile)) {
        fprintf(stderr, "Codegen Error: Cannot emit object file\n");
        delete tm;
        return false;
    }

    /* Run passes */
    pm.run(*module);

    delete tm;
    return true;
}

#endif /* ROC_CODEGEN_ENABLE_LLVM */

/* ========================================================================
 * 6. PUBLIC API IMPLEMENTATION
 * ======================================================================== */

RocStatus roc_codegen_compile(const IRProgram* program,
                               const CodeGenConfig* config,
                               CompiledKernel** out_kernel) {
    if (!program || !config || !out_kernel) {
        return ROC_ERROR_INVALID_IR;
    }

    if (!g_codegen_initialized) {
        roc_codegen_init();
    }

    CompiledKernel* kernel = (CompiledKernel*)calloc(1, sizeof(CompiledKernel));
    if (!kernel) {
        return ROC_ERROR_OUT_OF_MEMORY;
    }

    kernel->compiled_arch = config->target_arch;
    kernel->kernel_name = strdup("persistent_decode_kernel");

    #ifdef ROC_CODEGEN_ENABLE_LLVM
    /* Full LLVM compilation path */
    Module* module = generate_llvm_module(program, config);
    if (!module) {
        free(kernel);
        return ROC_ERROR_RUNTIME;
    }

    if (config->dump_ir) {
        std::string ir_str;
        raw_string_ostream stream(ir_str);
        module->print(stream, nullptr);
        fprintf(stderr, "=== Generated LLVM IR ===\n%s\n", ir_str.c_str());
    }

    std::string code_object;
    if (!compile_to_amdgpu(module, config->target_arch, code_object)) {
        delete module;
        free(kernel);
        return ROC_ERROR_RUNTIME;
    }

    delete module;

    /* Store code object */
    kernel->code_size = code_object.size();
    kernel->code_object = malloc(kernel->code_size);
    memcpy(kernel->code_object, code_object.data(), kernel->code_size);

    /* Load via HIP runtime */
    /* hipModuleLoadData(&kernel->hip_module, kernel->code_object); */

    #else
    /* 
     * Fallback: Use HIP runtime compilation.
     * In production, pre-compile kernels and load from code objects.
     */
    fprintf(stderr, "Codegen: LLVM backend not enabled. Using HIP runtime path.\n");

    /* The kernel is already compiled in gpu_interpreter.hip */
    /* We just set up the handle for the runtime to use */
    kernel->code_size = 0;
    kernel->code_object = nullptr;
    kernel->hip_module = nullptr;
    kernel->hip_function = nullptr;

    #endif

    *out_kernel = kernel;
    return ROC_OK;
}

void roc_codegen_free_kernel(CompiledKernel* kernel) {
    if (!kernel) return;

    #ifdef ROC_CODEGEN_ENABLE_LLVM
    if (kernel->hip_module) {
        /* hipModuleUnload(kernel->hip_module); */
    }
    #endif

    if (kernel->code_object) free(kernel->code_object);
    if (kernel->kernel_name) free(kernel->kernel_name);
    free(kernel);
}

RocStatus roc_codegen_get_launch_config(const CompiledKernel* kernel,
                                         LaunchConfig* out_config) {
    if (!kernel || !out_config) {
        return ROC_ERROR_INVALID_IR;
    }

    /* Optimal launch config for CDNA3 (MI300) */
    switch (kernel->compiled_arch) {
        case AMDGPU_GFX942:
            out_config->block_dim_x = 256;   /* 4 wavefronts per block */
            out_config->block_dim_y = 1;
            out_config->block_dim_z = 1;
            out_config->grid_dim_x = 1;      /* One block per sequence */
            out_config->grid_dim_y = 1;
            out_config->grid_dim_z = 1;
            out_config->shared_mem_bytes = 64 * 1024;  /* Max LDS */
            break;
        case AMDGPU_GFX90A:
            out_config->block_dim_x = 256;
            out_config->block_dim_y = 1;
            out_config->block_dim_z = 1;
            out_config->grid_dim_x = 1;
            out_config->grid_dim_y = 1;
            out_config->grid_dim_z = 1;
            out_config->shared_mem_bytes = 64 * 1024;
            break;
        default:
            out_config->block_dim_x = 128;
            out_config->block_dim_y = 1;
            out_config->block_dim_z = 1;
            out_config->grid_dim_x = 1;
            out_config->grid_dim_y = 1;
            out_config->grid_dim_z = 1;
            out_config->shared_mem_bytes = 32 * 1024;
            break;
    }

    return ROC_OK;
}

RocStatus roc_codegen_dump_code_object(const CompiledKernel* kernel,
                                        const char* filename) {
    if (!kernel || !filename) {
        return ROC_ERROR_INVALID_IR;
    }

    if (!kernel->code_object || kernel->code_size == 0) {
        fprintf(stderr, "Codegen: No code object to dump\n");
        return ROC_ERROR_RUNTIME;
    }

    FILE* f = fopen(filename, "wb");
    if (!f) {
        return ROC_ERROR_RUNTIME;
    }

    fwrite(kernel->code_object, 1, kernel->code_size, f);
    fclose(f);

    return ROC_OK;
}

RocStatus roc_codegen_query_features(AMDGPUArch arch, 
                                      char* feature_string,
                                      size_t max_len) {
    if (!feature_string || max_len == 0) {
        return ROC_ERROR_INVALID_IR;
    }

    const char* features = arch_features(arch);
    strncpy(feature_string, features, max_len - 1);
    feature_string[max_len - 1] = '\0';

    return ROC_OK;
}
