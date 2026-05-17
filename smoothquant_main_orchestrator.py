"""
main_orchestrator.py
====================
Orchestrator for Modality-Agnostic W8A8 SmoothQuant Compilation.

This script acts as the primary CLI entry point. It dynamically loads 
Models (Vision, Text, or Multimodal), executes memory-safe calibration,
performs structural block-wise alpha optimization, and verifies in-place hardware fusion.

Copyright © 2026. All rights reserved.
"""

import torch
import argparse
import logging
from typing import List, Dict, Tuple, Union, Optional
import json
import time
import copy
from pathlib import Path
from PIL import Image
from enum import Enum
import transformers

print(f"Transformers version: {transformers.__version__}")

from transformers import (
    AutoModelForCausalLM, 
    AutoModelForImageClassification, 
    AutoTokenizer, 
    AutoProcessor,
    AutoConfig
)

# --- Custom Enterprise Compiler Modules ---
from calibration_dataloader import build_calibration_dataloader, Modality
from datsource import build_mock_data, build_real_data
from Smoothquant import SmoothQuantCalibrator, Architecture_Registry, get_compiler_map
from smoothquant_alpha_search import Block_Alpha_Searcher, SearchConfig
from smoothquant_hybrid_fuser import fuse_hybrid_smooth_scales, verify_fusion_integrity, verify_fusion_in_place

# ====================================================================
# ENTERPRISE COMPATIBILITY LAYER (Transformers 4.x vs 5.x)
# ====================================================================
try:
    # Try Transformers 5.x Standard
    from transformers import AutoModelForImageTextToText as AutoMultimodal
    HAS_MULTIMODAL = True
except ImportError:
    try:
        # Fall back to Transformers 4.x Standard
        from transformers import AutoModelForVision2Seq as AutoMultimodal
        HAS_MULTIMODAL = True
    except ImportError:
        HAS_MULTIMODAL = False
        import logging
        logging.getLogger("root").warning("Multimodal compilation disabled. transformers library does not support AutoModelForVision2Seq.")

logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")
log = logging.getLogger("AWQProxy_Compiler_Main")

ALPHA_DEFAULT = 0.5


def find_true_path(model: torch.nn.Module, target_path: str) -> Optional[str]:
    """Helper to safely locate topological paths even if PyTorch adds 'model.' wrappers."""
    all_modules = dict(model.named_modules())
    if not target_path:
        return None
    if target_path in all_modules:
        return target_path
    if f"model.{target_path}" in all_modules:
        return f"model.{target_path}"
    # Fallback safety: look for any path that ends with our target
    for key in all_modules.keys():
        if key.endswith(target_path):
            return key
    return None


def run_smoothquant_pipeline(args):
    """
    A fully generalized, modality-agnostic ML Compiler pipeline.
    Executes Calibration, Alpha-Search, and Hybrid Fusion.
    """
    print("\n" + "="*80)
    print(f" 🚀 STARTING W8A8 SMOOTHQUANT COMPILER")
    print(f" 📦 Model    : {args.model_id}")
    print(f" 👁️  Modality: {args.modality.upper()}")
    print(f" 🧮 dtype    : {args.target_dtype.upper()}")
    print("="*80)

    DTYPE_MAP = {"fp16": torch.float16, "bf16": torch.bfloat16}
    if args.target_dtype not in DTYPE_MAP:
        raise ValueError(f"target_dtype must be 'fp16' or 'bf16', got '{args.target_dtype}'")
    target_dtype = DTYPE_MAP[args.target_dtype]

    # ──────────────────────────────────────────────────────────
    # STEP 1: Load tokenizer / processor + model
    # ──────────────────────────────────────────────────────────
    log.info("Step 1: Loading tokenizer/processor and model...")

    if args.modality == "text":
        processor_or_tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if processor_or_tokenizer.pad_token_id is None:
            processor_or_tokenizer.pad_token_id = processor_or_tokenizer.eos_token_id
        model_class = AutoModelForCausalLM
        
    elif args.modality == "vision":
        processor_or_tokenizer = AutoProcessor.from_pretrained(args.model_id)
        model_class = AutoModelForImageClassification
        
    elif args.modality == "multimodal":
        if not HAS_MULTIMODAL:
            raise ImportError("Transformers library is too old for multimodal models. Run: pip install --upgrade transformers")
        processor_or_tokenizer = AutoProcessor.from_pretrained(args.model_id)
        model_class = AutoMultimodal
        
    else:
        raise ValueError(f"Unsupported modality: {args.modality}")
    
    # Load model with OOM-safe offloading
    model = model_class.from_pretrained(
        args.model_id,
        dtype=target_dtype,
        device_map="auto",
        low_cpu_mem_usage=True,  
        offload_folder="offload", 
    )
    model.eval()
    device = str(next(model.parameters()).device)
    print(f" ⚙️ Primary Execution Device: {device}")

    register_model, resolved_model_type = get_compiler_map(model)
    log.info(f"Architecture dynamically resolved: {resolved_model_type}")
 
    # ──────────────────────────────────────────────────────────
    # STEP 2: Setup Datasource 
    # ──────────────────────────────────────────────────────────
    if args.dataset_path == "mock":
        log.info("Using MOCK data source for rapid validation...")
        data_source = build_mock_data(args)
    else:
        log.info(f"Using REAL data source from: {args.dataset_path}...")
        data_source = build_real_data(args) 

    # ──────────────────────────────────────────────────────────
    # STEP 3: Build Calibration DataLoader & Execute
    # ──────────────────────────────────────────────────────────
    log.info("Step 3: Building calibration DataLoader...")
    modality_enum = Modality(args.modality)
 
    dataloader = build_calibration_dataloader(
        data_source            = data_source,
        modality               = modality_enum,
        processor_or_tokenizer = processor_or_tokenizer,
        stride                 = args.stride,
        batch_size             = args.batch_size,
        seq_len                = args.seq_len,
        max_samples            = args.max_samples,
        image_size             = args.image_size,
        prompt_template        = args.prompt_template,
        num_workers            = args.num_workers
    )
    
    if len(dataloader) == 0:
        raise RuntimeError("❌ ERROR: DataLoader is empty! Check sequence length and batch sizes.")

    calibrator = SmoothQuantCalibrator(model, alpha=ALPHA_DEFAULT)
    n_cal_batches = min(len(dataloader), args.max_samples // args.batch_size)
    
    stats = calibrator.run_calibration(
        dataloader=dataloader,
        device=device,
        n_batches=n_cal_batches
    )
    
    if stats.n_layers_collected == 0:
        raise RuntimeError("Calibration collected 0 layers. Ensure hooks fired correctly.")
    
    act_max_dic  = stats.act_maxes   
    act_mean_dic = stats.act_mean  
    weight_max_dic = stats.weight_maxes

    log.info(f" Calibration Complete: {stats.n_layers_collected} layers | {stats.n_batches_ok} batches")
 
    model = calibrator.model

    # ──────────────────────────────────────────────────────────
    # STEP 4: Modality-Agnostic Block-Wise Alpha Search
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print(f"⚙️ PHASE 3: Block-wise alpha search ({args.search_method.upper()} SEARCH)")
    print("="*70)

    layout = Architecture_Registry[resolved_model_type]
    blocks_to_search = []
    all_modules = dict(model.named_modules())
    
    # 1. Parse Language Model Tower
    llm_path = layout.get("block_path")
    llm_blocks = find_true_path(model, llm_path) if llm_path else None
    if llm_blocks is not None:
        for idx, block in enumerate(all_modules[llm_blocks]):
            blocks_to_search.append((block, f"{llm_path}.{idx}"))

    # 2. Parse Vision Tower
    vision_path = layout.get("vision_path")
    vision_blocks = find_true_path(model, vision_path) if vision_path else None
    if vision_blocks is not None:
        for idx, block in enumerate(all_modules[vision_blocks]):
            blocks_to_search.append((block, f"{vision_path}.{idx}"))

    if not blocks_to_search:
        raise ValueError("CRITICAL: Routing failed. No blocks found for Language or Vision.")

    print(f"🗺️ Path Mapper initialized. Searching {len(blocks_to_search)} total blocks across all modalities.")
    
    search_config = SearchConfig(
        method=args.search_method,    
        alpha_lo=args.alpha_lo,
        alpha_hi=args.alpha_hi,
        n_grid=args.n_grid,        
        ternary_tol=args.ternary_tol,   
        ternary_max_iter=args.ternary_max_iter,
        quantize_bits=8
    )

    optimal_alphas_dict = {}
    optimal_errors_dict = {}
    best_smooth_scales_dict = {}
    optimal_improvements_dict = {}
    block_total_improvements_dict = {}

    for block_idx, (block, block_prefix) in enumerate(blocks_to_search):

        searcher = Block_Alpha_Searcher(
            block=block, registry=Architecture_Registry, strategy=args.search_method,
            model_type=resolved_model_type, default_alpha=ALPHA_DEFAULT, 
            target_dtype=target_dtype, block_prefix=block_prefix
        )
        
        # 1. Execute Search Algorithm
        best_alphas, best_errors, group_improvement, block_total_imp = searcher.search_block(
            weight_max_dict=weight_max_dic, act_max_dict=act_max_dic,
            act_mean_dict=act_mean_dic, cfg=search_config, n_bits=8
        )
        
        # 2. Store Metrics
        optimal_alphas_dict[block_prefix] = best_alphas
        optimal_errors_dict[block_prefix] = best_errors
        optimal_improvements_dict[block_prefix] = group_improvement
        block_total_improvements_dict[block_prefix] = block_total_imp
        
        print(f"✨ BLOCK {block_prefix} TOTAL Improvement BOOST: {block_total_imp*100:.2f}%")
        
        # 3. Compute Final Hardware Scales
        best_smooth_scales = calibrator.compute_smooth_scales(optimal_alphas=best_alphas, eps=1e-5)
        for global_name, scale_tensor in best_smooth_scales.items():
            if f"{block_prefix}." in str(global_name):
                best_smooth_scales_dict[global_str] = scale_tensor

    fp8_layer = layout.get("mlp_fc2", [])
    
    # ──────────────────────────────────────────────────────────
    # POST-COMPILATION SUMMARY & HARDWARE FUSION
    # ──────────────────────────────────────────────────────────
    print("\n" + "="*80)
    print(" 🎉 COMPILATION COMPLETE: Optimal Smooth Scales Discovered")
    print("="*80)

    print(f" 🔹 Total Generated Scales : {len(best_smooth_scales_dict)}")
    print(f" 🔹 Total Optimized Blocks : {len(blocks_to_search)}")

    # Save Payload
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    smoothscale_path = output_dir / "per_group_smoothscale_results.pt"
    
    final_output = {
        "best_alpha_result": optimal_alphas_dict,
        "best_improvement_result": optimal_improvements_dict,
        "best_smoothscale_dict":  best_smooth_scales_dict,
        "model_id": args.model_id
    }
    torch.save(final_output, smoothscale_path)
    log.info(f"Hardware Payload saved securely → {smoothscale_path}")

    # Verify In-Place Math
    print("\n" + "="*70)
    print(f"⚙️ PHASE 4: Fusion Math Verification")
    print("="*70)
    
    is_safe, metrics = verify_fusion_in_place(
        model=model, 
        dataloader=dataloader, 
        smooth_scale_dict=best_smooth_scales_dict, 
        model_type=resolved_model_type, 
        Architecture_Registry=Architecture_Registry, 
        tolerance=5e-2
    ) 

    if is_safe:
        print("   ✅ IDENTITY PRESERVED: Graph topology is safe to quantize!")
    else:
        print("   ❌ IDENTITY BROKEN: Fusion corrupted the local math.")
        
    return final_output


# ==============================================================================
# COMMAND LINE INTERFACE (CLI)
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SmoothQuant Product Graph Compiler")
    
    # 1. Model Parameters  
    # DEFAULT IS SET TO INDUSTRY STANDARD VLM (LLaVA)
    parser.add_argument("--model_id", type=str, default="liuhaotian/llava-v1.5-7b", help="HuggingFace Model ID")
    parser.add_argument("--modality", type=str, choices=["text","vision","multimodal"], default="multimodal", help="Data modality routing flag")
    parser.add_argument("--output_dir", type=str, default="./smoothscale_payloads", help="Directory to save optimal binary payloads")
    parser.add_argument("--target_dtype", type=str, default="fp16", help="Precision format for the physical tensor cores")
    
    # 2. Data Parameters
    parser.add_argument("--dataset_path", type=str, default="default", help="Path to dataset, or 'mock' for synthetic validation")
    parser.add_argument("--stride", type=int, default=64, help="Stride for dataloader")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for calibration profiling")
    parser.add_argument("--seq_len", type=int, default=1024, help="Max sequence length for text/multimodal")
    parser.add_argument("--max_samples", type=int, default=32, help="Max calibration samples to evaluate")
    parser.add_argument("--image_size", type=int, nargs=2, default=[384, 384], help="Image size (H W)")
    parser.add_argument("--prompt_template", type=str, default=None, help="Prompt template for instruction tuning")
    parser.add_argument("--num_workers", type=int, default=0, help="CPU threads for data fetching")
    
    # 3. Search Parameters
    parser.add_argument("--search_method", type=str, choices=["grid", "ternary", "hybrid"], default="hybrid", help="Alpha search optimization strategy")
    parser.add_argument("--alpha_lo", type=float, default=0.1, help="Floor for alpha grid search")
    parser.add_argument("--alpha_hi", type=float, default=0.9, help="Ceiling for alpha grid search")
    parser.add_argument("--n_grid", type=int, default=17, help="Resolution of the search grid")
    parser.add_argument("--ternary_tol", type=float, default=1e-4, help="Stopping threshold for ternary fallback")
    parser.add_argument("--ternary_max_iter", type=int, default=30, help="Max steps for ternary depth search")
   
    args = parser.parse_args()
    Smoothscale_result = run_smoothquant_pipeline(args)
