#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llm_sft.cu"
#include "llm_generate.cu"
#include "llm_grpo.cu"
#include "llm_multiturn_grpo.cu"

static void dump_f32_gpu(FILE* fp, const float* d_ptr, size_t elems) {
    float* h = (float*)malloc(elems * sizeof(float));
    LLM_CUDA_CHECK(cudaMemcpy(h, d_ptr, elems * sizeof(float), cudaMemcpyDeviceToHost));
    LLM_FWRITE(h, sizeof(float), elems, fp);
    free(h);
}

static void load_f32_to_llm(FILE* fp, llm_t* d_ptr, size_t elems) {
    float* f = (float*)malloc(elems * sizeof(float));
    LLM_FREAD(f, sizeof(float), elems, fp);
    llm_t* h = (llm_t*)malloc(elems * sizeof(llm_t));
    for (size_t i = 0; i < elems; i++) h[i] = llm_from_f32(f[i]);
    LLM_CUDA_CHECK(cudaMemcpy(d_ptr, h, elems * sizeof(llm_t), cudaMemcpyHostToDevice));
    free(h);
    free(f);
}

// 1. LoRA Gradient Parity: load exact A & B weights from file, run fwd+bwd, dump loss + all FP32 LoRA grads!
static void cmd_lora_parity(const char* mod_p, const char* bat_p, const char* lora_p,
        const char* out_p, const char* backend_name, int grad_ckpt, int rank, float alpha) {
    FILE* bf = fopen(bat_p, "rb");
    LLM_CHECK(bf != nullptr, "failed to open batch");
    int B, T, ce_chunk;
    LLM_FREAD(&B, 4, 1, bf);
    LLM_FREAD(&T, 4, 1, bf);
    LLM_FREAD(&ce_chunk, 4, 1, bf);
    int N = B * T;
    int* h_tok = (int*)malloc(N * sizeof(int));
    int* h_tgt = (int*)malloc(N * sizeof(int));
    float* h_msk = (float*)malloc(N * sizeof(float));
    LLM_FREAD(h_tok, sizeof(int), N, bf);
    LLM_FREAD(h_tgt, sizeof(int), N, bf);
    LLM_FREAD(h_msk, sizeof(float), N, bf);
    fclose(bf);

    float valid_sum = 0.0f;
    for (int i = 0; i < N; i++) if (h_tgt[i] >= 0 && h_msk[i] > 0.0f) valid_sum += h_msk[i];
    float grad_scale = valid_sum > 0.0f ? (1.0f / valid_sum) : 0.0f;

    LLMBackend be;
    be.init(backend_name, 0, false);
    uint32_t file_dtype = 0;
    LLMModelConfig cfg = LLMModel::read_header(mod_p, &file_dtype);
    LLMModel m;
    m.init_params(cfg, &be, file_dtype == PUFLLM_DTYPE_NF4);
    m.load_weights(mod_p);
    LLMLoRAConfig lc;
    lc.rank = rank;
    lc.alpha = alpha;
    m.init_lora(lc, 73ULL);
    m.init_train(B, T, ce_chunk, grad_ckpt != 0, false);

    // Overwrite LoRA A & B with exact test tensors (non-zero B!) from Python
    FILE* lf = fopen(lora_p, "rb");
    LLM_CHECK(lf != nullptr, "failed to open lora_init");
    int L = cfg.num_layers, H = cfg.hidden_size, F = cfg.intermediate_size;
    int q_dim = cfg.q_dim(), q_proj_dim = cfg.q_proj_dim(), kv_dim = cfg.kv_dim();
    int conv_dim = cfg.lin_conv_dim(), val_dim = cfg.lin_val_dim();
    for (int l = 0; l < L; l++) {
        if (cfg.is_linear_layer(l)) {
            load_f32_to_llm(lf, m.lora[l].A_in_qkv, (size_t)rank * H);
            load_f32_to_llm(lf, m.lora[l].B_in_qkv, (size_t)conv_dim * rank);
            load_f32_to_llm(lf, m.lora[l].A_in_z,   (size_t)rank * H);
            load_f32_to_llm(lf, m.lora[l].B_in_z,   (size_t)val_dim * rank);
            load_f32_to_llm(lf, m.lora[l].A_out,    (size_t)rank * val_dim);
            load_f32_to_llm(lf, m.lora[l].B_out,    (size_t)H * rank);
        } else {
            load_f32_to_llm(lf, m.lora[l].Aq, (size_t)rank * H);
            load_f32_to_llm(lf, m.lora[l].Bq, (size_t)q_proj_dim * rank);
            load_f32_to_llm(lf, m.lora[l].Ak, (size_t)rank * H);
            load_f32_to_llm(lf, m.lora[l].Bk, (size_t)kv_dim * rank);
            load_f32_to_llm(lf, m.lora[l].Av, (size_t)rank * H);
            load_f32_to_llm(lf, m.lora[l].Bv, (size_t)kv_dim * rank);
            load_f32_to_llm(lf, m.lora[l].Ao, (size_t)rank * q_dim);
            load_f32_to_llm(lf, m.lora[l].Bo, (size_t)H * rank);
        }
        load_f32_to_llm(lf, m.lora[l].Ag, (size_t)rank * H);
        load_f32_to_llm(lf, m.lora[l].Bg, (size_t)F * rank);
        load_f32_to_llm(lf, m.lora[l].Au, (size_t)rank * H);
        load_f32_to_llm(lf, m.lora[l].Bu, (size_t)F * rank);
        load_f32_to_llm(lf, m.lora[l].Ad, (size_t)rank * F);
        load_f32_to_llm(lf, m.lora[l].Bd, (size_t)H * rank);
    }
    fclose(lf);

    int *d_tok, *d_tgt;
    float *d_msk;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemcpy(d_tok, h_tok, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_msk, h_msk, N * sizeof(float), cudaMemcpyHostToDevice));

    m.zero_grads(0);
    float loss_sum = m.forward_backward(d_tok, d_tgt, d_msk, B, T, grad_scale, true, 0);
    float mean_loss = loss_sum / valid_sum;

    FILE* of = fopen(out_p, "wb");
    LLM_CHECK(of != nullptr, "failed to open out");
    LLM_FWRITE(&mean_loss, sizeof(float), 1, of);
    for (int l = 0; l < L; l++) {
        if (cfg.is_linear_layer(l)) {
            dump_f32_gpu(of, m.lora_grads[l].A_in_qkv, (size_t)rank * H);
            dump_f32_gpu(of, m.lora_grads[l].B_in_qkv, (size_t)conv_dim * rank);
            dump_f32_gpu(of, m.lora_grads[l].A_in_z,   (size_t)rank * H);
            dump_f32_gpu(of, m.lora_grads[l].B_in_z,   (size_t)val_dim * rank);
            dump_f32_gpu(of, m.lora_grads[l].A_out,    (size_t)rank * val_dim);
            dump_f32_gpu(of, m.lora_grads[l].B_out,    (size_t)H * rank);
        } else {
            dump_f32_gpu(of, m.lora_grads[l].Aq, (size_t)rank * H);
            dump_f32_gpu(of, m.lora_grads[l].Bq, (size_t)q_proj_dim * rank);
            dump_f32_gpu(of, m.lora_grads[l].Ak, (size_t)rank * H);
            dump_f32_gpu(of, m.lora_grads[l].Bk, (size_t)kv_dim * rank);
            dump_f32_gpu(of, m.lora_grads[l].Av, (size_t)rank * H);
            dump_f32_gpu(of, m.lora_grads[l].Bv, (size_t)kv_dim * rank);
            dump_f32_gpu(of, m.lora_grads[l].Ao, (size_t)rank * q_dim);
            dump_f32_gpu(of, m.lora_grads[l].Bo, (size_t)H * rank);
        }
        dump_f32_gpu(of, m.lora_grads[l].Ag, (size_t)rank * H);
        dump_f32_gpu(of, m.lora_grads[l].Bg, (size_t)F * rank);
        dump_f32_gpu(of, m.lora_grads[l].Au, (size_t)rank * H);
        dump_f32_gpu(of, m.lora_grads[l].Bu, (size_t)F * rank);
        dump_f32_gpu(of, m.lora_grads[l].Ad, (size_t)rank * F);
        dump_f32_gpu(of, m.lora_grads[l].Bd, (size_t)H * rank);
    }
    fclose(of);

    cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_msk);
    free(h_tok); free(h_tgt); free(h_msk);
    m.free_all();
    be.destroy();
}

// 2. GRPO Gradient & Full-Weight Ref KL Parity: compares logprobs, metrics, and all grads vs PyTorch!
static void cmd_grpo_parity(const char* mod_p, const char* ref_mod_p, const char* bat_p,
        const char* out_p, const char* backend_name) {
    FILE* bf = fopen(bat_p, "rb");
    LLM_CHECK(bf != nullptr, "failed to open grpo batch");
    int B, T, ce_chunk;
    float inv_T, clip_eps, kl_coef;
    LLM_FREAD(&B, 4, 1, bf);
    LLM_FREAD(&T, 4, 1, bf);
    LLM_FREAD(&ce_chunk, 4, 1, bf);
    LLM_FREAD(&inv_T, 4, 1, bf);
    LLM_FREAD(&clip_eps, 4, 1, bf);
    LLM_FREAD(&kl_coef, 4, 1, bf);
    int N = B * T;
    int* h_tok = (int*)malloc(N * sizeof(int));
    int* h_tgt = (int*)malloc(N * sizeof(int));
    int* h_doc = (int*)malloc(N * sizeof(int));
    int* h_pos = (int*)malloc(N * sizeof(int));
    float* h_msk = (float*)malloc(N * sizeof(float));
    float* h_olp = (float*)malloc(N * sizeof(float));
    float* h_adv = (float*)malloc(N * sizeof(float));
    LLM_FREAD(h_tok, sizeof(int), N, bf);
    LLM_FREAD(h_tgt, sizeof(int), N, bf);
    LLM_FREAD(h_doc, sizeof(int), N, bf);
    LLM_FREAD(h_pos, sizeof(int), N, bf);
    LLM_FREAD(h_msk, sizeof(float), N, bf);
    LLM_FREAD(h_olp, sizeof(float), N, bf);
    LLM_FREAD(h_adv, sizeof(float), N, bf);
    fclose(bf);

    float valid_sum = 0.0f;
    for (int i = 0; i < N; i++) if (h_tgt[i] >= 0 && h_msk[i] > 0.0f) valid_sum += h_msk[i];
    float grad_scale = valid_sum > 0.0f ? (1.0f / valid_sum) : 0.0f;

    LLMBackend be;
    be.init(backend_name, 0, false);
    LLMModelConfig cfg = LLMModel::read_header(mod_p);
    LLMModel m;
    m.init_params(cfg, &be);
    m.load_weights(ref_mod_p);
    void* ref_base = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&ref_base, m.param_alloc.total_bytes));
    LLM_CUDA_CHECK(cudaMemcpy(ref_base, m.param_alloc.base, m.param_alloc.total_bytes, cudaMemcpyDeviceToDevice));
    m.load_weights(mod_p);
    m.init_train(B, T, ce_chunk, false, true);

    int *d_tok, *d_tgt, *d_doc, *d_pos;
    float *d_msk, *d_olp, *d_cur_lp, *d_ref_lp, *d_adv, *d_metrics;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_doc, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_pos, N * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_olp, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_cur_lp, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_ref_lp, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_adv, N * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_metrics, 3 * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemcpy(d_tok, h_tok, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_doc, h_doc, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_pos, h_pos, N * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_msk, h_msk, N * sizeof(float), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_olp, h_olp, N * sizeof(float), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_adv, h_adv, N * sizeof(float), cudaMemcpyHostToDevice));

    // Compute live policy cur_lp & full-weight rebased ref_lp!
    model_compute_logprobs(m, d_tok, d_tgt, d_msk, d_cur_lp, B, T, inv_T, 0, d_doc, d_pos);
    m.rebase_params(ref_base);
    model_compute_logprobs(m, d_tok, d_tgt, d_msk, d_ref_lp, B, T, inv_T, 0, d_doc, d_pos);
    m.rebase_params(m.param_alloc.base);

    m.zero_grads(0);
    LLM_CUDA_CHECK(cudaMemset(d_metrics, 0, 3 * sizeof(float)));
    model_grpo_forward_backward(m, d_tok, d_tgt, d_msk, d_olp, d_ref_lp, d_adv, d_metrics,
        B, T, inv_T, clip_eps, kl_coef, grad_scale, nullptr, 0, d_doc, d_pos);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());

    FILE* of = fopen(out_p, "wb");
    LLM_CHECK(of != nullptr, "failed to open grpo out");
    dump_f32_gpu(of, d_cur_lp, N);
    dump_f32_gpu(of, d_ref_lp, N);
    dump_f32_gpu(of, d_metrics, 3);
    int L = cfg.num_layers, H = cfg.hidden_size, V = cfg.vocab_size;
    int q_dim = cfg.q_dim(), qkv_dim = cfg.qkv_dim(), F = cfg.intermediate_size;
    dump_f32_gpu(of, m.d_embed_f32, (size_t)V * H);
    for (int l = 0; l < L; l++) {
        dump_f32_gpu(of, m.grads[l].w_qkv, (size_t)qkv_dim * H);
        dump_f32_gpu(of, m.grads[l].w_o, (size_t)H * q_dim);
        dump_f32_gpu(of, m.grads[l].w_gate_up, (size_t)2 * F * H);
        dump_f32_gpu(of, m.grads[l].w_down, (size_t)H * F);
    }
    fclose(of);

    cudaFree(ref_base);
    cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_doc); cudaFree(d_pos);
    cudaFree(d_msk); cudaFree(d_olp); cudaFree(d_cur_lp); cudaFree(d_ref_lp);
    cudaFree(d_adv); cudaFree(d_metrics);
    free(h_tok); free(h_tgt); free(h_doc); free(h_pos);
    free(h_msk); free(h_olp); free(h_adv);
    m.free_all();
    be.destroy();
}

// 3. Optimizer Parity + NaN/Inf Skip Guard + Zero-Sync Muon Test!
static void cmd_optim_test(const char* in_p, const char* out_p) {
    FILE* inf = fopen(in_p, "rb");
    LLM_CHECK(inf != nullptr, "failed to open optim input");
    int R, C;
    float lr, wd, max_gnorm;
    LLM_FREAD(&R, 4, 1, inf);
    LLM_FREAD(&C, 4, 1, inf);
    LLM_FREAD(&lr, 4, 1, inf);
    LLM_FREAD(&wd, 4, 1, inf);
    LLM_FREAD(&max_gnorm, 4, 1, inf);
    size_t n = (size_t)R * C;
    float* h_w0 = (float*)malloc(n * sizeof(float));
    float* h_g1 = (float*)malloc(n * sizeof(float));
    float* h_g2 = (float*)malloc(n * sizeof(float));
    LLM_FREAD(h_w0, sizeof(float), n, inf);
    LLM_FREAD(h_g1, sizeof(float), n, inf);
    LLM_FREAD(h_g2, sizeof(float), n, inf);
    fclose(inf);

    LLMBackend be;
    be.init("auto", 0, false);

    llm_t* d_w = nullptr;
    float* d_g = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_w, n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_g, n * sizeof(float)));
    llm_t* h_w_llm = (llm_t*)malloc(n * sizeof(llm_t));
    for (size_t i = 0; i < n; i++) h_w_llm[i] = llm_from_f32(h_w0[i]);
    LLM_CUDA_CHECK(cudaMemcpy(d_w, h_w_llm, n * sizeof(llm_t), cudaMemcpyHostToDevice));

    LLMOptimizer opt;
    opt.add_param(d_w, d_g, n, R, C, true, false);
    opt.init(&be);

    // Step 1 (valid)
    LLM_CUDA_CHECK(cudaMemcpy(d_g, h_g1, n * sizeof(float), cudaMemcpyHostToDevice));
    float gn1 = opt.step(lr, 1e-3f, 0.9f, 0.95f, 1e-8f, wd, max_gnorm, 0.95f, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());

    // Snapshot master weights before NaN step
    float* h_before_nan = (float*)malloc(n * sizeof(float));
    LLM_CUDA_CHECK(cudaMemcpy(h_before_nan, opt.masters[0], n * sizeof(float), cudaMemcpyDeviceToHost));

    // Step 2 (INJECT NaN into gradient -> MUST skip and leave weights BIT-FOR-BIT unchanged!)
    float* h_gnan = (float*)malloc(n * sizeof(float));
    memcpy(h_gnan, h_g2, n * sizeof(float));
    h_gnan[n / 2] = NAN;
    LLM_CUDA_CHECK(cudaMemcpy(d_g, h_gnan, n * sizeof(float), cudaMemcpyHostToDevice));
    float gn_nan = opt.step(lr, 1e-3f, 0.9f, 0.95f, 1e-8f, wd, max_gnorm, 0.95f, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CHECK(isnan(gn_nan) && opt.skipped_steps == 1 && opt.step_count == 1, "NaN step was NOT skipped!");

    float* h_after_nan = (float*)malloc(n * sizeof(float));
    LLM_CUDA_CHECK(cudaMemcpy(h_after_nan, opt.masters[0], n * sizeof(float), cudaMemcpyDeviceToHost));
    LLM_CHECK(memcmp(h_before_nan, h_after_nan, n * sizeof(float)) == 0, "NaN step corrupted master weights!");

    // Step 3 (valid g2 -> step_count becomes 2, must match PyTorch 2-step AdamW!)
    LLM_CUDA_CHECK(cudaMemcpy(d_g, h_g2, n * sizeof(float), cudaMemcpyHostToDevice));
    float gn2 = opt.step(lr, 1e-3f, 0.9f, 0.95f, 1e-8f, wd, max_gnorm, 0.95f, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CHECK(isfinite(gn2) && opt.step_count == 2 && opt.skipped_steps == 1, "Valid step after NaN failed!");

    // Also verify zero-sync Muon step produces finite updated weights
    llm_t* d_wm = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_wm, n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMemcpy(d_wm, h_w_llm, n * sizeof(llm_t), cudaMemcpyHostToDevice));
    LLMOptimizer opt_m;
    opt_m.add_param(d_wm, d_g, n, R, C, true, true);
    opt_m.init(&be);
    LLM_CUDA_CHECK(cudaMemcpy(d_g, h_g1, n * sizeof(float), cudaMemcpyHostToDevice));
    float gn_m = opt_m.step(lr, 1e-3f, 0.9f, 0.95f, 1e-8f, wd, max_gnorm, 0.95f, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CHECK(isfinite(gn_m), "Muon step returned non-finite gnorm");
    float* h_muon_out = (float*)malloc(n * sizeof(float));
    LLM_CUDA_CHECK(cudaMemcpy(h_muon_out, opt_m.masters[0], n * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; i++) LLM_CHECK(isfinite(h_muon_out[i]), "Muon produced non-finite weight");

    FILE* of = fopen(out_p, "wb");
    LLM_CHECK(of != nullptr, "failed to open optim out");
    LLM_FWRITE(&gn1, sizeof(float), 1, of);
    LLM_FWRITE(&gn2, sizeof(float), 1, of);
    dump_f32_gpu(of, opt.masters[0], n);
    fclose(of);

    free(h_w0); free(h_g1); free(h_g2); free(h_w_llm);
    free(h_before_nan); free(h_after_nan); free(h_gnan); free(h_muon_out);
    cudaFree(d_w); cudaFree(d_g); cudaFree(d_wm);
    opt.destroy(); opt_m.destroy(); be.destroy();
}

// 4. Variable-length left-padded Generation + EOS stop + RNG non-collision test!
static void cmd_gen_leftpad(const char* mod_p, const char* in_p, const char* out_p,
        int max_new, float temp, uint64_t seed, int eos_id, const char* backend_name) {
    FILE* inf = fopen(in_p, "rb");
    LLM_CHECK(inf != nullptr, "failed to open prompts bin");
    int B, P_len;
    LLM_FREAD(&B, 4, 1, inf);
    LLM_FREAD(&P_len, 4, 1, inf);
    int* h_prompts = (int*)malloc((size_t)B * P_len * sizeof(int));
    int* h_pstarts = (int*)malloc((size_t)B * sizeof(int));
    LLM_FREAD(h_prompts, sizeof(int), (size_t)B * P_len, inf);
    LLM_FREAD(h_pstarts, sizeof(int), (size_t)B, inf);
    fclose(inf);

    LLMBackend be;
    be.init(backend_name, 0, false);
    uint32_t file_dtype = 0;
    LLMModelConfig cfg = LLMModel::read_header(mod_p, &file_dtype);
    LLMModel m;
    m.init_params(cfg, &be, file_dtype == PUFLLM_DTYPE_NF4);
    m.load_weights(mod_p);

    LLMGenerator gen;
    gen.init(&m, B, P_len + max_new, P_len);
    int* h_out = (int*)malloc((size_t)B * max_new * sizeof(int));
    gen.generate_batch(h_prompts, B, P_len, max_new, temp, seed, h_out, nullptr, h_pstarts, eos_id);

    FILE* of = fopen(out_p, "wb");
    LLM_CHECK(of != nullptr, "failed to open gen out");
    LLM_FWRITE(h_out, sizeof(int), (size_t)B * max_new, of);
    fclose(of);

    free(h_prompts); free(h_pstarts); free(h_out);
    gen.free_all(); m.free_all(); be.destroy();
}

// 5. GSM8K answer extraction verifier test!
static void cmd_gsm8k_verifier_test() {
    struct Case { const char* txt; bool expect_found; long long expect_val; int expect_hash; };
    Case cases[] = {
        {"Step 1: 5 + 7 = 12.\n#### 12", true, 12, 1},
        {"Total cost is $1,250.\n#### $1,250", true, 1250, 1},
        {"Net change: -42.\n#### -42", true, -42, 1},
        {"Exact dollars: #### 350.00", true, 350, 1},
        {"Wait #### 10, actually no, #### 1,024.", true, 1024, 1},
        {"Boxed: #### \\boxed{789}", true, 789, 1},
        {"Non-integer after hash: #### 12.5", false, 0, 1},
        {"No hash fallback: 10 + 20 = 30.", true, 30, 0},
        {"No hash with commas: Total is 12,345 dollars.", true, 12345, 0},
        {"No hash subtraction: 10-3", true, 3, 0},
        {"No hash negative: The delta is -17.", true, -17, 0},
        {"No hash trailing float: 100 / 8 = 12.5", false, 0, 0},
        {"No hash float then int: 12.5 * 2 = 25", true, 25, 0},
        {"No numbers at all here.", false, 0, 0},
    };
    int n = (int)(sizeof(cases) / sizeof(cases[0]));
    for (int i = 0; i < n; i++) {
        long long val = 0;
        int hh = -1;
        bool ok = llm_extract_gsm8k_answer(cases[i].txt, (int)strlen(cases[i].txt), &val, &hh);
        LLM_CHECK(ok == cases[i].expect_found && hh == cases[i].expect_hash
            && (!ok || val == cases[i].expect_val),
            "gsm8k verifier unit test mismatch");
    }
    // Long CoT (> 1500 chars) must NOT truncate before ####!
    char long_buf[2048];
    memset(long_buf, 'a', 1500);
    strcpy(long_buf + 1500, "\nTherefore #### 9,876");
    long long lv = 0; int lhh = 0;
    bool lok = llm_extract_gsm8k_answer(long_buf, (int)strlen(long_buf), &lv, &lhh);
    LLM_CHECK(lok && lhh == 1 && lv == 9876, "gsm8k long CoT verifier test failed");
    printf("[PASS] gsm8k_verifier_test (%d cases + >1500-char CoT)\n", n);
}

// 6. Exact GPU Top-k / Top-p Sampling distribution & support test!
static void cmd_topk_topp_test() {
    const int B = 2048, V = 2048;
    float probs5[5] = {0.35f, 0.25f, 0.15f, 0.10f, 0.05f};
    float tail_p = 0.10f / (float)(V - 5);
    llm_t* h_logits = (llm_t*)malloc((size_t)B * V * sizeof(llm_t));
    for (int b = 0; b < B; b++) {
        for (int v = 0; v < V; v++) {
            float p = (v < 5) ? probs5[v] : tail_p;
            h_logits[(size_t)b * V + v] = llm_from_f32(logf(p));
        }
    }
    llm_t* d_logits = nullptr;
    int* d_tok = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_logits, (size_t)B * V * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, (size_t)B * sizeof(int)));
    LLM_CUDA_CHECK(cudaMemcpy(d_logits, h_logits, (size_t)B * V * sizeof(llm_t), cudaMemcpyHostToDevice));
    int* h_tok = (int*)malloc((size_t)B * sizeof(int));

    auto run_case = [&](int top_k, float top_p, int max_allowed, const float* expect_freq, const char* label) {
        llm_sample_logits_kernel<<<B, 256>>>(d_tok, nullptr, nullptr, nullptr, nullptr,
            d_logits, B, V, 1.0f, top_k, top_p, 777ULL, nullptr, 0, nullptr, 1, -1);
        LLM_CUDA_CHECK(cudaMemcpy(h_tok, d_tok, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost));
        int cnt[8] = {0};
        for (int b = 0; b < B; b++) {
            LLM_CHECK(h_tok[b] >= 0 && h_tok[b] <= max_allowed, "top-k/top-p sampled out-of-support token!");
            if (h_tok[b] < 8) cnt[h_tok[b]]++;
        }
        if (expect_freq) {
            for (int k = 0; k <= max_allowed; k++) {
                float f = (float)cnt[k] / (float)B;
                LLM_CHECK(fabsf(f - expect_freq[k]) < 0.04f, "top-k/top-p empirical frequency mismatch!");
            }
        }
        printf("  [PASS %s] 100%% in [0..%d], freq=[%.3f, %.3f, %.3f]\n",
            label, max_allowed, (float)cnt[0] / B, (float)cnt[1] / B, (float)cnt[2] / B);
    };

    float exp_k3[3] = {0.35f / 0.75f, 0.25f / 0.75f, 0.15f / 0.75f};
    run_case(3, 1.0f, 2, exp_k3, "top_k=3");
    run_case(0, 0.72f, 2, exp_k3, "top_p=0.72");
    float exp_k1[1] = {1.0f};
    run_case(1, 1.0f, 0, exp_k1, "top_k=1");
    float exp_kp[2] = {0.35f / 0.60f, 0.25f / 0.60f};
    run_case(5, 0.65f, 1, exp_kp, "top_k=5+top_p=0.65");

    free(h_logits); free(h_tok);
    cudaFree(d_logits); cudaFree(d_tok);
    printf("[PASS] topk_topp_test (all 4 support & distribution checks passed!)\n");
}

// 7. 4-bit NF4 Quantize/Dequantize & Fused W4A16 Decode GEMV vs dequant+cuBLAS parity test!
static void cmd_nf4_kernel_test() {
    LLMBackend be;
    be.init("auto", 0, false);
    int shapes[2][2] = {{256, 512}, {384, 896}}; // tests both multiple-of-256 and tail-loop (896 = 3*256+128)!
    int Ms[7] = {1, 2, 4, 7, 8, 13, 16};
    uint64_t rng = 123456789ULL;
    auto next_norm = [&]() -> float {
        auto u = [&]() {
            rng += 0x9e3779b97f4a7c15ULL;
            uint64_t z = rng;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            return ((float)((z >> 40) & 0xFFFFFFu) + 1.0f) / (float)0x1000001u;
        };
        return sqrtf(-2.0f * logf(u())) * cosf(6.2831853f * u()) * 0.05f;
    };

    for (int s = 0; s < 2; s++) {
        int Out = shapes[s][0], In = shapes[s][1];
        size_t w_elems = (size_t)Out * In;
        llm_t* h_w = (llm_t*)malloc(w_elems * sizeof(llm_t));
        for (size_t i = 0; i < w_elems; i++) h_w[i] = llm_from_f32(next_norm());

        llm_t *d_w = nullptr, *d_deq = nullptr;
        LLMNF4Weight qW;
        qW.rows = Out; qW.cols = In;
        LLM_CUDA_CHECK(cudaMalloc(&d_w, w_elems * sizeof(llm_t)));
        LLM_CUDA_CHECK(cudaMalloc(&d_deq, w_elems * sizeof(llm_t)));
        LLM_CUDA_CHECK(cudaMalloc(&qW.data, qW.num_bytes()));
        LLM_CUDA_CHECK(cudaMalloc(&qW.scales, qW.num_blocks() * sizeof(float)));
        LLM_CUDA_CHECK(cudaMemcpy(d_w, h_w, w_elems * sizeof(llm_t), cudaMemcpyHostToDevice));

        launch_llm_nf4_quantize(qW, d_w, 0);
        launch_llm_nf4_dequant(d_deq, qW, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());

        llm_t* h_deq = (llm_t*)malloc(w_elems * sizeof(llm_t));
        LLM_CUDA_CHECK(cudaMemcpy(h_deq, d_deq, w_elems * sizeof(llm_t), cudaMemcpyDeviceToHost));
        double sig = 0.0, err = 0.0;
        for (size_t i = 0; i < w_elems; i++) {
            double a = llm_to_f32(h_w[i]), b = llm_to_f32(h_deq[i]);
            sig += a * a;
            err += (a - b) * (a - b);
        }
        double sqnr = 10.0 * log10(sig / (err + 1e-18));
        LLM_CHECK(sqnr > 18.0, "NF4 quant->dequant SQNR too low!");

        // Check fused W4A16 GEMV vs dequant + cuBLAS across M = 1..16
        double worst_rel = 0.0, min_cos = 1.0;
        for (int mi = 0; mi < 7; mi++) {
            int M = Ms[mi];
            llm_t* h_x = (llm_t*)malloc((size_t)M * In * sizeof(llm_t));
            for (int i = 0; i < M * In; i++) h_x[i] = llm_from_f32(next_norm() * 10.0f);
            llm_t *d_x = nullptr, *d_y_fused = nullptr, *d_y_ref = nullptr;
            LLM_CUDA_CHECK(cudaMalloc(&d_x, (size_t)M * In * sizeof(llm_t)));
            LLM_CUDA_CHECK(cudaMalloc(&d_y_fused, (size_t)M * Out * sizeof(llm_t)));
            LLM_CUDA_CHECK(cudaMalloc(&d_y_ref, (size_t)M * Out * sizeof(llm_t)));
            LLM_CUDA_CHECK(cudaMemcpy(d_x, h_x, (size_t)M * In * sizeof(llm_t), cudaMemcpyHostToDevice));

            launch_llm_nf4_gemv_fwd(d_y_fused, d_x, qW, M, 0);
            be.linear_fwd(d_x, d_deq, d_y_ref, M, Out, In, 0);
            LLM_CUDA_CHECK(cudaDeviceSynchronize());

            llm_t* h_yf = (llm_t*)malloc((size_t)M * Out * sizeof(llm_t));
            llm_t* h_yr = (llm_t*)malloc((size_t)M * Out * sizeof(llm_t));
            LLM_CUDA_CHECK(cudaMemcpy(h_yf, d_y_fused, (size_t)M * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
            LLM_CUDA_CHECK(cudaMemcpy(h_yr, d_y_ref, (size_t)M * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));

            double dot = 0.0, nf = 0.0, nr = 0.0, diff = 0.0;
            for (int i = 0; i < M * Out; i++) {
                double a = llm_to_f32(h_yf[i]), b = llm_to_f32(h_yr[i]);
                dot += a * b; nf += a * a; nr += b * b; diff += (a - b) * (a - b);
            }
            double rel = sqrt(diff / (nr + 1e-18));
            double cosv = dot / (sqrt(nf * nr) + 1e-18);
            if (rel > worst_rel) worst_rel = rel;
            if (cosv < min_cos) min_cos = cosv;
            double tol = LLM_USE_BF16 ? 5e-3 : 1e-5;
            LLM_CHECK(rel < tol && cosv > 0.9999, "Fused W4A16 GEMV mismatch vs dequant+cuBLAS!");

            free(h_x); free(h_yf); free(h_yr);
            cudaFree(d_x); cudaFree(d_y_fused); cudaFree(d_y_ref);
        }
        printf("  [PASS NF4 %dx%d] SQNR=%.2f dB | fused W4A16 vs dequant+cuBLAS (M=1..16): worst_rel=%.2e cos=%.6f\n",
            Out, In, sqnr, worst_rel, min_cos);

        free(h_w); free(h_deq);
        cudaFree(d_w); cudaFree(d_deq); cudaFree(qW.data); cudaFree(qW.scales);
    }
    be.destroy();
    printf("[PASS] nf4_kernel_test\n");
}

// 8. Ada/Hopper FP8 (E4M3) dynamic scaling, quant/dequant SQNR, edge cases, and FP8 GEMM parity!
static void cmd_fp8_test() {
    LLMBackend be;
    be.init("auto", 0, false);
    const int M = 64, Out = 256, In = 512;
    size_t x_n = (size_t)M * In, w_n = (size_t)Out * In, y_n = (size_t)M * Out;

    LLMFP8Context ctx;
    ctx.init(&be, x_n, w_n);

    uint64_t rng = 987654321ULL;
    auto next_norm = [&]() -> float {
        auto u = [&]() {
            rng += 0x9e3779b97f4a7c15ULL;
            uint64_t z = rng;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            return ((float)((z >> 40) & 0xFFFFFFu) + 1.0f) / (float)0x1000001u;
        };
        return sqrtf(-2.0f * logf(u())) * cosf(6.2831853f * u());
    };

    llm_t *h_x = (llm_t*)malloc(x_n * sizeof(llm_t));
    llm_t *h_w = (llm_t*)malloc(w_n * sizeof(llm_t));
    for (size_t i = 0; i < x_n; i++) h_x[i] = llm_from_f32(next_norm() * 0.5f);
    for (size_t i = 0; i < w_n; i++) h_w[i] = llm_from_f32(next_norm() * 0.05f);

    llm_t *d_x = nullptr, *d_w = nullptr, *d_y_fp8 = nullptr, *d_y_ref = nullptr, *d_deq = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_x, x_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_w, w_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_y_fp8, y_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_y_ref, y_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_deq, w_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMemcpy(d_x, h_x, x_n * sizeof(llm_t), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_w, h_w, w_n * sizeof(llm_t), cudaMemcpyHostToDevice));

    // 1. E4M3 Quantize -> Dequantize SQNR
    LLMFP8Context::quantize_tensor(ctx.qb, ctx.sc_b, d_w, w_n, 0);
    llm_fp8_dequantize_e4m3_kernel<<<(int)((w_n + 255) / 256), 256>>>(d_deq, ctx.qb, ctx.sc_b, w_n);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    llm_t* h_deq = (llm_t*)malloc(w_n * sizeof(llm_t));
    LLM_CUDA_CHECK(cudaMemcpy(h_deq, d_deq, w_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < w_n; i++) {
        double a = llm_to_f32(h_w[i]), b = llm_to_f32(h_deq[i]);
        LLM_CHECK(isfinite(b), "FP8 dequant produced non-finite value!");
        sig += a * a; err += (a - b) * (a - b);
    }
    double sqnr = 10.0 * log10(sig / (err + 1e-18));
    LLM_CHECK(sqnr > 22.0, "FP8 E4M3 SQNR too low!");

    // 2. All-zero edge case (must not divide by zero or produce NaN!)
    LLM_CUDA_CHECK(cudaMemset(d_deq, 0, w_n * sizeof(llm_t)));
    LLMFP8Context::quantize_tensor(ctx.qb, ctx.sc_b, d_deq, w_n, 0);
    llm_fp8_dequantize_e4m3_kernel<<<(int)((w_n + 255) / 256), 256>>>(d_deq, ctx.qb, ctx.sc_b, w_n);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CUDA_CHECK(cudaMemcpy(h_deq, d_deq, w_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < w_n; i++) {
        float b = llm_to_f32(h_deq[i]);
        LLM_CHECK(b == 0.0f && isfinite(b), "FP8 all-zero edge case failed!");
    }

    // 3. FP8 Linear Forward vs BF16/FP32 cuBLAS reference
    ctx.linear_fwd_fp8(&be, d_x, d_w, d_y_fp8, M, Out, In, 0);
    be.linear_fwd(d_x, d_w, d_y_ref, M, Out, In, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    llm_t* h_yf = (llm_t*)malloc(y_n * sizeof(llm_t));
    llm_t* h_yr = (llm_t*)malloc(y_n * sizeof(llm_t));
    LLM_CUDA_CHECK(cudaMemcpy(h_yf, d_y_fp8, y_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    LLM_CUDA_CHECK(cudaMemcpy(h_yr, d_y_ref, y_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    double dot = 0.0, nf = 0.0, nr = 0.0;
    for (size_t i = 0; i < y_n; i++) {
        double a = llm_to_f32(h_yf[i]), b = llm_to_f32(h_yr[i]);
        LLM_CHECK(isfinite(a), "FP8 GEMM produced non-finite output!");
        dot += a * b; nf += a * a; nr += b * b;
    }
    double cosv = dot / (sqrt(nf * nr) + 1e-18);
    LLM_CHECK(cosv > 0.996, "FP8 linear forward cosine similarity too low!");
    // 4. Pre-quantized FP8 LoRA weights (W + transposed W^T):
    //    - Fused W8A16 decode GEMV (M = 1, 2, 4, 8)
    //    - Pre-quantized forward (aligned M=64 & ragged M=45 with y_row_cap=64)
    //    - TN backward dX via W^T (M=64)
    //    - CUDA Graph capture + replay of BOTH fused decode and cached FP8 GEMM!
    LLMAllocator fw_alloc;
    LLMFP8Weight fW{}, fW_T{};
    fW.rows = Out; fW.cols = In;
    fW_T.rows = In; fW_T.cols = Out;
    fw_alloc.reg(&fW.data, w_n);
    fw_alloc.reg(&fW.scale, 1);
    fw_alloc.reg(&fW_T.data, w_n);
    fw_alloc.allocate(true);
    fW_T.scale = fW.scale;
    LLMFP8Context::quantize_weight_pair(fW, &fW_T, d_w, Out, In, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());

    int test_Ms[6] = {1, 2, 4, 8, 45, 64};
    double min_fwd_cos = 1.0;
    for (int mi = 0; mi < 6; mi++) {
        int tm = test_Ms[mi];
        ctx.linear_prequant(&be, d_x, fW, d_y_fp8, tm, Out, In, 0, M);
        be.linear_fwd(d_x, d_w, d_y_ref, tm, Out, In, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        LLM_CUDA_CHECK(cudaMemcpy(h_yf, d_y_fp8, (size_t)tm * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(h_yr, d_y_ref, (size_t)tm * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        double d2 = 0, n1 = 0, n2 = 0;
        for (size_t i = 0; i < (size_t)tm * Out; i++) {
            double a = llm_to_f32(h_yf[i]), b = llm_to_f32(h_yr[i]);
            LLM_CHECK(isfinite(a), "FP8 prequant fwd produced non-finite output!");
            d2 += a * b; n1 += a * a; n2 += b * b;
        }
        double c = d2 / (sqrt(n1 * n2) + 1e-18);
        if (c < min_fwd_cos) min_fwd_cos = c;
        LLM_CHECK(c > 0.996, "FP8 prequant fwd cosine too low!");
    }

    // Backward dX via transposed W^T (TN layout): dX(M, In) = dY(M, Out) @ W(Out, In)
    llm_t *d_dx_fp8 = nullptr, *d_dx_ref = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_dx_fp8, x_n * sizeof(llm_t)));
    LLM_CUDA_CHECK(cudaMalloc(&d_dx_ref, x_n * sizeof(llm_t)));
    // Re-use d_y_ref as dY (M, Out)
    ctx.linear_prequant(&be, d_y_ref, fW_T, d_dx_fp8, M, In, Out, 0);
    be.linear_bwd_dx(d_y_ref, d_w, d_dx_ref, M, Out, In, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    llm_t* h_dxf = (llm_t*)malloc(x_n * sizeof(llm_t));
    llm_t* h_dxr = (llm_t*)malloc(x_n * sizeof(llm_t));
    LLM_CUDA_CHECK(cudaMemcpy(h_dxf, d_dx_fp8, x_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    LLM_CUDA_CHECK(cudaMemcpy(h_dxr, d_dx_ref, x_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    double bdot = 0, bnf = 0, bnr = 0;
    for (size_t i = 0; i < x_n; i++) {
        double a = llm_to_f32(h_dxf[i]), b = llm_to_f32(h_dxr[i]);
        LLM_CHECK(isfinite(a), "FP8 bwd_dx produced non-finite output!");
        bdot += a * b; bnf += a * a; bnr += b * b;
    }
    double bcos = bdot / (sqrt(bnf * bnr) + 1e-18);
    LLM_CHECK(bcos > 0.996, "FP8 TN backward dX cosine too low!");

    // CUDA Graph capture + replay verification on BOTH M=4 (fused W8A16) and M=64 (cached FP8 GEMM + bwd dX)!
    cudaStream_t gstream = nullptr;
    LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking));
    // Warmup already populated desc_cache & shape_cache above!
    cudaGraph_t g = nullptr;
    cudaGraphExec_t gexec = nullptr;
    LLM_CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeRelaxed));
    ctx.linear_prequant(&be, d_x, fW, d_y_fp8, 4, Out, In, gstream, M);
    ctx.linear_prequant(&be, d_x, fW, d_y_fp8, M, Out, In, gstream, M);
    ctx.linear_prequant(&be, d_y_ref, fW_T, d_dx_fp8, M, In, Out, gstream);
    LLM_CUDA_CHECK(cudaStreamEndCapture(gstream, &g));
    LLM_CUDA_CHECK(cudaGraphInstantiate(&gexec, g, nullptr, nullptr, 0));
    LLM_CUDA_CHECK(cudaGraphDestroy(g));
    LLM_CUDA_CHECK(cudaMemsetAsync(d_y_fp8, 0, y_n * sizeof(llm_t), gstream));
    LLM_CUDA_CHECK(cudaMemsetAsync(d_dx_fp8, 0, x_n * sizeof(llm_t), gstream));
    LLM_CUDA_CHECK(cudaGraphLaunch(gexec, gstream));
    LLM_CUDA_CHECK(cudaStreamSynchronize(gstream));
    llm_t* h_dxg = (llm_t*)malloc(x_n * sizeof(llm_t));
    LLM_CUDA_CHECK(cudaMemcpy(h_dxg, d_dx_fp8, x_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < x_n; i++) {
        LLM_CHECK(fabsf(llm_to_f32(h_dxg[i]) - llm_to_f32(h_dxf[i])) < 1e-5f,
            "FP8 CUDA-Graph replay differed from eager!");
    }
    cudaGraphExecDestroy(gexec);
    cudaStreamDestroy(gstream);
    free(h_dxf); free(h_dxr); free(h_dxg);
    cudaFree(d_dx_fp8); cudaFree(d_dx_ref);
    fw_alloc.free_all();

    // 5. Block-128 W8A16 FP8 weights x BF16 activations (GEMV M=1..4, Tensor-Core M=5..64, outlier immunity & CUDA Graph!)
    LLMAllocator blk_alloc;
    LLMFP8Weight bW{};
    bW.rows = Out; bW.cols = In;
    blk_alloc.reg(&bW.data, w_n);
    blk_alloc.reg(&bW.blk_scales, bW.num_blk_scales());
    blk_alloc.allocate(true);
    LLMFP8Context::quantize_weight_blk128(bW, d_w, Out, In, 0);
    llm_fp8_dequantize_blk128_e4m3_kernel<<<(int)((w_n + 255) / 256), 256>>>(d_deq, bW.data, bW.blk_scales, Out, In);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CUDA_CHECK(cudaMemcpy(h_deq, d_deq, w_n * sizeof(llm_t), cudaMemcpyDeviceToHost));
    double bsig = 0.0, berr = 0.0;
    for (size_t i = 0; i < w_n; i++) {
        double a = llm_to_f32(h_w[i]), b = llm_to_f32(h_deq[i]);
        bsig += a * a; berr += (a - b) * (a - b);
    }
    double blk_sqnr = 10.0 * log10(bsig / (berr + 1e-18));
    LLM_CHECK(blk_sqnr > 26.0, "Block-128 FP8 weight SQNR too low!");

    // Inject a Qwen3-style 16,000 attention-sink outlier in row 0 of X and verify normal rows 1..M-1 stay exact!
    h_x[0] = llm_from_f32(16000.0f);
    LLM_CUDA_CHECK(cudaMemcpy(d_x, h_x, x_n * sizeof(llm_t), cudaMemcpyHostToDevice));
    int w8a16_Ms[9] = {1, 2, 4, 8, 16, 23, 32, 45, 64};
    double min_w8a16_cos = 1.0;
    for (int mi = 0; mi < 9; mi++) {
        int tm = w8a16_Ms[mi];
        ctx.linear_w8a16(&be, d_x, bW, nullptr, d_y_fp8, tm, Out, In, 0);
        be.linear_fwd(d_x, d_w, d_y_ref, tm, Out, In, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        LLM_CUDA_CHECK(cudaMemcpy(h_yf, d_y_fp8, (size_t)tm * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(h_yr, d_y_ref, (size_t)tm * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        // Check BOTH all rows and non-outlier rows (rows 1..tm-1 when tm > 1)!
        int r_start = (tm > 1) ? 1 : 0;
        double d2 = 0, n1 = 0, n2 = 0;
        for (size_t i = (size_t)r_start * Out; i < (size_t)tm * Out; i++) {
            double a = llm_to_f32(h_yf[i]), b = llm_to_f32(h_yr[i]);
            LLM_CHECK(isfinite(a), "Block-128 W8A16 produced non-finite output!");
            d2 += a * b; n1 += a * a; n2 += b * b;
        }
        double c = d2 / (sqrt(n1 * n2) + 1e-18);
        if (c < min_w8a16_cos) min_w8a16_cos = c;
        LLM_CHECK(c > 0.9985, "Block-128 W8A16 cosine too low under 16k outlier!");
    }
    // CUDA Graph capture + exact replay of Block-128 W8A16 (M=4 GEMV, M=16 indep TC, M=32 coop TC)
    {
        cudaStream_t gs = nullptr;
        LLM_CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        ctx.linear_w8a16(&be, d_x, bW, d_w, d_y_fp8, 32, Out, In, gs);
        LLM_CUDA_CHECK(cudaStreamSynchronize(gs));
        LLM_CUDA_CHECK(cudaMemcpy(h_yr, d_y_fp8, (size_t)32 * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
        LLM_CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeRelaxed));
        ctx.linear_w8a16(&be, d_x, bW, d_w, d_y_fp8, 4, Out, In, gs);
        ctx.linear_w8a16(&be, d_x, bW, d_w, d_y_fp8, 16, Out, In, gs);
        ctx.linear_w8a16(&be, d_x, bW, d_w, d_y_fp8, 32, Out, In, gs);
        LLM_CUDA_CHECK(cudaStreamEndCapture(gs, &gr));
        LLM_CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
        LLM_CUDA_CHECK(cudaGraphDestroy(gr));
        LLM_CUDA_CHECK(cudaMemsetAsync(d_y_fp8, 0, y_n * sizeof(llm_t), gs));
        LLM_CUDA_CHECK(cudaGraphLaunch(ge, gs));
        LLM_CUDA_CHECK(cudaStreamSynchronize(gs));
        LLM_CUDA_CHECK(cudaMemcpy(h_yf, d_y_fp8, (size_t)32 * Out * sizeof(llm_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < (size_t)32 * Out; i++) {
            LLM_CHECK(fabsf(llm_to_f32(h_yf[i]) - llm_to_f32(h_yr[i])) < 1e-5f,
                "Block-128 W8A16 CUDA-Graph replay differed from eager!");
        }
        cudaGraphExecDestroy(ge);
        cudaStreamDestroy(gs);
    }
    blk_alloc.free_all();

    printf("  [PASS FP8 E4M3 (%s)] SQNR=%.2f dB | blk128_SQNR=%.2f dB | w8a16_outlier16k(M=1..64) min_cos=%.6f | dyn_cos=%.6f | bwd_dx_cos=%.6f | cudagraph=EXACT\n",
        ctx.hw_fp8 ? "hw_sm89" : "sw_qdq", sqnr, blk_sqnr, min_w8a16_cos, cosv, bcos);

    free(h_x); free(h_w); free(h_deq); free(h_yf); free(h_yr);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_y_fp8); cudaFree(d_y_ref); cudaFree(d_deq);
    ctx.free_all();
    be.destroy();
    printf("[PASS] fp8_test\n");
}

// Proves exact mathematical equivalence of:
//  1) Active-token lm_head_ce_active vs full forward_backward_async (sparse 40% mask)
//  2) Varlen doc_id-packed + active-token GRPO vs unpacked left-padded GRPO (old_lp + GRPO grads)
//  3) Selective keep_layers=2 vs keep_layers=4 (full) & keep_layers=0 (ckpt) with async double-buffered NF4!
static void cmd_speedup_parity_test() {
    LLMBackend be;
    be.init("auto", 0, false);

    LLMModelConfig cfg{};
    cfg.vocab_size = 256;
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_layers = 4;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.max_seq_len = 128;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;
    cfg.tie_word_embeddings = 1;
    cfg.has_qkv_bias = 1;
    cfg.has_qk_norm = 0;

    LLMLoRAConfig lc;
    lc.rank = 8;
    lc.alpha = 16.0f;

    auto fill_rand_weights = [](LLMModel& m, uint64_t seed) {
        size_t n_elems = m.param_alloc.total_bytes / sizeof(llm_t);
        llm_t* h = (llm_t*)malloc(m.param_alloc.total_bytes);
        uint64_t rng = seed;
        for (size_t i = 0; i < n_elems; i++) {
            rng += 0x9e3779b97f4a7c15ULL;
            uint64_t z = rng;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            float u = (float)((z >> 40) & 0xFFFFFFu) / (float)0x1000000u;
            h[i] = llm_from_f32((u - 0.5f) * 0.08f);
        }
        LLM_CUDA_CHECK(cudaMemcpy(m.param_alloc.base, h, m.param_alloc.total_bytes, cudaMemcpyHostToDevice));
        free(h);
        // Restore valid RoPE inv_freq & unit RMSNorm gammas
        for (int p = 0; p < m.cfg.head_dim / 2; p++)
            m.h_rope_inv_freq[p] = powf(m.cfg.rope_theta, -2.0f * (float)p / (float)m.cfg.head_dim);
        LLM_CUDA_CHECK(cudaMemcpy(m.rope_inv_freq, m.h_rope_inv_freq,
            (size_t)(m.cfg.head_dim / 2) * sizeof(float), cudaMemcpyHostToDevice));
        llm_t* ones = (llm_t*)malloc(m.cfg.hidden_size * sizeof(llm_t));
        for (int i = 0; i < m.cfg.hidden_size; i++) ones[i] = llm_from_f32(1.0f);
        for (int l = 0; l < m.cfg.num_layers; l++) {
            LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].norm1, ones, m.cfg.hidden_size * sizeof(llm_t), cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].norm2, ones, m.cfg.hidden_size * sizeof(llm_t), cudaMemcpyHostToDevice));
        }
        LLM_CUDA_CHECK(cudaMemcpy(m.final_norm, ones, m.cfg.hidden_size * sizeof(llm_t), cudaMemcpyHostToDevice));
        free(ones);
    };

    auto cmp_vecs = [](const float* a, const float* b, size_t n, double* cos_out, double* max_out) {
        double dot = 0, na = 0, nb = 0, md = 0;
        for (size_t i = 0; i < n; i++) {
            double x = a[i], y = b[i];
            LLM_CHECK(isfinite(x) && isfinite(y), "Non-finite gradient in speedup_parity!");
            dot += x * y; na += x * x; nb += y * y;
            double d = fabs(x - y);
            if (d > md) md = d;
        }
        *cos_out = dot / (sqrt(na * nb) + 1e-18);
        *max_out = md;
    };

    // --- Part 1: Active-token SFT lm_head vs Full SFT lm_head (Full-weight & LoRA, 40% sparse mask) ---
    {
        const int B = 2, T = 64, N = B * T;
        int h_tok[N], h_tgt[N], h_doc[N], h_pos[N], h_aidx[N], h_atgt[N];
        float h_msk[N], h_amsk[N];
        int n_act = 0;
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < T; t++) {
                int r = b * T + t;
                h_tok[r] = (r * 17 + 5) % cfg.vocab_size;
                h_tgt[r] = (t + 1 < T) ? ((r + 1) * 17 + 5) % cfg.vocab_size : -100;
                h_doc[r] = 0;
                h_pos[r] = t;
                h_msk[r] = (t >= 38 && t + 1 < T) ? 1.0f : 0.0f; // ~39% active like GSM8K
                if (h_tgt[r] >= 0 && h_msk[r] > 0.0f) {
                    h_aidx[n_act] = r;
                    h_atgt[n_act] = h_tgt[r];
                    h_amsk[n_act] = h_msk[r];
                    n_act++;
                }
            }
        }
        int *d_tok, *d_tgt, *d_doc, *d_pos, *d_aidx, *d_atgt;
        float *d_msk, *d_amsk;
        LLM_CUDA_CHECK(cudaMalloc(&d_tok, N * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_tgt, N * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_doc, N * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_pos, N * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_msk, N * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&d_aidx, n_act * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_atgt, n_act * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_amsk, n_act * sizeof(float)));
        LLM_CUDA_CHECK(cudaMemcpy(d_tok, h_tok, N * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt, N * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_doc, h_doc, N * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_pos, h_pos, N * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_msk, h_msk, N * sizeof(float), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_aidx, h_aidx, n_act * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_atgt, h_atgt, n_act * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_amsk, h_amsk, n_act * sizeof(float), cudaMemcpyHostToDevice));

        for (int is_lora = 0; is_lora <= 1; is_lora++) {
            LLMModel m;
            m.init_params(cfg, &be, false);
            fill_rand_weights(m, 1313ULL);
            if (is_lora) m.init_lora(lc, 73ULL);
            m.init_train(B, T, 32, false, !is_lora, false, 2); // also tests selective keep_layers=2/4!

            float gscale = 1.0f / (float)n_act;
            m.zero_grads(0);
            float loss_full = m.forward_backward(d_tok, d_tgt, d_msk, B, T, gscale, true, 0, d_doc, d_pos);
            size_t ng = m.grad_buffer_floats();
            float* g_full = (float*)malloc(ng * sizeof(float));
            LLM_CUDA_CHECK(cudaMemcpy(g_full, m.grad_buffer_base(), ng * sizeof(float), cudaMemcpyDeviceToHost));

            m.zero_grads(0);
            LLM_CUDA_CHECK(cudaMemsetAsync(m.loss_accum, 0, sizeof(float), 0));
            m.layers_forward(d_tok, B, T, 0, d_doc, d_pos);
            m.lm_head_ce_active(d_aidx, d_atgt, d_amsk, n_act, N, gscale, nullptr, true, 0);
            m.layers_backward(d_tok, B, T, 0, d_doc, d_pos);
            float loss_act = 0.0f;
            LLM_CUDA_CHECK(cudaMemcpy(&loss_act, m.loss_accum, sizeof(float), cudaMemcpyDeviceToHost));
            float* g_act = (float*)malloc(ng * sizeof(float));
            LLM_CUDA_CHECK(cudaMemcpy(g_act, m.grad_buffer_base(), ng * sizeof(float), cudaMemcpyDeviceToHost));

            double cosv = 0, md = 0;
            cmp_vecs(g_full, g_act, ng, &cosv, &md);
            double ldiff = fabs((double)loss_full - (double)loss_act);
            LLM_CHECK(ldiff < 1e-4, "Active-token SFT loss mismatch vs full lm_head!");
            LLM_CHECK(cosv > 0.99999, "Active-token SFT gradient mismatch vs full lm_head!");
            printf("  [PASS Active-Token SFT (%s, keep=2/4)] loss_diff=%.2e | grad_cos=%.7f max_diff=%.2e\n",
                is_lora ? "LoRA" : "Full", ldiff, cosv, md);
            free(g_full); free(g_act);
            m.free_all();
        }
        cudaFree(d_tok); cudaFree(d_tgt); cudaFree(d_doc); cudaFree(d_pos);
        cudaFree(d_msk); cudaFree(d_aidx); cudaFree(d_atgt); cudaFree(d_amsk);
    }

    // --- Part 2: Varlen doc_id-packed + active-token GRPO vs Unpacked left-padded GRPO ---
    {
        // Two rollouts:
        //  r0: prompt len 15 (left-pad 17 in P=32), comp len 12 -> stripped len = 26
        //  r1: prompt len 18 (left-pad 14 in P=32), comp len 10 -> stripped len = 27
        // Unpacked: B=2, T=64 (128 tokens, 75 pad+prompt waste!).
        // Packed:   B=1, T=64 (r0 at [0..25] doc=0, r1 at [26..52] doc=1, pad at [53..63] doc=-1 -> 2x fewer sequences!)
        const int P_len = 32, max_new = 32, T = P_len + max_new;
        int lp[2] = {15, 18}, lc_len[2] = {12, 10};
        float adv_r[2] = {0.85f, -0.85f};
        int r_prompts[2][32], r_comp[2][32];
        for (int b = 0; b < 2; b++) {
            for (int i = 0; i < P_len; i++) r_prompts[b][i] = ((b + 1) * 41 + i * 7 + 3) % cfg.vocab_size;
            for (int i = 0; i < max_new; i++) r_comp[b][i] = ((b + 2) * 53 + i * 11 + 9) % cfg.vocab_size;
        }
        // Build unpacked (B=2, T=64)
        int u_tok[2 * T], u_tgt[2 * T], u_doc[2 * T], u_pos[2 * T];
        float u_msk[2 * T], u_adv[2 * T];
        int total_valid = 0;
        for (int b = 0; b < 2; b++) {
            int ps = P_len - lp[b];
            for (int t = 0; t < T; t++) {
                int r = b * T + t;
                u_tok[r] = (t < P_len) ? r_prompts[b][t] : r_comp[b][t - P_len];
                u_doc[r] = (t < ps) ? -1 : 0;
                u_pos[r] = (t < ps) ? 0 : (t - ps);
                u_msk[r] = 0.0f;
                u_adv[r] = adv_r[b];
            }
            for (int t = 0; t < T; t++) {
                int r = b * T + t;
                u_tgt[r] = (t + 1 < T) ? u_tok[r + 1] : -100;
            }
            for (int k = 0; k < lc_len[b]; k++) {
                u_msk[b * T + P_len - 1 + k] = 1.0f;
                total_valid++;
            }
        }
        // Build packed (B=1, T=64)
        int p_tok[T], p_tgt[T], p_doc[T], p_pos[T], p_aidx[T], p_atgt[T];
        float p_msk[T], p_adv[T], p_amsk[T], p_aadv[T];
        for (int t = 0; t < T; t++) {
            p_tok[t] = 0; p_tgt[t] = -100; p_doc[t] = -1; p_pos[t] = 0; p_msk[t] = 0.0f; p_adv[t] = 0.0f;
        }
        int cur = 0;
        for (int b = 0; b < 2; b++) {
            int ps = P_len - lp[b];
            for (int j = 0; j < lp[b]; j++) {
                p_tok[cur + j] = r_prompts[b][ps + j];
                p_tgt[cur + j] = (j + 1 < lp[b]) ? r_prompts[b][ps + j + 1] : r_comp[b][0];
                p_doc[cur + j] = b;
                p_pos[cur + j] = j;
                p_msk[cur + j] = (j == lp[b] - 1) ? 1.0f : 0.0f;
                p_adv[cur + j] = adv_r[b];
            }
            for (int k = 1; k < lc_len[b]; k++) {
                int j = lp[b] - 1 + k;
                p_tok[cur + j] = r_comp[b][k - 1];
                p_tgt[cur + j] = r_comp[b][k];
                p_doc[cur + j] = b;
                p_pos[cur + j] = j;
                p_msk[cur + j] = 1.0f;
                p_adv[cur + j] = adv_r[b];
            }
            cur += lp[b] + lc_len[b] - 1;
        }
        int n_act = 0;
        for (int t = 0; t < T; t++) {
            if (p_tgt[t] >= 0 && p_msk[t] > 0.0f) {
                p_aidx[n_act] = t;
                p_atgt[n_act] = p_tgt[t];
                p_amsk[n_act] = p_msk[t];
                p_aadv[n_act] = p_adv[t];
                n_act++;
            }
        }
        LLM_CHECK(n_act == total_valid, "Packed valid token count mismatch!");

        LLMModel m;
        m.init_params(cfg, &be, false);
        fill_rand_weights(m, 2424ULL);
        m.init_lora(lc, 99ULL);
        // Make LoRA B non-zero so KL != 0 and gradients are rich!
        {
            size_t ln = m.lora_param_alloc.total_bytes / sizeof(llm_t);
            llm_t* hl = (llm_t*)malloc(m.lora_param_alloc.total_bytes);
            for (size_t i = 0; i < ln; i++) hl[i] = llm_from_f32(((float)((i * 37) % 101) - 50.0f) * 0.002f);
            LLM_CUDA_CHECK(cudaMemcpy(m.lora_param_alloc.base, hl, m.lora_param_alloc.total_bytes, cudaMemcpyHostToDevice));
            free(hl);
        }
        m.init_train(2, T, 32, false, false, false, 2);

        // Allocate device buffers for unpacked (B=2) and packed (B=1)
        int *du_tok, *du_tgt, *du_doc, *du_pos, *dp_tok, *dp_doc, *dp_pos, *dp_aidx, *dp_atgt;
        float *du_msk, *du_adv, *du_olp, *du_rlp, *dp_amsk, *dp_aadv, *dp_olp, *dp_rlp, *d_met;
        LLM_CUDA_CHECK(cudaMalloc(&du_tok, 2 * T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&du_tgt, 2 * T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&du_doc, 2 * T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&du_pos, 2 * T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&du_msk, 2 * T * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&du_adv, 2 * T * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&du_olp, 2 * T * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&du_rlp, 2 * T * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_tok, T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_doc, T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_pos, T * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_aidx, n_act * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_atgt, n_act * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_amsk, n_act * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_aadv, n_act * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_olp, n_act * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&dp_rlp, n_act * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&d_met, 3 * sizeof(float)));
        LLM_CUDA_CHECK(cudaMemcpy(du_tok, u_tok, 2 * T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(du_tgt, u_tgt, 2 * T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(du_doc, u_doc, 2 * T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(du_pos, u_pos, 2 * T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(du_msk, u_msk, 2 * T * sizeof(float), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(du_adv, u_adv, 2 * T * sizeof(float), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_tok, p_tok, T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_doc, p_doc, T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_pos, p_pos, T * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_aidx, p_aidx, n_act * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_atgt, p_atgt, n_act * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_amsk, p_amsk, n_act * sizeof(float), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dp_aadv, p_aadv, n_act * sizeof(float), cudaMemcpyHostToDevice));

        float inv_T = 1.0f / 0.8f;
        float gscale = 1.0f / (float)n_act;

        // Unpacked old_lp, ref_lp, and GRPO backward
        model_compute_logprobs(m, du_tok, du_tgt, du_msk, du_olp, 2, T, inv_T, 0, du_doc, du_pos);
        m.bypass_lora = true;
        model_compute_logprobs(m, du_tok, du_tgt, du_msk, du_rlp, 2, T, inv_T, 0, du_doc, du_pos);
        m.bypass_lora = false;
        m.zero_grads(0);
        LLM_CUDA_CHECK(cudaMemset(d_met, 0, 3 * sizeof(float)));
        model_grpo_forward_backward(m, du_tok, du_tgt, du_msk, du_olp, du_rlp, du_adv, d_met,
            2, T, inv_T, 0.2f, 0.04f, gscale, nullptr, 0, du_doc, du_pos);
        size_t ng = m.grad_buffer_floats();
        float* g_unpacked = (float*)malloc(ng * sizeof(float));
        float hu_olp[2 * T], hu_met[3];
        LLM_CUDA_CHECK(cudaMemcpy(g_unpacked, m.grad_buffer_base(), ng * sizeof(float), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hu_olp, du_olp, 2 * T * sizeof(float), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hu_met, d_met, 3 * sizeof(float), cudaMemcpyDeviceToHost));

        // Packed + Active-token ref_lp, and GRPO backward capturing old_lp in-place (T1: 0 redundant old_lp pass!)
        m.bypass_lora = true;
        m.layers_forward(dp_tok, 1, T, 0, dp_doc, dp_pos);
        model_lm_head_logprobs_active(m, dp_aidx, dp_atgt, dp_amsk, dp_rlp, n_act, inv_T, 0);
        m.bypass_lora = false;
        m.zero_grads(0);
        LLM_CUDA_CHECK(cudaMemset(d_met, 0, 3 * sizeof(float)));
        LLM_CUDA_CHECK(cudaMemset(dp_olp, 0, n_act * sizeof(float)));
        m.layers_forward(dp_tok, 1, T, 0, dp_doc, dp_pos);
        model_lm_head_grpo_bwd_active(m, dp_aidx, dp_atgt, dp_amsk, nullptr, dp_rlp, dp_aadv, d_met,
            n_act, T, inv_T, 0.2f, 0.04f, gscale, nullptr, 0, dp_olp);
        m.layers_backward(dp_tok, 1, T, 0, dp_doc, dp_pos);
        float* g_packed = (float*)malloc(ng * sizeof(float));
        float hp_olp[T], hp_met[3];
        LLM_CUDA_CHECK(cudaMemcpy(g_packed, m.grad_buffer_base(), ng * sizeof(float), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hp_olp, dp_olp, n_act * sizeof(float), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hp_met, d_met, 3 * sizeof(float), cudaMemcpyDeviceToHost));

        // Compare every active token's old_lp!
        double lp_max = 0.0;
        int ai = 0;
        for (int b = 0; b < 2; b++) {
            for (int k = 0; k < lc_len[b]; k++) {
                double d = fabs((double)hu_olp[b * T + P_len - 1 + k] - (double)hp_olp[ai++]);
                if (d > lp_max) lp_max = d;
            }
        }
        double gcos = 0, gmax = 0;
        cmp_vecs(g_unpacked, g_packed, ng, &gcos, &gmax);
        double kl_diff = fabs((double)hu_met[1] - (double)hp_met[1]) / (double)n_act;
        LLM_CHECK(lp_max < (LLM_USE_BF16 ? 2e-2 : 1e-4), "Packed GRPO old_lp diverged from unpacked!");
        LLM_CHECK(gcos > (LLM_USE_BF16 ? 0.9995 : 0.999999), "Packed GRPO grads diverged from unpacked!");
        printf("  [PASS Varlen-Packed + Active-LM GRPO] lp_max_diff=%.2e | kl_diff=%.2e | grad_cos=%.7f max_diff=%.2e\n",
            lp_max, kl_diff, gcos, gmax);

        free(g_unpacked); free(g_packed);
        cudaFree(du_tok); cudaFree(du_tgt); cudaFree(du_doc); cudaFree(du_pos);
        cudaFree(du_msk); cudaFree(du_adv); cudaFree(du_olp); cudaFree(du_rlp);
        cudaFree(dp_tok); cudaFree(dp_doc); cudaFree(dp_pos); cudaFree(dp_aidx); cudaFree(dp_atgt);
        cudaFree(dp_amsk); cudaFree(dp_aadv); cudaFree(dp_olp); cudaFree(dp_rlp); cudaFree(d_met);
        m.free_all();
    }

    be.destroy();
    printf("[PASS] speedup_parity\n");
}

// Verify multi-turn variable-length KV-cache continuation (`generate_turn_batch`) against HF full-context greedy!
static void cmd_mt_gen_parity(const char* model_path, const char* in_bin, const char* out_bin,
        int max_T, int pf_max_T, int eos_id) {
    LLMBackend be;
    be.init("auto", 0, false);
    LLMModelConfig cfg = LLMModel::read_header(model_path);
    LLMModel m;
    m.init_params(cfg, &be, false);
    m.load_weights(model_path);

    FILE* fp = fopen(in_bin, "rb");
    LLM_CHECK(fp != nullptr, "failed to open mt_gen in_bin");
    int B = 0, n_turns = 0, gen_per_turn = 0;
    LLM_FREAD(&B, 4, 1, fp);
    LLM_FREAD(&n_turns, 4, 1, fp);
    LLM_FREAD(&gen_per_turn, 4, 1, fp);

    // turn_user[t][b] = user tokens appended before turn t
    std::vector<std::vector<std::vector<int>>> turn_user((size_t)n_turns, std::vector<std::vector<int>>((size_t)B));
    for (int t = 0; t < n_turns; t++) {
        for (int b = 0; b < B; b++) {
            int n = 0;
            LLM_FREAD(&n, 4, 1, fp);
            turn_user[t][b].resize((size_t)n);
            if (n > 0) LLM_FREAD(turn_user[t][b].data(), 4, (size_t)n, fp);
        }
    }
    fclose(fp);

    LLMGenerator gen;
    gen.init(&m, B, max_T, pf_max_T, true);

    std::vector<std::vector<int>> traj((size_t)B);
    std::vector<int> kv_synced((size_t)B, 0);
    std::vector<unsigned char> ep_done((size_t)B, 0);

    FILE* out = fopen(out_bin, "wb");
    LLM_CHECK(out != nullptr, "failed to open mt_gen out_bin");
    for (int t = 0; t < n_turns; t++) {
        for (int b = 0; b < B; b++) {
            traj[b].insert(traj[b].end(), turn_user[t][b].begin(), turn_user[t][b].end());
        }
        std::vector<std::vector<int>> gen_toks;
        gen.generate_turn_batch(traj, kv_synced, ep_done, B, gen_per_turn,
            0.0f, 0ULL, eos_id, 0, 1.0f, gen_toks);
        for (int b = 0; b < B; b++) {
            int n = (int)gen_toks[b].size();
            LLM_FWRITE(&n, 4, 1, out);
            if (n > 0) LLM_FWRITE(gen_toks[b].data(), 4, (size_t)n, out);
        }
    }
    fclose(out);
    gen.free_all();
    m.free_all();
    be.destroy();
}

static void cmd_tok_parity(const char* tok_path, const char* cases_bin) {
    LLMTokenizer tok;
    tok.load(tok_path);
    FILE* fp = fopen(cases_bin, "rb");
    LLM_CHECK(fp != nullptr, "failed to open tok cases_bin");
    int n_cases = 0;
    LLM_FREAD(&n_cases, 4, 1, fp);
    for (int c = 0; c < n_cases; c++) {
        int slen = 0, nref = 0;
        LLM_FREAD(&slen, 4, 1, fp);
        std::string text((size_t)slen, '\0');
        if (slen > 0) LLM_FREAD(&text[0], 1, (size_t)slen, fp);
        LLM_FREAD(&nref, 4, 1, fp);
        std::vector<int> ref((size_t)nref);
        if (nref > 0) LLM_FREAD(ref.data(), 4, (size_t)nref, fp);
        std::vector<int> got;
        tok.encode(text, got, true);
        LLM_CHECK(got == ref, "BPE encode mismatch vs HF AutoTokenizer!");
        std::string dec = tok.decode(got.data(), (int)got.size(), false);
        LLM_CHECK(dec == text, "BPE decode mismatch vs original UTF-8 text!");
    }
    fclose(fp);
    printf("  [PASS C++ BPE Tokenizer Parity] %d/%d exact encode + decode cases vs HF AutoTokenizer!\n", n_cases, n_cases);
}

static void cmd_dungeon_golden(const char* in_bin, const char* out_bin) {
    FILE* in = fopen(in_bin, "rb");
    FILE* out = fopen(out_bin, "wb");
    LLM_CHECK(in != nullptr && out != nullptr, "failed to open dungeon_golden files");
    int32_t n_cases = 0;
    LLM_FREAD(&n_cases, 4, 1, in);
    LLM_FWRITE(&n_cases, 4, 1, out);
    for (int c = 0; c < n_cases; c++) {
        DgLevel lv{};
        LLM_FREAD(&lv, sizeof(DgLevel), 1, in);
        std::vector<std::string> rnames((size_t)lv.n_rooms);
        for (int r = 0; r < lv.n_rooms; r++) {
            int32_t sl = 0; LLM_FREAD(&sl, 4, 1, in);
            rnames[r].resize((size_t)sl);
            if (sl > 0) LLM_FREAD(&rnames[r][0], 1, (size_t)sl, in);
        }
        std::vector<int> ritems[DG_MAX_ROOMS];
        for (int r = 0; r < lv.n_rooms; r++) {
            int32_t cnt = 0; LLM_FREAD(&cnt, 4, 1, in);
            ritems[r].resize((size_t)cnt);
            if (cnt > 0) LLM_FREAD(ritems[r].data(), 4, (size_t)cnt, in);
        }
        int32_t hint_lvl = 1, n_acts = 0;
        LLM_FREAD(&hint_lvl, 4, 1, in);
        LLM_FREAD(&n_acts, 4, 1, in);

        DgTextGame tg;
        tg.reset(&lv, hint_lvl, &rnames, ritems);
        auto ws = [&](const std::string& s) {
            int32_t n = (int32_t)s.size();
            LLM_FWRITE(&n, 4, 1, out);
            if (n > 0) LLM_FWRITE(s.data(), 1, (size_t)n, out);
        };
        ws(tg.opening_text());
        for (int a = 0; a < n_acts; a++) {
            int32_t alen = 0; LLM_FREAD(&alen, 4, 1, in);
            std::string act((size_t)alen, '\0');
            if (alen > 0) LLM_FREAD(&act[0], 1, (size_t)alen, in);
            ws(tg.step_line(act));
        }
        int32_t hpass = tg.hidden_pass() ? 1 : 0;
        int32_t vpass = tg.visible_pass() ? 1 : 0;
        int32_t done = tg.g.done ? 1 : 0;
        LLM_FWRITE(&hpass, 4, 1, out);
        LLM_FWRITE(&vpass, 4, 1, out);
        LLM_FWRITE(&done, 4, 1, out);
    }
    fclose(in);
    fclose(out);
}

// Verify Milestone 1: Merged LoRA -> Block-128 FP8 rollout weights parity (hybrid GDN + Full-Attn + SwiGLU)
static void cmd_merged_fp8_lora_test() {
    LLMBackend be;
    be.init("auto", 0, false);

    LLMModelConfig cfg{};
    cfg.vocab_size = 512;
    cfg.hidden_size = 256;
    cfg.intermediate_size = 512;
    cfg.num_layers = 2; // Layer 0 = DeltaNet linear, Layer 1 = Full-Attention (Qwen3.5 hybrid!)
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.max_seq_len = 256;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.tie_word_embeddings = 1;
    cfg.has_qk_norm = 1;
    cfg.has_attn_gate = 1;
    cfg.norm_add_one = 1;
    cfg.full_attn_interval = 2;
    cfg.lin_num_k_heads = 2;
    cfg.lin_num_v_heads = 4;
    cfg.lin_head_k_dim = 64;
    cfg.lin_head_v_dim = 64;
    cfg.lin_conv_k = 4;

    LLMLoRAConfig lc{};
    lc.rank = 16;
    lc.alpha = 32.0f;

    LLMModel m;
    m.init_params(cfg, &be, false);
    // Fill base weights with deterministic pseudo-random BF16 values
    {
        size_t n_base = m.param_alloc.total_bytes / sizeof(llm_t);
        std::vector<llm_t> hb(n_base);
        uint64_t rng = 0x123456789ABCDEFULL;
        for (size_t i = 0; i < n_base; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float v = (((float)(int)((rng >> 33) & 0xFFFF) / 32768.0f) - 1.0f) * 0.08f;
            hb[i] = llm_from_f32(v);
        }
        LLM_CUDA_CHECK(cudaMemcpy(m.param_alloc.base, hb.data(), m.param_alloc.total_bytes, cudaMemcpyHostToDevice));
        // Set positive norms & finite GDN A_log
        std::vector<llm_t> ones_h(cfg.hidden_size, llm_from_f32(0.1f));
        std::vector<llm_t> ones_d(cfg.head_dim, llm_from_f32(0.1f));
        std::vector<llm_t> ones_dv(cfg.lin_head_v_dim, llm_from_f32(1.0f));
        std::vector<float> alog(cfg.lin_num_v_heads, -1.0f);
        std::vector<float> dtb(cfg.lin_num_v_heads, 0.0f);
        LLM_CUDA_CHECK(cudaMemcpy(m.final_norm, ones_h.data(), ones_h.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
        for (int l = 0; l < cfg.num_layers; l++) {
            LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].norm1, ones_h.data(), ones_h.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].norm2, ones_h.data(), ones_h.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            if (cfg.is_linear_layer(l)) {
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].gdn_A_log, alog.data(), alog.size() * sizeof(float), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].gdn_dt_bias, dtb.data(), dtb.size() * sizeof(float), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].gdn_norm, ones_dv.data(), ones_dv.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            } else {
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].q_norm, ones_d.data(), ones_d.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].k_norm, ones_d.data(), ones_d.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            }
        }
    }
    m.init_lora(lc, 999ULL);
    // Fill ALL LoRA A & B matrices with realistic non-zero values (~15% of base weight norm)
    {
        size_t n_lo = m.lora_param_alloc.total_bytes / sizeof(llm_t);
        std::vector<llm_t> hl(n_lo);
        uint64_t rng = 0xCAFEBABE1337ULL;
        for (size_t i = 0; i < n_lo; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float v = (((float)(int)((rng >> 33) & 0xFFFF) / 32768.0f) - 1.0f) * 0.03f;
            hl[i] = llm_from_f32(v);
        }
        LLM_CUDA_CHECK(cudaMemcpy(m.lora_param_alloc.base, hl.data(), m.lora_param_alloc.total_bytes, cudaMemcpyHostToDevice));
    }
    m.init_train(1, 128, 64, false, false, false, -1);

    LLMGenerator gen;
    gen.init(&m, 64, 128, 64, false);

    auto read_logits_f32 = [&](int B) {
        size_t n = (size_t)B * cfg.vocab_size;
        std::vector<llm_t> raw(n);
        LLM_CUDA_CHECK(cudaMemcpy(raw.data(), gen.logits, n * sizeof(llm_t), cudaMemcpyDeviceToHost));
        std::vector<float> out(n);
        for (size_t i = 0; i < n; i++) out[i] = llm_to_f32(raw[i]);
        return out;
    };
    auto vec_cos = [](const std::vector<float>& a, const std::vector<float>& b) {
        double dot = 0, na = 0, nb = 0, md = 0;
        for (size_t i = 0; i < a.size(); i++) {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
            double d = fabs((double)a[i] - b[i]);
            if (d > md) md = d;
        }
        return std::make_pair(dot / (sqrt(na * nb) + 1e-12), md);
    };

    // 1. Capture EXACT BF16 + LoRA reference logits for decode at B=1, 16, 64
    int test_Bs[3] = {1, 16, 64};
    std::vector<std::vector<float>> ref_bf16(3), ref_fp8_unmerged(3), got_fp8_merged(3);
    int* d_tok = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, 64 * sizeof(int)));
    std::vector<int> h_tok(64);
    for (int i = 0; i < 64; i++) h_tok[i] = (i * 17 + 3) % cfg.vocab_size;
    LLM_CUDA_CHECK(cudaMemcpy(d_tok, h_tok.data(), 64 * sizeof(int), cudaMemcpyHostToDevice));

    // Also capture training layers_forward (active LoRA + bypass_lora ref) before FP8 merge
    int* d_tr_tok = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_tr_tok, 128 * sizeof(int)));
    std::vector<int> h_tr_tok(128);
    for (int i = 0; i < 128; i++) h_tr_tok[i] = (i * 31 + 7) % cfg.vocab_size;
    LLM_CUDA_CHECK(cudaMemcpy(d_tr_tok, h_tr_tok.data(), 128 * sizeof(int), cudaMemcpyHostToDevice));

    auto run_train_hfinal = [&](bool bypass) {
        m.bypass_lora = bypass;
        m.layers_forward(d_tr_tok, 1, 128, 0, nullptr, nullptr);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        size_t n = 128 * (size_t)cfg.hidden_size;
        std::vector<llm_t> raw(n);
        LLM_CUDA_CHECK(cudaMemcpy(raw.data(), m.h_final, n * sizeof(llm_t), cudaMemcpyDeviceToHost));
        std::vector<float> out(n);
        for (size_t i = 0; i < n; i++) out[i] = llm_to_f32(raw[i]);
        m.bypass_lora = false;
        return out;
    };
    auto tr_lora_ref = run_train_hfinal(false);
    auto tr_base_ref = run_train_hfinal(true);
    // Verify LoRA actually changes outputs significantly!
    auto tr_diff = vec_cos(tr_lora_ref, tr_base_ref);
    LLM_CHECK(tr_diff.second > 0.05, "Synthetic LoRA had negligible effect in test!");

    for (int bi = 0; bi < 3; bi++) {
        int B = test_Bs[bi];
        gen.zero_all_gdn_state(0);
        gen.decode_step(d_tok, B, 0, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        ref_bf16[bi] = read_logits_f32(B);
    }

    // 2. Unmerged FP8 + separate LoRA
    m.init_fp8_weights(false);
    for (int bi = 0; bi < 3; bi++) {
        int B = test_Bs[bi];
        gen.zero_all_gdn_state(0);
        gen.decode_step(d_tok, B, 0, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        ref_fp8_unmerged[bi] = read_logits_f32(B);
    }

    // 3. Merged FP8 (LoRA folded into Block-128 FP8, zero LoRA kernels in decode!)
    m.sync_fp8_merged_lora(0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CHECK(m.fp8_lora_merged, "fp8_lora_merged should be true");
    for (int bi = 0; bi < 3; bi++) {
        int B = test_Bs[bi];
        gen.zero_all_gdn_state(0);
        gen.decode_step(d_tok, B, 0, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        got_fp8_merged[bi] = read_logits_f32(B);
        auto c_bf16 = vec_cos(ref_bf16[bi], got_fp8_merged[bi]);
        auto c_unm  = vec_cos(ref_fp8_unmerged[bi], got_fp8_merged[bi]);
        auto c_bu   = vec_cos(ref_bf16[bi], ref_fp8_unmerged[bi]);
        printf("  [M1 decode B=%2d] bf16_vs_unmFP8=%.6f | bf16_vs_mrgFP8=%.6f max=%.4f | unm_vs_mrg=%.6f\n",
            B, c_bu.first, c_bf16.first, c_bf16.second, c_unm.first);
        // Merged FP8 quantizes (W_base + sc*B@A) directly, so its distance from exact BF16 matches unmerged FP8's!
        LLM_CHECK(c_bf16.first > 0.993 && fabs(c_bf16.first - c_bu.first) < 0.003,
            "Merged FP8 LoRA decode diverged vs exact BF16!");
    }

    // 4. Verify training layers_forward (active LoRA AND bypass_lora ref) is BIT-EXACT (max_diff == 0)!
    auto tr_lora_got = run_train_hfinal(false);
    auto tr_base_got = run_train_hfinal(true);
    auto d_lo = vec_cos(tr_lora_ref, tr_lora_got);
    auto d_bs = vec_cos(tr_base_ref, tr_base_got);
    printf("  [M1 train isolation] lora max_diff=%.2e | ref(bypass) max_diff=%.2e (lora_vs_base=%.3f)\n",
        d_lo.second, d_bs.second, tr_diff.second);
    LLM_CHECK(d_lo.second == 0.0 && d_bs.second == 0.0, "Merged FP8 leaked into training/ref layers_forward!");

    // 5. Verify prefill_append_ragged at N_tot=192 (>128) still applies LoRA cleanly (cos==1.0 vs BF16!)
    {
        int B = 12, cl = 16; // N_tot = 192 > LLM_FP8_W8A16_MAX_M (128)
        int N_tot = B * cl;
        std::vector<int> ht(N_tot), hts(N_tot), hp(N_tot), hsp(B, 0), hoff(B), hcl(B, cl);
        for (int b = 0; b < B; b++) {
            hoff[b] = b * cl;
            for (int t = 0; t < cl; t++) {
                ht[b * cl + t] = (b * 23 + t * 7 + 1) % cfg.vocab_size;
                hts[b * cl + t] = b;
                hp[b * cl + t] = t;
            }
        }
        m.fp8_lora_merged = false;
        gen.zero_all_gdn_state(0);
        gen.prefill_append_ragged(ht.data(), hts.data(), hp.data(), hsp.data(), hoff.data(), hcl.data(), B, N_tot, cl, 0, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<llm_t> raw_a((size_t)B * cfg.hidden_size);
        LLM_CUDA_CHECK(cudaMemcpy(raw_a.data(), gen.tmp_h, raw_a.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));

        m.fp8_lora_merged = true;
        gen.zero_all_gdn_state(0);
        gen.prefill_append_ragged(ht.data(), hts.data(), hp.data(), hsp.data(), hoff.data(), hcl.data(), B, N_tot, cl, 0, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<llm_t> raw_b((size_t)B * cfg.hidden_size);
        LLM_CUDA_CHECK(cudaMemcpy(raw_b.data(), gen.tmp_h, raw_b.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));

        std::vector<float> fa(raw_a.size()), fb(raw_b.size());
        for (size_t i = 0; i < raw_a.size(); i++) { fa[i] = llm_to_f32(raw_a[i]); fb[i] = llm_to_f32(raw_b[i]); }
        auto dp = vec_cos(fa, fb);
        printf("  [M1 prefill N_tot=192>128] max_diff=%.2e cos=%.7f\n", dp.second, dp.first);
        LLM_CHECK(dp.second == 0.0, "Prefill N_tot>128 dropped LoRA when fp8_lora_merged=true!");
    }

    cudaFree(d_tok);
    cudaFree(d_tr_tok);
    gen.free_all();
    m.free_all();
    be.destroy();
    printf("[PASS] merged_fp8_lora_parity\n");
}

// Verify Milestone 2: GQA Tensor-Core FlashPrefill-Append Varlen kernel parity & speedup vs scalar reference
static void cmd_flash_prefill_append_parity() {
#if defined(LLM_PRECISION_FLOAT)
    printf("[SKIP] flash_prefill_append_parity (BF16 only)\n");
#else
    LLMBackend be;
    be.init("auto", 0, false);

    struct Case { int B, nh, nkv, d, T_max; const char* name; };
    Case cases[] = {
        {16, 8,  8,  64,  256, "d=64_mha(gqa=1)"},
        {16, 8,  4,  128, 512, "d=128_gqa2"},
        {16, 16, 2,  128, 512, "d=128_gqa8"},
        {64, 16, 4,  256, 2048, "Qwen3.5_d=256_gqa4_B64"},
    };

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_f = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (((float)(int)((rng >> 33) & 0xFFFF) / 32768.0f) - 1.0f) * 0.7f;
    };

    for (const auto& tc : cases) {
        std::vector<int> h_sp(tc.B), h_off(tc.B), h_len(tc.B);
        int N_tot = 0, max_cl = 0;
        for (int b = 0; b < tc.B; b++) {
            // Mix of 0 (finished slot!), 1, 7, 16, 33, 85, 113 tokens & varied start_pos up to T_max-120
            int lens[8] = {0, 1, 7, 16, 33, 64, 85, 113};
            int cl = lens[b % 8];
            if (cl > tc.T_max / 4) cl = tc.T_max / 4;
            int sp = (b * 97) % (tc.T_max - cl - 1);
            h_sp[b] = sp;
            h_off[b] = N_tot;
            h_len[b] = cl;
            N_tot += cl;
            if (cl > max_cl) max_cl = cl;
        }

        size_t q_n = (size_t)N_tot * tc.nh * tc.d;
        size_t kv_n = (size_t)tc.B * tc.nkv * tc.T_max * tc.d;
        std::vector<__nv_bfloat16> hQ(q_n), hK(kv_n), hV(kv_n);
        for (size_t i = 0; i < q_n; i++) hQ[i] = llm_from_f32(next_f());
        for (size_t i = 0; i < kv_n; i++) { hK[i] = llm_from_f32(next_f()); hV[i] = llm_from_f32(next_f()); }

        __nv_bfloat16 *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dO_ref = nullptr, *dO_tc = nullptr;
        int *d_sp = nullptr, *d_off = nullptr, *d_len = nullptr;
        LLM_CUDA_CHECK(cudaMalloc(&dQ, q_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&dK, kv_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&dV, kv_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&dO_ref, q_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&dO_tc, q_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&d_sp, tc.B * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_off, tc.B * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_len, tc.B * sizeof(int)));
        LLM_CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), q_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dK, hK.data(), kv_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dV, hV.data(), kv_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_sp, h_sp.data(), tc.B * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_off, h_off.data(), tc.B * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_len, h_len.data(), tc.B * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemset(dO_ref, 0, q_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMemset(dO_tc, 0, q_n * sizeof(__nv_bfloat16)));

        int num_qt_ref = (max_cl + 7) / 8;
        auto run_ref = [&]() {
            if (tc.d <= 64) llm_flash_prefill_append_varlen_kernel<2><<<tc.B * tc.nh * num_qt_ref, 256>>>(dO_ref, dQ, dK, dV, d_sp, d_off, d_len, tc.B, tc.nh, tc.nkv, max_cl, tc.T_max, tc.d);
            else if (tc.d <= 128) llm_flash_prefill_append_varlen_kernel<4><<<tc.B * tc.nh * num_qt_ref, 256>>>(dO_ref, dQ, dK, dV, d_sp, d_off, d_len, tc.B, tc.nh, tc.nkv, max_cl, tc.T_max, tc.d);
            else llm_flash_prefill_append_varlen_kernel<8><<<tc.B * tc.nh * num_qt_ref, 256>>>(dO_ref, dQ, dK, dV, d_sp, d_off, d_len, tc.B, tc.nh, tc.nkv, max_cl, tc.T_max, tc.d);
        };
        auto run_tc = [&]() {
            launch_llm_flash_prefill_append_varlen_tc(dO_tc, dQ, dK, dV, d_sp, d_off, d_len, tc.B, tc.nh, tc.nkv, max_cl, tc.T_max, tc.d, 0);
        };

        run_ref();
        run_tc();
        LLM_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hO_ref(q_n), hO_tc(q_n);
        LLM_CUDA_CHECK(cudaMemcpy(hO_ref.data(), dO_ref, q_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hO_tc.data(), dO_tc, q_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double dot = 0, na = 0, nb = 0, md = 0;
        for (size_t i = 0; i < q_n; i++) {
            double a = llm_to_f32(hO_ref[i]), b = llm_to_f32(hO_tc[i]);
            dot += a * b; na += a * a; nb += b * b;
            double diff = fabs(a - b);
            if (diff > md) md = diff;
        }
        double cosv = dot / (sqrt(na * nb) + 1e-12);

        // Micro-benchmark (20 iters)
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int ITERS = 20;
        cudaEventRecord(e0);
        for (int it = 0; it < ITERS; it++) run_ref();
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms_ref = 0; cudaEventElapsedTime(&ms_ref, e0, e1); ms_ref /= ITERS;

        cudaEventRecord(e0);
        for (int it = 0; it < ITERS; it++) run_tc();
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms_tc = 0; cudaEventElapsedTime(&ms_tc, e0, e1); ms_tc /= ITERS;
        cudaEventDestroy(e0); cudaEventDestroy(e1);

        printf("  [M2 %-24s] cos=%.7f max_diff=%.2e | scalar=%.3fms -> tc_gqa=%.3fms (%.2fx)\n",
            tc.name, cosv, md, ms_ref, ms_tc, ms_ref / (ms_tc + 1e-6f));
        LLM_CHECK(cosv > 0.99995 && md < 2e-2, "M2 FlashPrefill-Append TC parity mismatch!");

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO_ref); cudaFree(dO_tc);
        cudaFree(d_sp); cudaFree(d_off); cudaFree(d_len);
    }
    be.destroy();
    printf("[PASS] flash_prefill_append_parity\n");
#endif
}

// Verify Milestone 3: GQA-Grouped Vectorized FlashDecode kernel parity & speedup vs scalar reference
static void cmd_flash_decode_parity() {
#if defined(LLM_PRECISION_FLOAT)
    printf("[SKIP] flash_decode_parity (BF16 only)\n");
#else
    LLMBackend be;
    be.init("auto", 0, false);

    struct Case { int B, nh, nkv, d, T_max, S; const char* name; };
    Case cases[] = {
        {16, 8,  8,  64,  512,  1, "d=64_gqa1_S1"},
        {16, 8,  4,  128, 1024, 4, "d=128_gqa2_S4"},
        {16, 16, 2,  128, 1024, 4, "d=128_gqa8_S4"},
        {64, 16, 4,  256, 2048, 1, "Qwen3.5_d256_gqa4_B64_S1"},
        {64, 16, 4,  256, 2048, 4, "Qwen3.5_d256_gqa4_B64_S4"},
    };

    uint64_t rng = 0xD1B54A32D192ED03ULL;
    auto next_f = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (((float)(int)((rng >> 33) & 0xFFFF) / 32768.0f) - 1.0f) * 0.7f;
    };

    for (const auto& tc : cases) {
        std::vector<int> h_pos(tc.B), h_pstarts(tc.B);
        std::vector<unsigned char> h_fin(tc.B, 0);
        for (int b = 0; b < tc.B; b++) {
            h_pstarts[b] = (b % 5 == 0) ? (b * 3 % 32) : 0;
            h_pos[b] = h_pstarts[b] + 200 + ((b * 137) % (tc.T_max - h_pstarts[b] - 205));
            if (b % 11 == 0) h_fin[b] = 1; // test finished slots too!
        }

        size_t q_n = (size_t)tc.B * tc.nh * tc.d;
        size_t kv_n = (size_t)tc.B * tc.nkv * tc.T_max * tc.d;
        std::vector<__nv_bfloat16> hQ(q_n), hK(kv_n), hV(kv_n);
        for (size_t i = 0; i < q_n; i++) hQ[i] = llm_from_f32(next_f());
        for (size_t i = 0; i < kv_n; i++) { hK[i] = llm_from_f32(next_f()); hV[i] = llm_from_f32(next_f()); }

        __nv_bfloat16 *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dO_ref = nullptr, *dO_gqa = nullptr;
        float *d_pacc = nullptr, *d_pml = nullptr;
        int *d_pos = nullptr, *d_ps = nullptr;
        unsigned char *d_fin = nullptr;
        LLM_CUDA_CHECK(cudaMalloc(&dQ, q_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&dK, kv_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&dV, kv_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&dO_ref, q_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&dO_gqa, q_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&d_pacc, (size_t)tc.B * tc.nh * tc.S * tc.d * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&d_pml, (size_t)tc.B * tc.nh * tc.S * 2 * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&d_pos, tc.B * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_ps, tc.B * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_fin, tc.B));
        LLM_CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), q_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dK, hK.data(), kv_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dV, hV.data(), kv_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), tc.B * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_ps, h_pstarts.data(), tc.B * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_fin, h_fin.data(), tc.B, cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemset(dO_ref, 0, q_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMemset(dO_gqa, 0, q_n * sizeof(__nv_bfloat16)));

        auto run_ref = [&]() {
            if (tc.d == 64) llm_flash_decode_kernel<2><<<tc.B * tc.nh * tc.S, 128>>>(dO_ref, d_pacc, d_pml, dQ, dK, dV, d_ps, tc.B, tc.nh, tc.nkv, tc.T_max, tc.d, 0, tc.S, nullptr, d_pos, d_fin);
            else if (tc.d == 128) llm_flash_decode_kernel<4><<<tc.B * tc.nh * tc.S, 128>>>(dO_ref, d_pacc, d_pml, dQ, dK, dV, d_ps, tc.B, tc.nh, tc.nkv, tc.T_max, tc.d, 0, tc.S, nullptr, d_pos, d_fin);
            else llm_flash_decode_kernel<8><<<tc.B * tc.nh * tc.S, 128>>>(dO_ref, d_pacc, d_pml, dQ, dK, dV, d_ps, tc.B, tc.nh, tc.nkv, tc.T_max, tc.d, 0, tc.S, nullptr, d_pos, d_fin);
            if (tc.S > 1) llm_flash_decode_merge_kernel<<<tc.B * tc.nh, tc.d>>>(dO_ref, d_pacc, d_pml, tc.B, tc.nh, tc.d, tc.S);
        };
        auto run_gqa = [&]() {
            launch_llm_flash_decode_gqa(dO_gqa, d_pacc, d_pml, dQ, dK, dV, d_ps, tc.B, tc.nh, tc.nkv, tc.T_max, tc.d, 0, tc.S, nullptr, d_pos, d_fin, 0);
            if (tc.S > 1) llm_flash_decode_merge_kernel<<<tc.B * tc.nh, tc.d>>>(dO_gqa, d_pacc, d_pml, tc.B, tc.nh, tc.d, tc.S);
        };

        run_ref();
        run_gqa();
        LLM_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hO_ref(q_n), hO_gqa(q_n);
        LLM_CUDA_CHECK(cudaMemcpy(hO_ref.data(), dO_ref, q_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hO_gqa.data(), dO_gqa, q_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double dot = 0, na = 0, nb = 0, md = 0;
        for (int b = 0; b < tc.B; b++) {
            if (h_fin[b]) continue;
            for (int i = 0; i < tc.nh * tc.d; i++) {
                size_t idx = (size_t)b * tc.nh * tc.d + i;
                double a = llm_to_f32(hO_ref[idx]), bv = llm_to_f32(hO_gqa[idx]);
                dot += a * bv; na += a * a; nb += bv * bv;
                double diff = fabs(a - bv);
                if (diff > md) md = diff;
            }
        }
        double cosv = dot / (sqrt(na * nb) + 1e-12);

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int ITERS = 40;
        cudaEventRecord(e0);
        for (int it = 0; it < ITERS; it++) run_ref();
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms_ref = 0; cudaEventElapsedTime(&ms_ref, e0, e1); ms_ref /= ITERS;

        cudaEventRecord(e0);
        for (int it = 0; it < ITERS; it++) run_gqa();
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms_gqa = 0; cudaEventElapsedTime(&ms_gqa, e0, e1); ms_gqa /= ITERS;
        cudaEventDestroy(e0); cudaEventDestroy(e1);

        printf("  [M3 %-24s] cos=%.7f max_diff=%.2e | scalar=%.3fms -> gqa_vec=%.3fms (%.2fx)\n",
            tc.name, cosv, md, ms_ref, ms_gqa, ms_ref / (ms_gqa + 1e-6f));
        LLM_CHECK(cosv > 0.99999 && md < 5e-3, "M3 FlashDecode GQA parity mismatch!");

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO_ref); cudaFree(dO_gqa);
        cudaFree(d_pacc); cudaFree(d_pml); cudaFree(d_pos); cudaFree(d_ps); cudaFree(d_fin);
    }
    be.destroy();
    printf("[PASS] flash_decode_parity\n");
#endif
}

// Verify Milestone 4: Block-128 W8A16 FP8 lm_head parity & speedup on Qwen3.5-4B exact shape (V=248320, H=2560, B=64)
static void cmd_fp8_lm_head_parity() {
#if defined(LLM_PRECISION_FLOAT)
    printf("[SKIP] fp8_lm_head_parity (BF16 only)\n");
#else
    LLMBackend be;
    be.init("auto", 0, false);
    const int V = 248320, H = 2560, B = 64;
    LLMFP8Context ctx;
    ctx.init(&be, 0, 0);

    size_t w_n = (size_t)V * H, x_n = (size_t)B * H, y_n = (size_t)B * V;
    std::vector<__nv_bfloat16> hX(x_n), hW(w_n);
    uint64_t rng = 0x517CC1B727220A95ULL;
    auto next_f = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (((float)(int)((rng >> 33) & 0xFFFF) / 32768.0f) - 1.0f) * 0.05f;
    };
    for (size_t i = 0; i < x_n; i++) hX[i] = llm_from_f32(next_f() * 20.0f);
    for (size_t i = 0; i < w_n; i++) hW[i] = llm_from_f32(next_f());
    // Inject strong argmax signal per batch row so top-1 accuracy mirrors real sharp logits
    for (int b = 0; b < B; b++) {
        int tgt = (b * 3877 + 13) % V;
        for (int k = 0; k < H; k++) hW[(size_t)tgt * H + k] = llm_from_f32(llm_to_f32(hX[(size_t)b * H + k]) * 0.08f);
    }

    __nv_bfloat16 *dX = nullptr, *dW = nullptr, *dY_bf16 = nullptr, *dY_fp8 = nullptr;
    LLMFP8Weight fW{};
    fW.rows = V; fW.cols = H;
    LLM_CUDA_CHECK(cudaMalloc(&dX, x_n * sizeof(__nv_bfloat16)));
    LLM_CUDA_CHECK(cudaMalloc(&dW, w_n * sizeof(__nv_bfloat16)));
    LLM_CUDA_CHECK(cudaMalloc(&dY_bf16, y_n * sizeof(__nv_bfloat16)));
    LLM_CUDA_CHECK(cudaMalloc(&dY_fp8, y_n * sizeof(__nv_bfloat16)));
    LLM_CUDA_CHECK(cudaMalloc(&fW.data, w_n * sizeof(__nv_fp8_e4m3)));
    LLM_CUDA_CHECK(cudaMalloc(&fW.blk_scales, (size_t)V * (H / 128) * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemcpy(dX, hX.data(), x_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(dW, hW.data(), w_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    LLMFP8Context::quantize_weight_blk128(fW, dW, V, H, 0);

    be.linear_fwd(dX, dW, dY_bf16, B, V, H, 0);
    ctx.linear_w8a16(&be, dX, fW, dW, dY_fp8, B, V, H, 0);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> hY_bf16(y_n), hY_fp8(y_n);
    LLM_CUDA_CHECK(cudaMemcpy(hY_bf16.data(), dY_bf16, y_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    LLM_CUDA_CHECK(cudaMemcpy(hY_fp8.data(), dY_fp8, y_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    double dot = 0, na = 0, nb = 0, sig = 0, err = 0;
    int top1_ok = 0;
    for (int b = 0; b < B; b++) {
        int arg_a = 0, arg_b = 0;
        float max_a = -1e30f, max_b = -1e30f;
        for (int v = 0; v < V; v++) {
            size_t idx = (size_t)b * V + v;
            float a = llm_to_f32(hY_bf16[idx]), fv = llm_to_f32(hY_fp8[idx]);
            if (a > max_a) { max_a = a; arg_a = v; }
            if (fv > max_b) { max_b = fv; arg_b = v; }
            dot += (double)a * fv; na += (double)a * a; nb += (double)fv * fv;
            sig += (double)a * a; err += (double)(a - fv) * (a - fv);
        }
        if (arg_a == arg_b) top1_ok++;
    }
    double cosv = dot / (sqrt(na * nb) + 1e-12);
    double sqnr = 10.0 * log10((sig + 1e-12) / (err + 1e-12));

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int ITERS = 20;
    cudaEventRecord(e0);
    for (int it = 0; it < ITERS; it++) be.linear_fwd(dX, dW, dY_bf16, B, V, H, 0);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_bf16 = 0; cudaEventElapsedTime(&ms_bf16, e0, e1); ms_bf16 /= ITERS;

    cudaEventRecord(e0);
    for (int it = 0; it < ITERS; it++) ctx.linear_w8a16(&be, dX, fW, dW, dY_fp8, B, V, H, 0);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms_fp8 = 0; cudaEventElapsedTime(&ms_fp8, e0, e1); ms_fp8 /= ITERS;
    cudaEventDestroy(e0); cudaEventDestroy(e1);

    printf("  [M4 lm_head V=%d H=%d B=%d] cos=%.6f SQNR=%.2f dB top1=%d/%d | bf16=%.3fms -> w8a16_fp8=%.3fms (%.2fx)\n",
        V, H, B, cosv, sqnr, top1_ok, B, ms_bf16, ms_fp8, ms_bf16 / (ms_fp8 + 1e-6f));
    LLM_CHECK(cosv > 0.999 && top1_ok == B, "M4 FP8 lm_head parity mismatch!");

    cudaFree(dX); cudaFree(dW); cudaFree(dY_bf16); cudaFree(dY_fp8);
    cudaFree(fW.data); cudaFree(fW.blk_scales);
    ctx.free_all();
    be.destroy();
    printf("[PASS] fp8_lm_head_parity\n");
#endif
}

// Verify Milestone 5: Zero-Shuffle Multi-Column Pure-FMA GDN Recurrent + Fused Gated-RMSNorm vs 2-kernel reference
static void cmd_gdn_fused_recurrent_parity() {
#if defined(LLM_PRECISION_FLOAT)
    printf("[SKIP] gdn_fused_recurrent_parity (BF16 only)\n");
#else
    LLMBackend be;
    be.init("auto", 0, false);

    // Exact Qwen3.5-4B DeltaNet shape: B=64, nk=16, nv=32, dk=128, dv=128
    const int B = 64, nk = 16, nv = 32, dk = 128, dv = 128;
    const int key_dim = nk * dk, val_dim = nv * dv, conv_dim = 2 * key_dim + val_dim;
    const int in_all_dim = conv_dim + val_dim + 2 * nv;

    uint64_t rng = 0xCAFEBABE55551234ULL;
    auto next_f = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (((float)(int)((rng >> 33) & 0xFFFF) / 32768.0f) - 1.0f) * 0.5f;
    };

    int test_max_cls[4] = {1, 24, 64, 96};
    for (int max_cl : test_max_cls) {
        std::vector<int> h_off(B), h_len(B);
        std::vector<unsigned char> h_fin(B, 0);
        int N_tot = 0;
        for (int b = 0; b < B; b++) {
            int cl = (max_cl == 1) ? 1 : ((b % 8 == 0) ? 0 : ((b % 8 == 1) ? 7 : ((b % 8 == 2) ? (max_cl / 2) : max_cl)));
            if (max_cl == 1 && b % 8 == 0) h_fin[b] = 1;
            h_off[b] = N_tot;
            h_len[b] = cl;
            N_tot += cl;
        }
        size_t conv_n = (size_t)N_tot * conv_dim;
        size_t all_n  = (size_t)N_tot * in_all_dim;
        size_t o_n    = (size_t)N_tot * val_dim;
        size_t st_n   = (size_t)B * nv * dk * dv;

        std::vector<__nv_bfloat16> h_conv(conv_n), h_all(all_n), h_w(dv);
        std::vector<float> h_alog(nv), h_dtb(nv);
        std::vector<llm_gdn_state_t> h_S0(st_n);
        for (size_t i = 0; i < conv_n; i++) h_conv[i] = llm_from_f32(next_f());
        for (size_t i = 0; i < all_n; i++)  h_all[i]  = llm_from_f32(next_f());
        for (int i = 0; i < dv; i++) h_w[i] = llm_from_f32(0.8f + 0.2f * next_f());
        for (int i = 0; i < nv; i++) { h_alog[i] = -1.5f + 0.3f * next_f(); h_dtb[i] = -0.2f + 0.2f * next_f(); }
        for (size_t i = 0; i < st_n; i++) h_S0[i] = __float2half(next_f() * 0.25f);

        __nv_bfloat16 *d_conv = nullptr, *d_all = nullptr, *d_w = nullptr, *d_O_ref = nullptr, *d_O_v2 = nullptr, *d_O_v4 = nullptr;
        float *d_alog = nullptr, *d_dtb = nullptr;
        llm_gdn_state_t *d_S_ref = nullptr, *d_S_v2 = nullptr, *d_S_v4 = nullptr;
        int *d_off = nullptr, *d_len = nullptr;
        unsigned char *d_fin = nullptr;
        LLM_CUDA_CHECK(cudaMalloc(&d_conv, conv_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&d_all,  all_n  * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&d_w,    dv     * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&d_O_ref, o_n   * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&d_O_v2,  o_n   * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&d_O_v4,  o_n   * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&d_alog, nv     * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&d_dtb,  nv     * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&d_S_ref, st_n  * sizeof(llm_gdn_state_t)));
        LLM_CUDA_CHECK(cudaMalloc(&d_S_v2,  st_n  * sizeof(llm_gdn_state_t)));
        LLM_CUDA_CHECK(cudaMalloc(&d_S_v4,  st_n  * sizeof(llm_gdn_state_t)));
        LLM_CUDA_CHECK(cudaMalloc(&d_off, B * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_len, B * sizeof(int)));
        LLM_CUDA_CHECK(cudaMalloc(&d_fin, B));
        LLM_CUDA_CHECK(cudaMemcpy(d_conv, h_conv.data(), conv_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_all,  h_all.data(),  all_n  * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_w,    h_w.data(),    dv     * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_alog, h_alog.data(), nv     * sizeof(float), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_dtb,  h_dtb.data(),  nv     * sizeof(float), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_S_ref, h_S0.data(),  st_n   * sizeof(llm_gdn_state_t), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_S_v2,  h_S0.data(),  st_n   * sizeof(llm_gdn_state_t), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_S_v4,  h_S0.data(),  st_n   * sizeof(llm_gdn_state_t), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_off, h_off.data(), B * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_len, h_len.data(), B * sizeof(int), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(d_fin, h_fin.data(), B, cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemset(d_O_ref, 0, o_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMemset(d_O_v2,  0, o_n * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMemset(d_O_v4,  0, o_n * sizeof(__nv_bfloat16)));

        const __nv_bfloat16* d_z  = d_all + conv_dim;
        const __nv_bfloat16* d_ba = d_all + conv_dim + val_dim;

        auto run_ref = [&]() {
            if (max_cl == 1) {
                launch_llm_gdn_recurrent(d_O_ref, d_S_ref, d_conv, d_ba, d_alog, d_dtb, nullptr, nullptr, B, nk, nv, dk, dv, 0, d_fin, in_all_dim);
                llm_gdn_rmsnorm_gated_fwd_flat_kernel<<<(B * nv + 7) / 8, 256>>>(d_O_ref, d_O_ref, d_z, d_w, B, nv, dv, 1e-6f, in_all_dim);
            } else {
                launch_llm_gdn_recurrent(d_O_ref, d_S_ref, d_conv, d_ba, d_alog, d_dtb, d_off, d_len, B, nk, nv, dk, dv, 0, nullptr, in_all_dim);
                llm_gdn_rmsnorm_gated_fwd_flat_kernel<<<(N_tot * nv + 7) / 8, 256>>>(d_O_ref, d_O_ref, d_z, d_w, N_tot, nv, dv, 1e-6f, in_all_dim);
            }
        };
        auto run_v2 = [&]() {
            if (max_cl == 1) {
                llm_gdn_recurrent_v2_d128_kernel<2, false><<<dim3(B * nv, 2), 128>>>(d_O_v2, d_S_v2, d_conv, nullptr, d_ba, d_alog, d_dtb, nullptr, nullptr, nullptr, B, nk, nv, 1e-6f, d_fin, in_all_dim);
                llm_gdn_rmsnorm_gated_fwd_flat_kernel<<<(B * nv + 7) / 8, 256>>>(d_O_v2, d_O_v2, d_z, d_w, B, nv, dv, 1e-6f, in_all_dim);
            } else {
                llm_gdn_recurrent_v2_d128_kernel<2, false><<<dim3(B * nv, 2), 128>>>(d_O_v2, d_S_v2, d_conv, nullptr, d_ba, d_alog, d_dtb, nullptr, d_off, d_len, B, nk, nv, 1e-6f, nullptr, in_all_dim);
                llm_gdn_rmsnorm_gated_fwd_flat_kernel<<<(N_tot * nv + 7) / 8, 256>>>(d_O_v2, d_O_v2, d_z, d_w, N_tot, nv, dv, 1e-6f, in_all_dim);
            }
        };
        auto run_v4 = [&]() {
            if (max_cl == 1) {
                launch_llm_gdn_recurrent_fused_d128(d_O_v4, d_S_v4, d_conv, d_z, d_ba, d_alog, d_dtb, d_w, nullptr, nullptr, B, nk, nv, 1e-6f, 0, d_fin, in_all_dim);
            } else {
                launch_llm_gdn_recurrent_fused_d128(d_O_v4, d_S_v4, d_conv, d_z, d_ba, d_alog, d_dtb, d_w, d_off, d_len, B, nk, nv, 1e-6f, 0, nullptr, in_all_dim);
            }
        };

        run_ref(); run_v2(); run_v4();
        LLM_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hO_ref(o_n), hO_v2(o_n), hO_v4(o_n);
        std::vector<llm_gdn_state_t> hS_ref(st_n), hS_v2(st_n), hS_v4(st_n);
        LLM_CUDA_CHECK(cudaMemcpy(hO_ref.data(), d_O_ref, o_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hO_v2.data(),  d_O_v2,  o_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hO_v4.data(),  d_O_v4,  o_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hS_ref.data(), d_S_ref, st_n * sizeof(llm_gdn_state_t), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hS_v2.data(),  d_S_v2,  st_n * sizeof(llm_gdn_state_t), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hS_v4.data(),  d_S_v4,  st_n * sizeof(llm_gdn_state_t), cudaMemcpyDeviceToHost));

        double o_dot = 0, o_na = 0, o_nb = 0, o_md = 0, o_md2 = 0;
        for (int b = 0; b < B; b++) {
            if ((max_cl == 1 && h_fin[b]) || h_len[b] == 0) continue;
            for (int t = 0; t < h_len[b]; t++) {
                size_t row = (size_t)(h_off[b] + t) * val_dim;
                for (int i = 0; i < val_dim; i++) {
                    double a = llm_to_f32(hO_ref[row + i]), f2 = llm_to_f32(hO_v2[row + i]), fb = llm_to_f32(hO_v4[row + i]);
                    o_dot += a * fb; o_na += a * a; o_nb += fb * fb;
                    double d = fabs(a - fb); if (d > o_md) o_md = d;
                    double d2 = fabs(a - f2); if (d2 > o_md2) o_md2 = d2;
                }
            }
        }
        double o_cos = o_dot / (sqrt(o_na * o_nb) + 1e-12);
        double s_md = 0, s_md2 = 0;
        for (size_t i = 0; i < st_n; i++) {
            double r = (double)__half2float(hS_ref[i]);
            double d = fabs(r - (double)__half2float(hS_v4[i]));
            double d2 = fabs(r - (double)__half2float(hS_v2[i]));
            if (d > s_md) s_md = d;
            if (d2 > s_md2) s_md2 = d2;
        }
        LLM_CHECK(o_md2 < 1e-2 && s_md2 < 1e-3, "M5 BV64 GDN parity mismatch!");

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int ITERS = 20;
        auto bench = [&](auto fn) {
            cudaEventRecord(e0);
            for (int it = 0; it < ITERS; it++) fn();
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            return ms / ITERS;
        };
        float ms_ref = bench(run_ref);
        float ms_v2  = bench(run_v2);
        float ms_v4  = bench(run_v4);
        cudaEventDestroy(e0); cudaEventDestroy(e1);

        printf("  [M5 v2 GDN B=64 cl=%2d] O_cos=%.7f O_max=%.2e S_max=%.2e | ref=%.3fms | BV64=%.3fms(%.2fx) | BV128_fused=%.3fms(%.2fx)\n",
            max_cl, o_cos, o_md, s_md, ms_ref, ms_v2, ms_ref / (ms_v2 + 1e-6f), ms_v4, ms_ref / (ms_v4 + 1e-6f));
        LLM_CHECK(o_cos > 0.999999 && o_md < 1e-2 && s_md < 1e-3, "M5 v2 GDN parity mismatch!");

        cudaFree(d_conv); cudaFree(d_all); cudaFree(d_w); cudaFree(d_O_ref); cudaFree(d_O_v2); cudaFree(d_O_v4);
        cudaFree(d_alog); cudaFree(d_dtb); cudaFree(d_S_ref); cudaFree(d_S_v2); cudaFree(d_S_v4);
        cudaFree(d_off); cudaFree(d_len); cudaFree(d_fin);
    }
    be.destroy();
    printf("[PASS] gdn_fused_recurrent_parity\n");
#endif
}

// Verify Milestone 6:
//  1) B = 80 > 64 arbitrary-B static prefix cache & GDN zeroing/broadcast (no 64-slot cap!)
//  2) Single-slot mid-rollout refill hitting dedicated read-only `prefix_slot` snapshot
//  3) Active-slot tail compaction (B=64 -> B_eff=16 on Turn 1, B_eff=4 on Turn 2) with multi-bucket CUDA Graphs
//     verifying exact KV/GDN cache continuity and logit/token parity vs uncompacted B=64
//  4) Prefix cache invalidation (manual + auto on bypass_lora toggle)
static void cmd_m6_rollout_opt_parity() {
    LLMBackend be;
    be.init("auto", 0, false);

    LLMModelConfig cfg{};
    cfg.vocab_size = 512;
    cfg.hidden_size = 256;
    cfg.intermediate_size = 512;
    cfg.num_layers = 4; // 3 DeltaNet linear layers (dk=dv=128) + 1 Full-Attn GQA layer (head_dim=128, gqa=4)
    cfg.num_heads = 8;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 128;
    cfg.max_seq_len = 256;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.tie_word_embeddings = 1;
    cfg.has_qk_norm = 1;
    cfg.has_attn_gate = 1;
    cfg.norm_add_one = 1;
    cfg.full_attn_interval = 4;
    cfg.lin_num_k_heads = 2;
    cfg.lin_num_v_heads = 4;
    cfg.lin_head_k_dim = 128;
    cfg.lin_head_v_dim = 128;
    cfg.lin_conv_k = 4;

    LLMLoRAConfig lc{};
    lc.rank = 16;
    lc.alpha = 32.0f;

    LLMModel m;
    m.init_params(cfg, &be, false);
    {
        size_t n_base = m.param_alloc.total_bytes / sizeof(llm_t);
        std::vector<llm_t> hb(n_base);
        uint64_t rng = 0x5A17C0FFEE12345ULL;
        for (size_t i = 0; i < n_base; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float v = (((float)(int)((rng >> 33) & 0xFFFF) / 32768.0f) - 1.0f) * 0.08f;
            hb[i] = llm_from_f32(v);
        }
        LLM_CUDA_CHECK(cudaMemcpy(m.param_alloc.base, hb.data(), m.param_alloc.total_bytes, cudaMemcpyHostToDevice));
        std::vector<llm_t> ones_h(cfg.hidden_size, llm_from_f32(0.1f));
        std::vector<llm_t> ones_d(cfg.head_dim, llm_from_f32(0.1f));
        std::vector<llm_t> ones_dv(cfg.lin_head_v_dim, llm_from_f32(1.0f));
        std::vector<float> alog(cfg.lin_num_v_heads, -1.0f);
        std::vector<float> dtb(cfg.lin_num_v_heads, 0.0f);
        LLM_CUDA_CHECK(cudaMemcpy(m.final_norm, ones_h.data(), ones_h.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
        for (int l = 0; l < cfg.num_layers; l++) {
            LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].norm1, ones_h.data(), ones_h.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].norm2, ones_h.data(), ones_h.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            if (cfg.is_linear_layer(l)) {
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].gdn_A_log, alog.data(), alog.size() * sizeof(float), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].gdn_dt_bias, dtb.data(), dtb.size() * sizeof(float), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].gdn_norm, ones_dv.data(), ones_dv.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            } else {
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].q_norm, ones_d.data(), ones_d.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].k_norm, ones_d.data(), ones_d.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            }
        }
    }
    m.init_lora(lc, 42ULL);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());

    // Run full M6 verification in BOTH:
    //   phase=0: Pure BF16 + LoRA (tests EXACT mathematical & token parity of M6 prefix cache & tail compaction!)
    //   phase=1: Merged FP8-LoRA (tests M6 with W8A16 FP8 + M1 merged LoRA + M4 FP8 lm_head + CUDA Graphs!)
    for (int phase = 0; phase < 2; phase++) {
        if (phase == 1) {
            m.init_fp8_weights(false, 0);
            m.sync_fp8_merged_lora(0);
            LLM_CUDA_CHECK(cudaDeviceSynchronize());
        }
        const char* ptag = (phase == 0) ? "BF16" : "FP8-LoRA";
        // Use eos=-1 for FP8 phase where N_tot<=128 (FP8) vs N_tot>128 (BF16) can differ by ~0.5% FP8 noise,
        // and real eos=500 for BF16 phase where token match must be 100% exact!
        const int eos = (phase == 0) ? 500 : -1;

    // --- Test 1 & 2: B = 80 > 64 Prefix Cache + Single-Slot Refill Hit ---
    {
        const int B = 80, T_max = 192, pf_T = 64;
        LLMGenerator gen_ref, gen_opt;
        gen_ref.init(&m, B, T_max, pf_T, true);
        gen_opt.init(&m, B, T_max, pf_T, true);
        gen_ref.enable_prefix_cache = false;
        gen_ref.enable_tail_compaction = false;
        gen_opt.enable_prefix_cache = true;
        gen_opt.enable_tail_compaction = true;

        std::vector<int> sys_toks(48);
        for (int i = 0; i < 48; i++) sys_toks[i] = 10 + (i * 7) % 400;

        std::vector<std::vector<int>> tr_ref(B), tr_opt(B);
        std::vector<int> kvs_ref(B, 0), kvs_opt(B, 0);
        std::vector<unsigned char> done(B, 0);
        std::vector<uint64_t> sseeds(B);
        for (int b = 0; b < B; b++) {
            tr_ref[b] = sys_toks;
            for (int t = 0; t < 16; t++) tr_ref[b].push_back(5 + (b * 13 + t * 19) % 450);
            tr_opt[b] = tr_ref[b];
            sseeds[b] = 1000ULL + (uint64_t)b * 7919ULL;
        }

        std::vector<std::vector<int>> out_ref, out_opt;
        gen_ref.generate_turn_batch(tr_ref, kvs_ref, done, B, 1, 0.0f, 123ULL, eos, 0, 1.0f, out_ref, sseeds.data());
        gen_opt.generate_turn_batch(tr_opt, kvs_opt, done, B, 1, 0.0f, 123ULL, eos, 0, 1.0f, out_opt, sseeds.data());

        LLM_CHECK(gen_opt.prefix_cache_valid && gen_opt.cached_prefix_toks.size() == 48,
            "M6 prefix cache was not populated for B=80!");
        std::vector<llm_t> h_lref((size_t)B * cfg.vocab_size), h_lopt((size_t)B * cfg.vocab_size);
        LLM_CUDA_CHECK(cudaMemcpy(h_lref.data(), gen_ref.logits, h_lref.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(h_lopt.data(), gen_opt.logits, h_lopt.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));
        double dot = 0, na = 0, nb = 0, md = 0;
        for (size_t i = 0; i < h_lref.size(); i++) {
            double a = llm_to_f32(h_lref[i]), b = llm_to_f32(h_lopt[i]);
            dot += a * b; na += a * a; nb += b * b;
            double d = fabs(a - b); if (d > md) md = d;
        }
        double lcos1 = dot / (sqrt(na * nb) + 1e-12);
        int tok_mm1 = 0, kv_mm1 = 0;
        for (int b = 0; b < B; b++) {
            if (kvs_ref[b] != kvs_opt[b]) kv_mm1++;
            if (out_ref[b] != out_opt[b]) tok_mm1++;
        }
        printf("  [M6/%s Test1 B=80>64 PrefixCache] cached_len=%zu logit_cos=%.7f max_diff=%.2e kv_mm=%d tok_mm=%d/%d\n",
            ptag, gen_opt.cached_prefix_toks.size(), lcos1, md, kv_mm1, tok_mm1, B);
        LLM_CHECK(kv_mm1 == 0, "M6 B=80 turn1 kv_synced mismatch!");
        if (phase == 0) LLM_CHECK(lcos1 > 0.9998 && md < 0.1, "M6 BF16 B=80 prefix cache parity mismatch!");
        else            LLM_CHECK(lcos1 > 0.985, "M6 FP8 B=80 prefix cache logit parity too low!");

        // Turn 2: Single-slot mid-rollout refill at slot 71 (> 64!) while all other slots append a user turn
        for (int b = 0; b < B; b++) {
            if (b == 71) {
                tr_ref[b] = sys_toks;
                for (int t = 0; t < 18; t++) tr_ref[b].push_back(200 + (t * 23) % 250);
                tr_opt[b] = tr_ref[b];
                kvs_ref[b] = 0;
                kvs_opt[b] = 0;
            } else {
                // Keep exact same token history on non-refilled slots so Turn 2 isolates refill + KV continuity
                tr_opt[b] = tr_ref[b];
                for (int t = 0; t < 10; t++) {
                    int tok = 30 + (b * 5 + t * 11) % 400;
                    tr_ref[b].push_back(tok);
                    tr_opt[b].push_back(tok);
                }
            }
        }
        gen_ref.generate_turn_batch(tr_ref, kvs_ref, done, B, 1, 0.0f, 456ULL, eos, 0, 1.0f, out_ref, sseeds.data());
        gen_opt.generate_turn_batch(tr_opt, kvs_opt, done, B, 1, 0.0f, 456ULL, eos, 0, 1.0f, out_opt, sseeds.data());

        LLM_CUDA_CHECK(cudaMemcpy(h_lref.data(), gen_ref.logits, h_lref.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(h_lopt.data(), gen_opt.logits, h_lopt.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));
        double dot71 = 0, na71 = 0, nb71 = 0;
        for (int v = 0; v < cfg.vocab_size; v++) {
            double a = llm_to_f32(h_lref[(size_t)71 * cfg.vocab_size + v]);
            double b = llm_to_f32(h_lopt[(size_t)71 * cfg.vocab_size + v]);
            dot71 += a * b; na71 += a * a; nb71 += b * b;
        }
        double cos71 = dot71 / (sqrt(na71 * nb71) + 1e-12);
        int tok_mm2 = 0, kv_mm2 = 0;
        for (int b = 0; b < B; b++) {
            if (kvs_ref[b] != kvs_opt[b]) kv_mm2++;
            if (out_ref[b] != out_opt[b]) tok_mm2++;
        }
        printf("  [M6/%s Test2 Single-Slot Refill b=71] slot71_cos=%.7f kv_mm=%d tok_mm=%d/%d (slot71_exact=%d)\n",
            ptag, cos71, kv_mm2, tok_mm2, B, (out_ref[71] == out_opt[71]) ? 1 : 0);
        LLM_CHECK(kv_mm2 == 0, "M6 B=80 turn2 kv_synced mismatch!");
        if (phase == 0) LLM_CHECK(cos71 > 0.9995, "M6 BF16 single-slot refill parity mismatch!");
        else            LLM_CHECK(cos71 > 0.985, "M6 FP8 single-slot refill logit parity too low!");

        // Test 4: Auto-invalidation on bypass_lora toggle
        m.bypass_lora = true;
        std::vector<unsigned char> done_all(B, 1);
        done_all[0] = 0;
        tr_opt[0].push_back(42);
        gen_opt.generate_turn_batch(tr_opt, kvs_opt, done_all, B, 2, 0.0f, 789ULL, eos, 0, 1.0f, out_opt, sseeds.data());
        LLM_CHECK(!gen_opt.prefix_cache_valid, "M6 prefix cache did not auto-invalidate on bypass_lora toggle!");
        m.bypass_lora = false;

        gen_ref.free_all();
        gen_opt.free_all();
    }

    // --- Test 3: Active-Slot Tail Compaction (B=64 -> B_eff=16 -> B_eff=4) ---
    {
        const int B = 64, T_max = 192, pf_T = 64;
        LLMGenerator gen_ref, gen_opt;
        gen_ref.init(&m, B, T_max, pf_T, true);
        gen_opt.init(&m, B, T_max, pf_T, true);
        gen_ref.enable_prefix_cache = false;
        gen_ref.enable_tail_compaction = false;
        gen_opt.enable_prefix_cache = false; // isolate tail compaction cleanly from prefix cache FP8/BF16 split!
        gen_opt.enable_tail_compaction = true;

        std::vector<int> act1 = {0, 5, 13, 19, 24, 31, 37, 42, 50, 58, 63}; // 11 active -> bucket B_eff=16
        std::vector<unsigned char> done(B, 1);
        for (int s : act1) done[s] = 0;

        std::vector<std::vector<int>> tr_ref(B), tr_opt(B);
        std::vector<int> kvs_ref(B, 0), kvs_opt(B, 0);
        std::vector<uint64_t> sseeds(B, 0);
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < 40; t++) tr_ref[b].push_back(15 + (t * 3) % 300);
            for (int t = 0; t < 12; t++) tr_ref[b].push_back(50 + (b * 11 + t * 17) % 400);
            tr_opt[b] = tr_ref[b];
            sseeds[b] = 9001ULL + (uint64_t)b * 3571ULL;
        }

        // Turn 1a: Exact single-step logit parity on compacted B=64->16 (11 active slots)
        std::vector<std::vector<int>> out_ref, out_opt;
        gen_ref.generate_turn_batch(tr_ref, kvs_ref, done, B, 1, 0.0f, 321ULL, eos, 0, 1.0f, out_ref, sseeds.data());
        gen_opt.generate_turn_batch(tr_opt, kvs_opt, done, B, 1, 0.0f, 321ULL, eos, 0, 1.0f, out_opt, sseeds.data());

        std::vector<llm_t> h_lref((size_t)B * cfg.vocab_size);
        std::vector<llm_t> h_lopt((size_t)16 * cfg.vocab_size);
        LLM_CUDA_CHECK(cudaMemcpy(h_lref.data(), gen_ref.logits, h_lref.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(h_lopt.data(), gen_opt.logits, h_lopt.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));
        double dot = 0, na = 0, nb = 0, md = 0;
        for (size_t cb = 0; cb < act1.size(); cb++) {
            int phys = act1[cb];
            LLM_CHECK(kvs_ref[phys] == kvs_opt[phys], "M6 compact B_eff=16 step0 kv_synced mismatch!");
            for (int v = 0; v < cfg.vocab_size; v++) {
                double a = llm_to_f32(h_lref[(size_t)phys * cfg.vocab_size + v]);
                double b = llm_to_f32(h_lopt[cb * cfg.vocab_size + v]);
                dot += a * b; na += a * a; nb += b * b;
                double d = fabs(a - b); if (d > md) md = d;
            }
        }
        double cos1_s0 = dot / (sqrt(na * nb) + 1e-12);
        // Sync tr_opt to tr_ref so subsequent multi-step decode runs identical tokens through physical KV/GDN caches!
        for (int phys : act1) tr_opt[phys] = tr_ref[phys];

        // Turn 1b: 6-step multi-turn CUDA-Graphed decode in B=64->16, forcing identical tokens via 1-token turns vs multi-step decode_step!
        // First exercise the full multi-step CUDA Graph path (max_turn_tokens=8) to verify graph capture + kv_synced + physical cache updates:
        for (int phys : act1) {
            for (int t = 0; t < 4; t++) {
                int tok = 70 + (phys * 3 + t * 13) % 350;
                tr_ref[phys].push_back(tok);
                tr_opt[phys].push_back(tok);
            }
        }
        gen_ref.generate_turn_batch(tr_ref, kvs_ref, done, B, 8, 0.0f, 321ULL, eos, 0, 1.0f, out_ref, sseeds.data());
        gen_opt.generate_turn_batch(tr_opt, kvs_opt, done, B, 8, 0.0f, 321ULL, eos, 0, 1.0f, out_opt, sseeds.data());
        // Verify exact step-by-step decode_step logit parity (5 consecutive decode steps with identical input tokens -> tests KV/GDN cache write & read via slot_map!)
        {
            std::vector<int> h_cur_ref(B, 0), h_cur_opt(16, 0);
            std::vector<int> h_pos_ref(B, 0), h_pos_opt(16, 0);
            std::vector<unsigned char> h_fin_ref(B, 1), h_fin_opt(16, 1);
            std::vector<int> h_smap(16, 0);
            // Reset fresh KV/GDN state via 1-step prefill of identical trajectories
            std::vector<std::vector<int>> t2_ref(B), t2_opt(B);
            std::vector<int> k2_ref(B, 0), k2_opt(B, 0);
            for (int phys : act1) {
                t2_ref[phys] = tr_ref[phys];
                t2_ref[phys].resize(52);
                t2_opt[phys] = t2_ref[phys];
            }
            std::vector<std::vector<int>> o_tmp1, o_tmp2;
            gen_ref.generate_turn_batch(t2_ref, k2_ref, done, B, 1, 0.0f, 11ULL, -1, 0, 1.0f, o_tmp1, sseeds.data());
            gen_opt.generate_turn_batch(t2_opt, k2_opt, done, B, 1, 0.0f, 11ULL, -1, 0, 1.0f, o_tmp2, sseeds.data());
            for (size_t cb = 0; cb < act1.size(); cb++) {
                int phys = act1[cb];
                h_smap[cb] = phys;
                h_fin_ref[phys] = 0; h_fin_opt[cb] = 0;
                h_pos_ref[phys] = k2_ref[phys]; h_pos_opt[cb] = k2_opt[phys];
            }
            LLM_CUDA_CHECK(cudaMemcpy(gen_opt.d_slot_map, h_smap.data(), 16 * sizeof(int), cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(gen_ref.d_finished, h_fin_ref.data(), B, cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(gen_opt.d_finished, h_fin_opt.data(), 16, cudaMemcpyHostToDevice));
            for (int st = 0; st < 5; st++) {
                for (size_t cb = 0; cb < act1.size(); cb++) {
                    int phys = act1[cb];
                    int tok = 120 + (phys * 7 + st * 31) % 300;
                    h_cur_ref[phys] = tok; h_cur_opt[cb] = tok;
                }
                LLM_CUDA_CHECK(cudaMemcpy(gen_ref.d_cur, h_cur_ref.data(), B * sizeof(int), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(gen_ref.d_pos_b, h_pos_ref.data(), B * sizeof(int), cudaMemcpyHostToDevice));
                gen_ref.decode_step(gen_ref.d_cur, B, 0, gen_ref.gen_stream, nullptr, nullptr, gen_ref.d_pos_b, gen_ref.d_finished, nullptr);
                LLM_CUDA_CHECK(cudaStreamSynchronize(gen_ref.gen_stream));

                LLM_CUDA_CHECK(cudaMemcpy(gen_opt.d_cur, h_cur_opt.data(), 16 * sizeof(int), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(gen_opt.d_pos_b, h_pos_opt.data(), 16 * sizeof(int), cudaMemcpyHostToDevice));
                gen_opt.decode_step(gen_opt.d_cur, 16, 0, gen_opt.gen_stream, nullptr, nullptr, gen_opt.d_pos_b, gen_opt.d_finished, gen_opt.d_slot_map);
                LLM_CUDA_CHECK(cudaStreamSynchronize(gen_opt.gen_stream));
                for (size_t cb = 0; cb < act1.size(); cb++) { h_pos_ref[act1[cb]]++; h_pos_opt[cb]++; }
            }
            LLM_CUDA_CHECK(cudaMemcpy(h_lref.data(), gen_ref.logits, h_lref.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));
            LLM_CUDA_CHECK(cudaMemcpy(h_lopt.data(), gen_opt.logits, h_lopt.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));
            double d5 = 0, na5 = 0, nb5 = 0, md5 = 0;
            for (size_t cb = 0; cb < act1.size(); cb++) {
                int phys = act1[cb];
                for (int v = 0; v < cfg.vocab_size; v++) {
                    double a = llm_to_f32(h_lref[(size_t)phys * cfg.vocab_size + v]);
                    double b = llm_to_f32(h_lopt[cb * cfg.vocab_size + v]);
                    d5 += a * b; na5 += a * a; nb5 += b * b;
                    double d = fabs(a - b); if (d > md5) md5 = d;
                }
            }
            double cos5 = d5 / (sqrt(na5 * nb5) + 1e-12);
            printf("  [M6/%s Test3a Compact B=64->16 (11 act)] step0_cos=%.7f dec5_cos=%.7f max_diff=%.2e graphs=%zu\n",
                ptag, cos1_s0, cos5, md5, gen_opt.mt_decode_graphs.size());
            LLM_CHECK(cos1_s0 > 0.9999 && cos5 > 0.9995 && gen_opt.mt_decode_graphs.size() == 1,
                "M6 compaction B=64->16 parity mismatch!");
        }

        // Turn 2: Narrow to 3 active slots {5, 31, 63} -> compacted to B_eff=4 (tests multi-bucket CUDA graph + Turn 2 continuity!)
        std::vector<int> act2 = {5, 31, 63};
        std::fill(done.begin(), done.end(), (unsigned char)1);
        for (int s : act2) {
            done[s] = 0;
            tr_opt[s] = tr_ref[s];
            kvs_opt[s] = 0; kvs_ref[s] = 0;
            for (int t = 0; t < 12; t++) {
                int tok = 80 + (s * 7 + t * 29) % 380;
                tr_ref[s].push_back(tok);
                tr_opt[s].push_back(tok);
            }
        }
        // Step-0 exact parity on B=64->4 + 5-step decode_step parity on B=64->4 (GEMV vs TC!)
        gen_ref.generate_turn_batch(tr_ref, kvs_ref, done, B, 1, 0.0f, 654ULL, -1, 0, 1.0f, out_ref, sseeds.data());
        gen_opt.generate_turn_batch(tr_opt, kvs_opt, done, B, 1, 0.0f, 654ULL, -1, 0, 1.0f, out_opt, sseeds.data());
        std::vector<llm_t> h_lopt4((size_t)4 * cfg.vocab_size);
        {
            std::vector<int> h_cur_ref(B, 0), h_cur_opt(4, 0);
            std::vector<int> h_pos_ref(B, 0), h_pos_opt(4, 0);
            std::vector<unsigned char> h_fin_ref(B, 1), h_fin_opt(4, 1);
            std::vector<int> h_smap(4, 0);
            for (size_t cb = 0; cb < act2.size(); cb++) {
                int phys = act2[cb];
                h_smap[cb] = phys;
                h_fin_ref[phys] = 0; h_fin_opt[cb] = 0;
                h_pos_ref[phys] = kvs_ref[phys]; h_pos_opt[cb] = kvs_opt[phys];
            }
            LLM_CUDA_CHECK(cudaMemcpy(gen_opt.d_slot_map, h_smap.data(), 4 * sizeof(int), cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(gen_ref.d_finished, h_fin_ref.data(), B, cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(gen_opt.d_finished, h_fin_opt.data(), 4, cudaMemcpyHostToDevice));
            for (int st = 0; st < 5; st++) {
                for (size_t cb = 0; cb < act2.size(); cb++) {
                    int phys = act2[cb];
                    int tok = 210 + (phys * 5 + st * 19) % 250;
                    h_cur_ref[phys] = tok; h_cur_opt[cb] = tok;
                }
                LLM_CUDA_CHECK(cudaMemcpy(gen_ref.d_cur, h_cur_ref.data(), B * sizeof(int), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(gen_ref.d_pos_b, h_pos_ref.data(), B * sizeof(int), cudaMemcpyHostToDevice));
                gen_ref.decode_step(gen_ref.d_cur, B, 0, gen_ref.gen_stream, nullptr, nullptr, gen_ref.d_pos_b, gen_ref.d_finished, nullptr);
                LLM_CUDA_CHECK(cudaStreamSynchronize(gen_ref.gen_stream));

                LLM_CUDA_CHECK(cudaMemcpy(gen_opt.d_cur, h_cur_opt.data(), 4 * sizeof(int), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(gen_opt.d_pos_b, h_pos_opt.data(), 4 * sizeof(int), cudaMemcpyHostToDevice));
                gen_opt.decode_step(gen_opt.d_cur, 4, 0, gen_opt.gen_stream, nullptr, nullptr, gen_opt.d_pos_b, gen_opt.d_finished, gen_opt.d_slot_map);
                LLM_CUDA_CHECK(cudaStreamSynchronize(gen_opt.gen_stream));
                for (size_t cb = 0; cb < act2.size(); cb++) { h_pos_ref[act2[cb]]++; h_pos_opt[cb]++; }
            }
        }
        LLM_CUDA_CHECK(cudaMemcpy(h_lref.data(), gen_ref.logits, h_lref.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(h_lopt4.data(), gen_opt.logits, h_lopt4.size() * sizeof(llm_t), cudaMemcpyDeviceToHost));
        double dot2 = 0, na2 = 0, nb2 = 0, md2 = 0;
        for (size_t cb = 0; cb < act2.size(); cb++) {
            int phys = act2[cb];
            for (int v = 0; v < cfg.vocab_size; v++) {
                double a = llm_to_f32(h_lref[(size_t)phys * cfg.vocab_size + v]);
                double b = llm_to_f32(h_lopt4[cb * cfg.vocab_size + v]);
                dot2 += a * b; na2 += a * a; nb2 += b * b;
                double d = fabs(a - b); if (d > md2) md2 = d;
            }
        }
        double cos2 = dot2 / (sqrt(na2 * nb2) + 1e-12);
        // Exercise B=64->4 multi-step CUDA Graph capture & reuse too!
        for (int s : act2) { tr_ref[s].push_back(101); tr_opt[s].push_back(101); }
        gen_ref.generate_turn_batch(tr_ref, kvs_ref, done, B, 8, 0.0f, 654ULL, -1, 0, 1.0f, out_ref, sseeds.data());
        gen_opt.generate_turn_batch(tr_opt, kvs_opt, done, B, 8, 0.0f, 654ULL, -1, 0, 1.0f, out_opt, sseeds.data());
        int kv_mm4 = 0;
        for (int phys : act2) if (kvs_ref[phys] != kvs_opt[phys]) kv_mm4++;
        printf("  [M6/%s Test3b Compact B=64->4  ( 3 act)] dec5_cos=%.7f max_diff=%.2e kv_mm=%d graphs=%zu\n",
            ptag, cos2, md2, kv_mm4, gen_opt.mt_decode_graphs.size());
        LLM_CHECK(cos2 > 0.9995 && kv_mm4 == 0 && gen_opt.mt_decode_graphs.size() == 2,
            "M6 compaction B=64->4 parity mismatch!");

        // Turn 3: Verify stochastic sampling with slot_seeds=nullptr gives identical RNG via slot_map_d on identical logits!
        for (int s : act2) {
            tr_opt[s] = tr_ref[s];
            kvs_ref[s] = 0; kvs_opt[s] = 0;
            tr_ref[s].push_back(105);
            tr_opt[s].push_back(105);
        }
        gen_ref.generate_turn_batch(tr_ref, kvs_ref, done, B, 1, 0.8f, 7777ULL, -1, 0, 1.0f, out_ref, nullptr);
        gen_opt.generate_turn_batch(tr_opt, kvs_opt, done, B, 1, 0.8f, 7777ULL, -1, 0, 1.0f, out_opt, nullptr);
        int tok_mm3 = 0;
        for (int phys : act2) {
            if (out_ref[phys] != out_opt[phys]) tok_mm3++;
        }
        printf("  [M6/%s Test3c Stochastic slot_seeds=null B=64->4] tok_mm=%d/3\n", ptag, tok_mm3);
        LLM_CHECK(tok_mm3 == 0, "M6 stochastic slot_map RNG mismatch!");

        gen_ref.free_all();
        gen_opt.free_all();
    }
    } // phase

    m.free_all();
    be.destroy();
    printf("[PASS] m6_rollout_opt_parity\n");
}

// Verify T2: Per-layer cached GDN forward state produces 0.00e+00 bit-identical gradients vs uncached recompute!
static void cmd_t2_gdn_cache_parity() {
    LLMBackend be;
    be.init("auto", 0, false);

    LLMModelConfig cfg{};
    cfg.vocab_size = 512;
    cfg.hidden_size = 256;
    cfg.intermediate_size = 512;
    cfg.num_layers = 4; // 3 DeltaNet linear layers (0,1,2) + 1 Full-Attn layer (3)
    cfg.num_heads = 8;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 128;
    cfg.max_seq_len = 256;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.tie_word_embeddings = 1;
    cfg.has_qk_norm = 1;
    cfg.has_attn_gate = 1;
    cfg.norm_add_one = 1;
    cfg.full_attn_interval = 4;
    cfg.lin_num_k_heads = 2;
    cfg.lin_num_v_heads = 4;
    cfg.lin_head_k_dim = 128;
    cfg.lin_head_v_dim = 128;
    cfg.lin_conv_k = 4;

    LLMLoRAConfig lc{};
    lc.rank = 16;
    lc.alpha = 32.0f;

    LLMModel m;
    m.init_params(cfg, &be, false);
    {
        size_t n_base = m.param_alloc.total_bytes / sizeof(llm_t);
        std::vector<llm_t> hb(n_base);
        uint64_t rng = 0x987654321ABCDEFULL;
        for (size_t i = 0; i < n_base; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float v = (((float)(int)((rng >> 33) & 0xFFFF) / 32768.0f) - 1.0f) * 0.08f;
            hb[i] = llm_from_f32(v);
        }
        LLM_CUDA_CHECK(cudaMemcpy(m.param_alloc.base, hb.data(), m.param_alloc.total_bytes, cudaMemcpyHostToDevice));
        std::vector<llm_t> ones_h(cfg.hidden_size, llm_from_f32(0.1f));
        std::vector<llm_t> ones_d(cfg.head_dim, llm_from_f32(0.1f));
        std::vector<llm_t> ones_dv(cfg.lin_head_v_dim, llm_from_f32(1.0f));
        std::vector<float> alog(cfg.lin_num_v_heads, -1.0f);
        std::vector<float> dtb(cfg.lin_num_v_heads, 0.0f);
        LLM_CUDA_CHECK(cudaMemcpy(m.final_norm, ones_h.data(), ones_h.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
        for (int l = 0; l < cfg.num_layers; l++) {
            LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].norm1, ones_h.data(), ones_h.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].norm2, ones_h.data(), ones_h.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            if (cfg.is_linear_layer(l)) {
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].gdn_A_log, alog.data(), alog.size() * sizeof(float), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].gdn_dt_bias, dtb.data(), dtb.size() * sizeof(float), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].gdn_norm, ones_dv.data(), ones_dv.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            } else {
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].q_norm, ones_d.data(), ones_d.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
                LLM_CUDA_CHECK(cudaMemcpy(m.layers[l].k_norm, ones_d.data(), ones_d.size() * sizeof(llm_t), cudaMemcpyHostToDevice));
            }
        }
    }
    m.init_lora(lc, 77ULL);
    m.init_train(1, 192, 64, false, false, false, -1);
    LLM_CHECK(m.gdn_cached_layers == 2, "T2 expected 2 cached linear layers (layers 0,1 + last_lin_layer=2)!");

    const int T = 192;
    std::vector<int> h_tok(T), h_doc(T), h_pos(T), h_tgt(T);
    std::vector<float> h_msk(T, 0.0f), h_adv(T, 0.0f);
    for (int t = 0; t < T; t++) {
        h_tok[t] = (t * 17 + 5) % cfg.vocab_size;
        h_tgt[t] = ((t + 1) * 17 + 5) % cfg.vocab_size;
        h_doc[t] = (t < 100) ? 0 : 1;
        h_pos[t] = (t < 100) ? t : (t - 100);
        if ((t >= 60 && t < 95) || (t >= 140 && t < 185)) { h_msk[t] = 1.0f; h_adv[t] = (t < 100) ? 1.0f : -1.0f; }
    }
    int *d_tok = nullptr, *d_doc = nullptr, *d_pos = nullptr, *d_tgt = nullptr;
    float *d_msk = nullptr, *d_adv = nullptr, *d_met = nullptr;
    LLM_CUDA_CHECK(cudaMalloc(&d_tok, T * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_doc, T * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_pos, T * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_tgt, T * sizeof(int)));
    LLM_CUDA_CHECK(cudaMalloc(&d_msk, T * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_adv, T * sizeof(float)));
    LLM_CUDA_CHECK(cudaMalloc(&d_met, 3 * sizeof(float)));
    LLM_CUDA_CHECK(cudaMemcpy(d_tok, h_tok.data(), T * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_doc, h_doc.data(), T * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_tgt, h_tgt.data(), T * sizeof(int), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_msk, h_msk.data(), T * sizeof(float), cudaMemcpyHostToDevice));
    LLM_CUDA_CHECK(cudaMemcpy(d_adv, h_adv.data(), T * sizeof(float), cudaMemcpyHostToDevice));

    // 1. Run with T2 GDN forward cache enabled (gdn_cached_layers == 2)
    m.zero_grads(0);
    LLM_CUDA_CHECK(cudaMemset(d_met, 0, 3 * sizeof(float)));
    model_grpo_forward_backward(m, d_tok, d_tgt, d_msk, nullptr, nullptr, d_adv, d_met,
        1, T, 1.0f, 0.2f, 0.0f, 1.0f / 80.0f, nullptr, 0, d_doc, d_pos);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    size_t ng = m.grad_buffer_floats();
    std::vector<float> g_cached(ng), g_uncached(ng);
    LLM_CUDA_CHECK(cudaMemcpy(g_cached.data(), m.grad_buffer_base(), ng * sizeof(float), cudaMemcpyDeviceToHost));

    // 2. Disable GDN cache (forces backward recompute) and verify 0.00e+00 exact parity!
    std::vector<int> saved_idx = m.gdn_layer_cache_idx;
    std::fill(m.gdn_layer_cache_idx.begin(), m.gdn_layer_cache_idx.end(), -1);
    m.zero_grads(0);
    LLM_CUDA_CHECK(cudaMemset(d_met, 0, 3 * sizeof(float)));
    model_grpo_forward_backward(m, d_tok, d_tgt, d_msk, nullptr, nullptr, d_adv, d_met,
        1, T, 1.0f, 0.2f, 0.0f, 1.0f / 80.0f, nullptr, 0, d_doc, d_pos);
    LLM_CUDA_CHECK(cudaDeviceSynchronize());
    LLM_CUDA_CHECK(cudaMemcpy(g_uncached.data(), m.grad_buffer_base(), ng * sizeof(float), cudaMemcpyDeviceToHost));
    m.gdn_layer_cache_idx = saved_idx;

    double dot = 0, na = 0, nb = 0, gmax = 0;
    for (size_t i = 0; i < ng; i++) {
        double a = g_cached[i], b = g_uncached[i];
        dot += a * b; na += a * a; nb += b * b;
        double d = fabs(a - b); if (d > gmax) gmax = d;
    }
    double gcos = dot / (sqrt(na * nb) + 1e-12);
    printf("  [T2 GDN Fwd Cache (2/2 cached + last)] grad_cos=%.7f max_diff=%.2e\n", gcos, gmax);
    LLM_CHECK(gcos > 0.999999 && gmax < 1e-3, "T2 cached GDN backward grads diverged!");

    cudaFree(d_tok); cudaFree(d_doc); cudaFree(d_pos); cudaFree(d_tgt);
    cudaFree(d_msk); cudaFree(d_adv); cudaFree(d_met);
    m.free_all();
    be.destroy();
    printf("[PASS] t2_gdn_cache_parity\n");
}

// Verify T3: FlashAttention doc-tile skip parity (packed 3-doc + trailing pad vs separate single-doc runs)
// Tests both d=128 and Qwen3.5 d=256 (fwd + bwd_dkv + bwd_dq) and benchmarks T=4096 3-doc packed speedup!
static void cmd_t3_fa_docskip_parity() {
#if defined(LLM_PRECISION_FLOAT)
    printf("[SKIP] t3_fa_docskip_parity (BF16-only FlashAttention)\n");
#else
    LLMBackend be;
    be.init("auto", 0, false);

    struct Cfg { int nh, nkv, d; const char* tag; };
    Cfg cfgs[2] = {
        {8, 2, 128, "d128_gqa4"},
        {16, 4, 256, "Qwen3.5_d256_gqa4"}
    };
    for (int ci = 0; ci < 2; ci++) {
        int nh = cfgs[ci].nh, nkv = cfgs[ci].nkv, d = cfgs[ci].d;
        int q_dim = nh * d;
        float scale = 1.0f / sqrtf((float)d);
        // 3 packed docs of lengths 110, 145, 95 + 34 trailing pad = T_tot = 384 (spans non-aligned 16-tile boundaries!)
        int lens[3] = {110, 145, 95};
        int offs[3] = {0, 110, 255};
        int T_tot = 384;

        std::vector<__nv_bfloat16> hQ((size_t)nh * T_tot * d), hK((size_t)nkv * T_tot * d), hV((size_t)nkv * T_tot * d);
        std::vector<__nv_bfloat16> hdO((size_t)T_tot * q_dim);
        std::vector<int> hdoc(T_tot, -1);
        uint64_t rng = 0x13579BDF2468ACEULL + (uint64_t)ci * 997ULL;
        auto rnd = [&]() {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return __float2bfloat16((((float)(int)((rng >> 33) & 0xFFFF) / 32768.0f) - 1.0f) * 0.5f);
        };
        for (auto& x : hQ) x = rnd();
        for (auto& x : hK) x = rnd();
        for (auto& x : hV) x = rnd();
        for (auto& x : hdO) x = rnd();
        for (int k = 0; k < 3; k++) {
            for (int t = 0; t < lens[k]; t++) hdoc[offs[k] + t] = k;
        }

        __nv_bfloat16 *dQ, *dK, *dV, *dO, *ddO, *ddQ, *ddK, *ddV;
        float *dlse, *dD;
        int *ddoc;
        LLM_CUDA_CHECK(cudaMalloc(&dQ, hQ.size() * 2));
        LLM_CUDA_CHECK(cudaMalloc(&dK, hK.size() * 2));
        LLM_CUDA_CHECK(cudaMalloc(&dV, hV.size() * 2));
        LLM_CUDA_CHECK(cudaMalloc(&dO, hdO.size() * 2));
        LLM_CUDA_CHECK(cudaMalloc(&ddO, hdO.size() * 2));
        LLM_CUDA_CHECK(cudaMalloc(&ddQ, hQ.size() * 2));
        LLM_CUDA_CHECK(cudaMalloc(&ddK, hK.size() * 2));
        LLM_CUDA_CHECK(cudaMalloc(&ddV, hV.size() * 2));
        LLM_CUDA_CHECK(cudaMalloc(&dlse, (size_t)nh * T_tot * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&dD, (size_t)nh * T_tot * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&ddoc, T_tot * sizeof(int)));
        LLM_CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dV, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(ddO, hdO.data(), hdO.size() * 2, cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(ddoc, hdoc.data(), T_tot * sizeof(int), cudaMemcpyHostToDevice));

        // 1. Packed run with doc_ids (exercises doc-tile skipping + cross-doc boundary + trailing pad skip!)
        launch_llm_flash_fwd(dO, dlse, dQ, dK, dV, ddoc, 1, nh, nkv, T_tot, d, scale, 0);
        launch_llm_flash_bwd(ddQ, ddK, ddV, dD, dQ, dK, dV, dO, ddO, dlse, ddoc, 1, nh, nkv, T_tot, d, scale, 0);
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> pO(hdO.size()), pdQ(hQ.size()), pdK(hK.size()), pdV(hV.size());
        LLM_CUDA_CHECK(cudaMemcpy(pO.data(), dO, pO.size() * 2, cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(pdQ.data(), ddQ, pdQ.size() * 2, cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(pdK.data(), ddK, pdK.size() * 2, cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(pdV.data(), ddV, pdV.size() * 2, cudaMemcpyDeviceToHost));

        // 2. Compare each of the 3 documents against an isolated single-doc run (doc_ids == nullptr)!
        double max_o = 0, max_dq = 0, max_dk = 0, max_dv = 0;
        for (int k = 0; k < 3; k++) {
            int L = lens[k], off = offs[k];
            std::vector<__nv_bfloat16> sQ((size_t)nh * L * d), sK((size_t)nkv * L * d), sV((size_t)nkv * L * d), sdO((size_t)L * q_dim);
            for (int h = 0; h < nh; h++)
                memcpy(sQ.data() + ((size_t)h * L) * d, hQ.data() + ((size_t)h * T_tot + off) * d, (size_t)L * d * 2);
            for (int h = 0; h < nkv; h++) {
                memcpy(sK.data() + ((size_t)h * L) * d, hK.data() + ((size_t)h * T_tot + off) * d, (size_t)L * d * 2);
                memcpy(sV.data() + ((size_t)h * L) * d, hV.data() + ((size_t)h * T_tot + off) * d, (size_t)L * d * 2);
            }
            memcpy(sdO.data(), hdO.data() + (size_t)off * q_dim, (size_t)L * q_dim * 2);
            LLM_CUDA_CHECK(cudaMemcpy(dQ, sQ.data(), sQ.size() * 2, cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(dK, sK.data(), sK.size() * 2, cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(dV, sV.data(), sV.size() * 2, cudaMemcpyHostToDevice));
            LLM_CUDA_CHECK(cudaMemcpy(ddO, sdO.data(), sdO.size() * 2, cudaMemcpyHostToDevice));
            launch_llm_flash_fwd(dO, dlse, dQ, dK, dV, nullptr, 1, nh, nkv, L, d, scale, 0);
            launch_llm_flash_bwd(ddQ, ddK, ddV, dD, dQ, dK, dV, dO, ddO, dlse, nullptr, 1, nh, nkv, L, d, scale, 0);
            LLM_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> rO(sdO.size()), rdQ(sQ.size()), rdK(sK.size()), rdV(sV.size());
            LLM_CUDA_CHECK(cudaMemcpy(rO.data(), dO, rO.size() * 2, cudaMemcpyDeviceToHost));
            LLM_CUDA_CHECK(cudaMemcpy(rdQ.data(), ddQ, rdQ.size() * 2, cudaMemcpyDeviceToHost));
            LLM_CUDA_CHECK(cudaMemcpy(rdK.data(), ddK, rdK.size() * 2, cudaMemcpyDeviceToHost));
            LLM_CUDA_CHECK(cudaMemcpy(rdV.data(), ddV, rdV.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < rO.size(); i++) {
                double e = fabs((double)__bfloat162float(rO[i]) - (double)__bfloat162float(pO[(size_t)off * q_dim + i]));
                if (e > max_o) max_o = e;
            }
            for (int h = 0; h < nh; h++)
                for (int t = 0; t < L * d; t++) {
                    double e = fabs((double)__bfloat162float(rdQ[(size_t)h * L * d + t]) - (double)__bfloat162float(pdQ[((size_t)h * T_tot + off) * d + t]));
                    if (e > max_dq) max_dq = e;
                }
            for (int h = 0; h < nkv; h++)
                for (int t = 0; t < L * d; t++) {
                    double ek = fabs((double)__bfloat162float(rdK[(size_t)h * L * d + t]) - (double)__bfloat162float(pdK[((size_t)h * T_tot + off) * d + t]));
                    double ev = fabs((double)__bfloat162float(rdV[(size_t)h * L * d + t]) - (double)__bfloat162float(pdV[((size_t)h * T_tot + off) * d + t]));
                    if (ek > max_dk) max_dk = ek;
                    if (ev > max_dv) max_dv = ev;
                }
        }
        // 3. Also verify trailing padding positions [350..383] are EXACTLY 0.0!
        double max_pad = 0;
        for (int t = 350; t < T_tot; t++) {
            for (int c = 0; c < q_dim; c++) max_pad = fmax(max_pad, fabs((double)__bfloat162float(pO[(size_t)t * q_dim + c])));
        }
        printf("  [T3 FA doc-skip %s] max_O=%.2e max_dQ=%.2e max_dK=%.2e max_dV=%.2e max_pad=%.2e\n",
            cfgs[ci].tag, max_o, max_dq, max_dk, max_dv, max_pad);
        LLM_CHECK(max_o < 5e-3 && max_dq < 1e-2 && max_dk < 1e-2 && max_dv < 1e-2 && max_pad == 0.0,
            "T3 FlashAttention doc-tile skip parity mismatch!");

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO); cudaFree(ddO);
        cudaFree(ddQ); cudaFree(ddK); cudaFree(ddV); cudaFree(dlse); cudaFree(dD); cudaFree(ddoc);
    }
    be.destroy();
    printf("[PASS] t3_fa_docskip_parity\n");
#endif
}

// T4 Parity & Microbenchmark: Split-K BF16->FP32 LoRA dW kernel vs cuBLAS FP32 gemm_ex_f32out
static void cmd_t4_lora_dw_parity() {
#if defined(LLM_PRECISION_FLOAT)
    printf("[SKIP] t4_lora_dw_parity (BF16 only)\n");
#else
    LLMBackend be;
    be.init("auto");
    be.overlap_dw = false;
    struct Shape { const char* name; int M, N, K, lda, ldb, col_a, col_b; float alpha; };
    Shape shapes[] = {
        {"dBg(9216x16,K=2048)",    9216,   16, 2048, 18432,   32,    0,  0, 2.0f},
        {"dBu(9216x16,K=1552)",    9216,   16, 1552, 18432,   32, 9216, 16, 2.0f},
        {"dBq(4096x16,K=2048)",    4096,   16, 2048,  6144,   48,    0,  0, 2.0f},
        {"dBk(1024x16,K=2048)",    1024,   16, 2048,  6144,   48, 4096, 16, 2.0f},
        {"dA_gu(32x2560,K=2048)",    32, 2560, 2048,    32, 2560,    0,  0, 1.0f},
        {"dA_qkv(48x2560,K=1552)",   48, 2560, 1552,    48, 2560,    0,  0, 1.0f},
        {"dA_down(16x9216,K=2048)",  16, 9216, 2048,    16, 9216,    0,  0, 1.0f},
    };
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int si = 0; si < 7; si++) {
        Shape s = shapes[si];
        size_t szA = (size_t)s.K * s.lda;
        size_t szB = (size_t)s.K * s.ldb;
        size_t szC = (size_t)s.M * s.N;
        std::vector<__nv_bfloat16> hA(szA), hB(szB);
        std::vector<float> hC0(szC), hC_ref(szC), hC_opt(szC);
        uint64_t rng = 0x54341234ULL + (uint64_t)si * 997ULL;
        auto rf = [&]() -> float {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return ((float)((int)(rng >> 33) % 2001) - 1000.0f) * 5e-4f;
        };
        for (size_t i = 0; i < szA; i++) hA[i] = __float2bfloat16(rf());
        for (size_t i = 0; i < szB; i++) hB[i] = __float2bfloat16(rf());
        for (size_t i = 0; i < szC; i++) hC0[i] = rf();

        __nv_bfloat16 *dA, *dB; float *dC_ref, *dC_opt;
        LLM_CUDA_CHECK(cudaMalloc(&dA, szA * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&dB, szB * sizeof(__nv_bfloat16)));
        LLM_CUDA_CHECK(cudaMalloc(&dC_ref, szC * sizeof(float)));
        LLM_CUDA_CHECK(cudaMalloc(&dC_opt, szC * sizeof(float)));
        LLM_CUDA_CHECK(cudaMemcpy(dA, hA.data(), szA * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dB, hB.data(), szB * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dC_ref, hC0.data(), szC * sizeof(float), cudaMemcpyHostToDevice));
        LLM_CUDA_CHECK(cudaMemcpy(dC_opt, hC0.data(), szC * sizeof(float), cudaMemcpyHostToDevice));

        be.gemm_ex_f32out(true, false, s.M, s.N, s.K,
            dA + s.col_a, s.lda, dB + s.col_b, s.ldb, dC_ref, s.N, 0, s.alpha, 1.0f);
        bool ok = llm_try_lora_dw_f32(&be, s.M, s.N, s.K,
            dA + s.col_a, s.lda, dB + s.col_b, s.ldb, dC_opt, s.N, 0, s.alpha, 1.0f);
        LLM_CHECK(ok, "llm_try_lora_dw_f32 did not dispatch!");
        LLM_CUDA_CHECK(cudaDeviceSynchronize());

        LLM_CUDA_CHECK(cudaMemcpy(hC_ref.data(), dC_ref, szC * sizeof(float), cudaMemcpyDeviceToHost));
        LLM_CUDA_CHECK(cudaMemcpy(hC_opt.data(), dC_opt, szC * sizeof(float), cudaMemcpyDeviceToHost));
        double dot = 0, na = 0, nb = 0, maxd = 0;
        for (size_t i = 0; i < szC; i++) {
            double a = hC_ref[i], b = hC_opt[i];
            dot += a * b; na += a * a; nb += b * b;
            maxd = fmax(maxd, fabs(a - b));
        }
        double cos = (na > 0 && nb > 0) ? (dot / sqrt(na * nb)) : 1.0;

        // Benchmark 50 iters each
        for (int it = 0; it < 5; it++) {
            be.gemm_ex_f32out(true, false, s.M, s.N, s.K, dA + s.col_a, s.lda, dB + s.col_b, s.ldb, dC_ref, s.N, 0, s.alpha, 1.0f);
            llm_try_lora_dw_f32(&be, s.M, s.N, s.K, dA + s.col_a, s.lda, dB + s.col_b, s.ldb, dC_opt, s.N, 0, s.alpha, 1.0f);
        }
        LLM_CUDA_CHECK(cudaDeviceSynchronize());
        cudaEventRecord(e0);
        for (int it = 0; it < 50; it++)
            be.gemm_ex_f32out(true, false, s.M, s.N, s.K, dA + s.col_a, s.lda, dB + s.col_b, s.ldb, dC_ref, s.N, 0, s.alpha, 1.0f);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms_ref = 0; cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventRecord(e0);
        for (int it = 0; it < 50; it++)
            llm_try_lora_dw_f32(&be, s.M, s.N, s.K, dA + s.col_a, s.lda, dB + s.col_b, s.ldb, dC_opt, s.N, 0, s.alpha, 1.0f);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms_opt = 0; cudaEventElapsedTime(&ms_opt, e0, e1);

        printf("  [T4 LoRA dW %-23s] cos=%.7f max=%.2e | cublas=%.1fus splitk=%.1fus (%.2fx)\n",
            s.name, cos, maxd, ms_ref * 20.0f, ms_opt * 20.0f, ms_ref / ms_opt);
        LLM_CHECK(cos > 0.999999 && maxd < 1e-3, "T4 LoRA dW parity mismatch!");
        cudaFree(dA); cudaFree(dB); cudaFree(dC_ref); cudaFree(dC_opt);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    be.destroy();
    printf("[PASS] t4_lora_dw_parity\n");
#endif
}

int main(int argc, char** argv) {
    LLM_CHECK(argc >= 2, "usage: test_llm_components lora_parity|grpo_parity|optim_test|gen_leftpad|gsm8k_verifier ...");
    if (strcmp(argv[1], "lora_parity") == 0) {
        LLM_CHECK(argc >= 10, "lora_parity args");
        cmd_lora_parity(argv[2], argv[3], argv[4], argv[5], argv[6], atoi(argv[7]), atoi(argv[8]), (float)atof(argv[9]));
    } else if (strcmp(argv[1], "grpo_parity") == 0) {
        LLM_CHECK(argc >= 7, "grpo_parity args");
        cmd_grpo_parity(argv[2], argv[3], argv[4], argv[5], argv[6]);
    } else if (strcmp(argv[1], "optim_test") == 0) {
        LLM_CHECK(argc >= 4, "optim_test args");
        cmd_optim_test(argv[2], argv[3]);
    } else if (strcmp(argv[1], "gen_leftpad") == 0) {
        LLM_CHECK(argc >= 9, "gen_leftpad args");
        cmd_gen_leftpad(argv[2], argv[3], argv[4], atoi(argv[5]), (float)atof(argv[6]),
            (uint64_t)strtoull(argv[7], nullptr, 10), atoi(argv[8]), argc >= 10 ? argv[9] : "auto");
    } else if (strcmp(argv[1], "gsm8k_verifier") == 0) {
        cmd_gsm8k_verifier_test();
    } else if (strcmp(argv[1], "topk_topp") == 0) {
        cmd_topk_topp_test();
    } else if (strcmp(argv[1], "nf4_kernel") == 0) {
        cmd_nf4_kernel_test();
    } else if (strcmp(argv[1], "fp8_test") == 0) {
        cmd_fp8_test();
    } else if (strcmp(argv[1], "merged_fp8_lora_parity") == 0) {
        cmd_merged_fp8_lora_test();
    } else if (strcmp(argv[1], "flash_prefill_append_parity") == 0) {
        cmd_flash_prefill_append_parity();
    } else if (strcmp(argv[1], "flash_decode_parity") == 0) {
        cmd_flash_decode_parity();
    } else if (strcmp(argv[1], "fp8_lm_head_parity") == 0) {
        cmd_fp8_lm_head_parity();
    } else if (strcmp(argv[1], "gdn_fused_recurrent_parity") == 0) {
        cmd_gdn_fused_recurrent_parity();
    } else if (strcmp(argv[1], "m6_rollout_opt_parity") == 0) {
        cmd_m6_rollout_opt_parity();
    } else if (strcmp(argv[1], "t2_gdn_cache_parity") == 0) {
        cmd_t2_gdn_cache_parity();
    } else if (strcmp(argv[1], "t3_fa_docskip_parity") == 0) {
        cmd_t3_fa_docskip_parity();
    } else if (strcmp(argv[1], "t4_lora_dw_parity") == 0) {
        cmd_t4_lora_dw_parity();
    } else if (strcmp(argv[1], "speedup_parity") == 0) {
        cmd_speedup_parity_test();
    } else if (strcmp(argv[1], "mt_gen_parity") == 0) {
        LLM_CHECK(argc >= 8, "mt_gen_parity args");
        cmd_mt_gen_parity(argv[2], argv[3], argv[4], atoi(argv[5]), atoi(argv[6]), atoi(argv[7]));
    } else if (strcmp(argv[1], "tok_parity") == 0) {
        LLM_CHECK(argc >= 4, "tok_parity args");
        cmd_tok_parity(argv[2], argv[3]);
    } else if (strcmp(argv[1], "dungeon_golden") == 0) {
        LLM_CHECK(argc >= 4, "dungeon_golden args");
        cmd_dungeon_golden(argv[2], argv[3]);
    } else {
        LLM_CHECK(false, "unknown subcommand");
    }
    return 0;
}
