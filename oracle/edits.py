"""Candidate corrections (fix_*), probes (probe_*) and seeded bugs (bug_*) for the C++ side.

Applied to a build copy only. Each entry: (file, text that must occur once, new text).
"""
A, N = "attention.hpp", "numerics.hpp"
_DIV = "dot(q.data() + h * HD, key, HD) / std::sqrt(float(HD))"
SCALE = (A, _DIV, "dot(q.data() + h * HD, key, HD) * 0.04419417382415922f")
# kernel.py reduces each 64-slot tile from zero and then adds it to the decayed running sum
DENOM = [(A, "                sum *= scale;\n", "                sum *= scale;\n                float tile = 0;\n"),
         (A, "                    sum += e;\n                    float a = bf(e);", "                    tile += e;\n                    float a = bf(e);"),
         (A, "o[i] += a * key[i];\n                }\n", "o[i] += a * key[i];\n                }\n                sum += tile;\n")]
# kernel.py adds eps to the finished row/column sum, not before it
SINK = [(N, "        float sum=eps;\n", "        float sum=0;\n"),
        (N, "        for(int j=0;j<H;j++) at(j)/=sum;", "        sum+=eps;\n        for(int j=0;j<H;j++) at(j)/=sum;")]

EDITS = {
    "fix_scale": [SCALE],
    "fix_denominator": DENOM,
    "fix_sinkhorn": SINK,
    "fix_all": [SCALE, *DENOM, *SINK],
    # --- probes on top of fix_all: round exp/cos/sin from double, as the numpy side does (is a leftover difference libm?)
    "probe_exp": [(A, "std::exp(prev - mx)", "float(std::exp(double(prev - mx)))"),
                  (A, "std::exp(logits[j] - mx)", "float(std::exp(double(logits[j] - mx)))"),
                  (A, "std::exp(sink[h] - mx)", "float(std::exp(double(sink[h] - mx)))"),
                  (N, "return 1.f/(1.f+std::exp(-x));", "return 1.f/(1.f+float(std::exp(double(-x))));"),
                  (N, "sum+=(row[j]=std::exp(row[j]-mx));", "sum+=(row[j]=float(std::exp(double(row[j]-mx))));")],
    "probe_trig": [(N, "float c=std::cos(angle),s=std::sin(angle);", "float c=float(std::cos(double(angle))),s=float(std::sin(double(angle)));")],
    # --- seeded bugs, each a plausible porting mistake
    "bug_ring_order": [(A, "auto &slot = ring[(pos + i) % kWindowSlots];", "auto &slot = ring[(pos + i - 1) % kWindowSlots];")],
    "bug_index_pos": [(A, "rope(k, kIndexDim, pos + 1 - ratio, true);", "rope(k, kIndexDim, pos, true);")],
    "bug_latent_pos": [(A, "rope(latent, HD, pos + 1 - ratio, true);", "rope(latent, HD, pos, true);")],
    "bug_window_yarn": [(A, "rope(kv, HD, pos, layer >= 2);", "rope(kv, HD, pos, true);")],
    "bug_weight_bf16": [(A, "                    float a = bf(e);", "                    float a = e;")],
    "bug_score_bf16": [(A, "            scores[j] = bf(scores[j]);\n", "")],
    "bug_sim_bf16": [(A, "float sim = bf(dot(q.data() + kIndexDim * a, kptr, kIndexDim));", "float sim = dot(q.data() + kIndexDim * a, kptr, kIndexDim);")],
    "bug_kv_group": [(N, "int group=fmt==Format::Compressed ? 16:32;", "int group=32;")],
    "bug_topk_511": [(A, "selected = top(scores, kMaxSelected);", "selected = top(scores, kMaxSelected - 1);")],
    "bug_prefill_width": [("prompt.hpp", "std::min(128,n) : 0;", "0 : 0;")],
    "bug_carry": [("model.hpp", "x=norm(att.collapse(h),values(p+\"ffn_norm.weight\"));", "x=norm(carry.collapse(h),values(p+\"ffn_norm.weight\"));")],
    "bug_swiglu_clamp": [(N, "float v=std::min(gate[i],10.f);", "float v=std::clamp(gate[i],-10.f,10.f);")],
    "bug_engram_sqrt": [("model.hpp", "std::sqrt(std::max(std::abs(score),1.e-6f))", "std::max(std::abs(score),1.e-6f)")],
}
EDITS["probe_libm"] = EDITS["probe_exp"] + EDITS["probe_trig"]
