"""Fusion-legality guard for the persistent megakernel.

``build_megakernel`` must decline to fuse (return None) any stage-set whose
merged lowering declares oversized thread-local arrays: NVRTC must fully
unroll and register-allocate such kernels, making compilation pathological
and the result slower than the unfused stages. The guard inspects the
trial-lowered CUDA source (already computed for parameter normalization) and
must never reject the light fusions that stay well under the threshold.
"""

from tensor.compiler.megakernel.guard import (
    MAX_THREAD_LOCAL_ARRAY_ELEMENTS,
    fusion_legal,
    max_thread_local_array,
)


class TestMaxThreadLocalArray:
    def test_plain_local_array(self):
        assert max_thread_local_array("  float values_s2[8192];\n") == 8192

    def test_small_arrays(self):
        src = "  float source_s0[128];\n  bfloat16_t out_s1_local_cast[4];\n"
        assert max_thread_local_array(src) == 128

    def test_no_arrays(self):
        src = 'extern "C" __global__ void k(float* o) {\n}\n'
        assert max_thread_local_array(src) == 0

    def test_shared_memory_is_not_thread_local(self):
        src = (
            "extern __shared__ float smem[4096];\n"
            "__shared__ int tile[2048];\n"
        )
        assert max_thread_local_array(src) == 0

    def test_parameter_buffers_are_not_thread_local(self):
        src = 'extern "C" __global__ void k(float* out, int* idx) {\n}\n'
        assert max_thread_local_array(src) == 0

    def test_multi_word_types(self):
        src = (
            "  unsigned int packed[17];\n"
            "  long long wide[3];\n"
            "  int64_t offs[33];\n"
        )
        assert max_thread_local_array(src) == 33


class TestFusionLegal:
    def test_accepts_small_local_arrays(self):
        assert fusion_legal("  float source_s0[128];\n")

    def test_accepts_no_local_arrays(self):
        assert fusion_legal('extern "C" __global__ void k(float* o) {\n}\n')

    def test_accepts_at_threshold(self):
        n = MAX_THREAD_LOCAL_ARRAY_ELEMENTS
        assert fusion_legal(f"  float acc[{n}];\n")

    def test_rejects_above_threshold(self):
        n = MAX_THREAD_LOCAL_ARRAY_ELEMENTS + 1
        assert not fusion_legal(f"  float values_s2[{n}];\n")

    def test_threshold_constant_is_conservative(self):
        # Known-good fusions stay at or below a few hundred elements; the
        # pathological blow-ups the guard exists for are in the thousands.
        assert 256 <= MAX_THREAD_LOCAL_ARRAY_ELEMENTS <= 4096
