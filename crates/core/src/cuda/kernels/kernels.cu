// One independently compiled device program, organized by operation.
#include "projection.cuh"
#include "projection_int8.cuh"
#include "projection_split_k.cuh"
#include "quantized_projection.cuh"
#include "quantized_vector.cuh"
#include "elementwise.cuh"
#include "sequence.cuh"
#include "greedy.cuh"
