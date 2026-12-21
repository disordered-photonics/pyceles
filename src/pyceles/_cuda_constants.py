"""Portable named mathematical constants for generated CUDA source.

Include this fragment once in a translation unit that needs these names.
Keep recurrence coefficients in their host tables and execution parameters
with their kernels.
"""

import math

# NVRTC does not guarantee M_PI. Emit round-trippable double literals and
# let each caller choose where to convert to its computation precision.
CUDA_MATH_CONSTANTS = f"""
namespace pyceles_math {{
constexpr double pi = {math.pi};
constexpr double inv_sqrt_two = {math.sqrt(0.5)};
}}
"""
