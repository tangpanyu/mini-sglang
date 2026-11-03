The SASS experiment uses CuAssembler from
https://github.com/cloudcores/CuAssembler at commit
`96a9f72baf00f40b9b299653fcef8d3e2b4a3d49` (MIT; see `LICENSE`).
`cuda13.patch` is the local compatibility patch used when reading the CUDA
13.2 cubin and its disassembly. The upstream repository is a separate external
dependency; it is not vendored here.

The recorded CUDA 13.2 experiment used Python packages `pyelftools==0.32`,
`sympy==1.14.0`, and `numpy==2.0.2` alongside this pinned checkout.

The patch is not a complete CUDA 13.2 assembler implementation: whole-cubin
reassembly failed for an unsupported `UP2UR` instruction. The experiment
assembles only selected instructions and patches their original cubin slots.
