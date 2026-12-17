<!-- DSPARK-EXPERIMENTAL: this branch is intentionally unqualified. -->

# Tensor DSpark experimental branch

This branch contains compiler/runtime support used by the AKAS
`dspark-experimental` branch. It is not production-qualified.

Every changed Python file starts with `DSPARK-EXPERIMENTAL`, and changed
functions/classes carry a `DSPARK-EXPERIMENTAL` comment. The corresponding
AKAS branch pins `tensor-workspace` to this branch.

The changes include WebGPU batched readback/prefix views, cold-measurement
working-set support, serialization inspection, and related compiler plumbing.
No performance or correctness promotion is implied by the branch name.