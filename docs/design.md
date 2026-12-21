# Rules

## Design
- If a design requires remembering to reset something, remove the thing.
- If a variable must be None before the loop, the loop body is in the
  wrong order — move the work to where the value exists.
- Many branches differing in one value = a table, not control flow.
- If a rewrite leaves the same branch count and same per-branch logic,
  it changed syntax, not design.
- Two fields that can disagree = one field with variants.
- Whoever produces the item decides its representation.
- Each layer gets its own vocabulary; translate at boundaries.
- Normalize what you act on. Preserve what you carry.
- Transient vs permanent is a property of every boundary.

## Types
- None spreading through signatures means the source is wrong, not that
  the call sites need guards.
- Absence is a property of inputs, not of internal state.
- Annotate boundaries, let inference handle interiors.
- Widening a type to satisfy the checker moves the problem to every caller.
- When Pyright says "might return None," look for an implicit fall-through.

## Process
- Design sessions and implementation sessions are different sessions.
  Hands on keyboard + "what should the shape be?" = wrong session.
- Get the constraining example before designing, not after.
- Trace one iteration by hand before calling a loop done.
- Write the done-state before starting. It doesn't change mid-session.
- Deterministic → test. Model-dependent → eval.
- Hand-edit fixtures to reach states the API won't produce on demand.