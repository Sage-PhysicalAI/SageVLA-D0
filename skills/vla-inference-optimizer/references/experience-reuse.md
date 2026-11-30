# Experience matching and variant adaptation

Run `scripts/search_experiences.py` with pattern, component and backend filters.
The catalog lives beside this reference in `experiences/`; metadata matches are
only candidates. Read explanation, variant conditions and relevant model cases.
The shape records and numerical evidence of a source case do not authorize
changing the target's activation, mask, precision or cache semantics.

For every operator record searched patterns/filters and matched IDs, including
no-match and unsupported-backend outcomes. Match these independent dimensions:

| Dimension | Required comparison |
|---|---|
| Semantics | norm reduction/epsilon/gamma convention, activation, bias/residual order, mask and position conventions |
| Shape | M/N/K, sequence lengths, heads, batch, views, padding and tail dimensions |
| Data | dtype/accumulation, strides, contiguity, weight packing and alignment |
| Component | AE versus VLM/VLMA versus vision and invocation count |
| State | cache contents, valid length, ownership, invalidation and reuse scope |
| Platform | backend/compiler/torch versions, GPU capability, capture and stream behavior |

Apply one matching variant in isolation and validate reference/intermediate/
final outputs, then kernel/partition and four full-stage timing metrics. Search
again for remaining cases after successful integration; do not mark a whole
operator family optimized when only one AE shape was covered.

## When a match fails

Preserve its exact numerical failure or repeated timing result. Diagnose whether
it is an implementation defect, semantic mismatch, shape/layout/dtype difference,
tail masking, insufficient parallelism, memory traffic, register pressure,
launch overhead, hardware/compiler issue or cache contract mismatch. Support
the diagnosis with inspection, profiler or targeted comparisons.

Create a linked follow-up candidate for a feasible adaptation: alternate tile,
layout/packing, reduction, mask-safe kernel, different fusion boundary, numerical
accumulation strategy, backend or component-specific path. If no valid candidate
exists, record the concrete reason and residual cost. Leave the original variant
and case intact; one failed new-model case does not invalidate the source case.

After validation, add a uniquely named variant with `parent_variant`, changed
conditions, separate AE/VLM component and shapes, implementation reference,
numerical evidence and actual benefit. A failed port followed by a successful
adaptation must leave both records discoverable. Backend ports need independent
validation and never inherit a source variant's performance status.
