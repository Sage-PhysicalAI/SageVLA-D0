# Graph-only adaptation

Allocate fixed-address input storage and capture an unchanged model execution.
This belongs to stage b. Upstream files also contain later optimizations; isolate
graph plumbing rather than importing their entire optimized branch.

Capture and warmup depend on selected backend, mutable model state and stream
rules. Test A/B/A requests, shape transitions, cache reset, original path, output
ownership and normal service use. Fixed pointer addresses do not establish
fixed input values. Dynamic-state Pi05 still prepares prompts outside replay.

The toolkit runner is a stateless single-device primitive. Stateful AE/VLM need
a model-specific reset and cache wrapper. Revalidate numerical outputs and all
four stage latencies; graph capture need not improve every configuration.
