# Pi05 source onboarding

The initial model.yaml and experience cases document upstream contracts only.
Provide a converted checkpoint, source revision, tokenizer and real fixtures;
implement ModelAdapter around the actual native and deployment paths. No Pi05
weights or upstream inference code are packaged here.

The source accepts [views,224,224,3] images and [chunk,32] noise. Dynamic-state
Pi05 also tokenizes task/state and has a padded prefix with valid-length masks.
Measure this full input path separately from CUDA Graph replay. Do not assume
the empty-prompt September optimized branch applies to normal discrete-state
inputs. Initial examples below demonstrate mathematics only, not GPU speedups.
