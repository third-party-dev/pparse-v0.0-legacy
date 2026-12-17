# Flux BSON.jl producer fixtures

Use Julia 1.10.10 with BSON 0.3.9 and Flux 0.16.5, and run
`julia --startup-file=no --project=ENV generate.jl` in a clean data
directory. These producer-only scripts do not run when pparse is tested.

Set `FLUX_LEGACY_BSON` to the local public Netron issue sample if available.
The format reference records its URL and checksum. The Julia oracle used
`BSON.parse`, which reads the BSON representation without evaluating a
model or resolving Julia module globals.
