using BSON, Flux, SHA

w = reshape(Float32.(1:6), 2, 3)
b = Float32[7, 8]
model = Chain(Dense(w, b, relu), Dense(reshape(Float32[9, 10], 1, 2), Float32[11]), softmax)
BSON.bson("modern.bson", Dict(:model => model))
BSON.bson("state.bson", Dict(:model_state => Flux.state(model)))
BSON.bson("aliases.bson", Dict(:model => Chain(Dense(w, b, relu), Dense(w, b, relu))))
for name in ["modern.bson", "state.bson", "aliases.bson"]
    println(name, " ", filesize(name), " ", bytes2hex(sha256(read(name))))
end
BSON.bson("bits.bson", Dict(:bits => ComplexF32[1+2im,3+4im], :flags => Bool[true,false], :scalar => fill(Int16(-5))))
