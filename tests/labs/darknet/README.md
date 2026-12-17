# Darknet lab (yannt-lij)

Oracle tools; never imported by pparse or the unit tests. Evidence for `docs/formats/FORMAT-darknet.md`.

- `darknet_layout.py CFG [WEIGHTS]`: independent cfg -> weights layout (stdlib; numpy for the
  WEIGHTS checks). Prints the float total and, with WEIGHTS, the size match and a per-tensor
  boundary check (every BN `rolling_variance` slice strictly positive; a one-float shift is the
  negative control). Not a reference implementation: no hostile-input checks.
- `samples/*.cfg`: public-domain cfgs from pjreddie/darknet (`yolov3-tiny`, `tiny`, `yolov3`,
  `yolov2-tiny-voc`) and AlexeyAB/darknet (`yolov4-tiny`). The matching `.weights` are not in git
  (4-248 MB); fetch them (URLs and sha256 in the FORMAT doc's Samples table) to an empty directory.
- `oracle/`: conv/connected axis-order check against the reference implementation.
  - `check.py gen DIR` writes `conv.weights`, `conn.weights` and inputs (seeded numpy).
  - Build pjreddie/darknet (commit f6afaab) CPU-only, offline, and run the harness:

    ```
    git clone --depth 1 https://github.com/pjreddie/darknet.git dn-src   # on the host
    docker run --rm --network none -v $PWD:/work golang:1.26-bookworm bash -c \
      'cd /work/dn-src && mkdir -p obj && make GPU=0 OPENCV=0 OPENMP=0 libdarknet.a &&
       gcc -I include -o /work/harness /work/harness.c libdarknet.a -lm -pthread &&
       cd /work && ./harness conv.cfg conv.weights conv_in.bin conv_out.bin &&
       ./harness conn.cfg conn.weights conn_in.bin conn_out.bin'
    ```

    (any image with gcc works; `golang:1.26-bookworm` was the one already local.)
  - `check.py check DIR` compares Darknet's output with numpy per candidate layout. Recorded
    result (2026-12-14): conv OIHW 7.1e-06, `[c/g,n,k,k]` 1.9e+01; connected `[outputs,inputs]`
    2.4e-06, `[inputs,outputs]` 1.2e+00. The `*_out.bin` files here are that run's output.
