#include "darknet.h"
#include <stdio.h>
#include <stdlib.h>
/* usage: harness cfg weights input.bin out.bin  -> forward one input, dump last-layer output */
int main(int argc, char **argv){
    network *net = load_network(argv[1], argv[2], 0);
    set_batch_network(net, 1);
    int n = net->inputs;
    float *x = calloc(n, sizeof(float));
    FILE *f = fopen(argv[3], "rb"); fread(x, sizeof(float), n, f); fclose(f);
    float *y = network_predict(net, x);
    layer l = net->layers[net->n-1];
    f = fopen(argv[4], "wb"); fwrite(y, sizeof(float), l.outputs, f); fclose(f);
    fprintf(stderr, "inputs=%d outputs=%d nlayers=%d\n", n, l.outputs, net->n);
    /* also save weights back, to check writer == reader layout */
    save_weights(net, "/work/resaved.weights");
    return 0;
}
