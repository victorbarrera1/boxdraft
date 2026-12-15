/* Stand-in for liblocate_anything with the same C ABI (include/la_capi.h).
   Returns a fixed detection whose label echoes the prompt, so tests can check
   that strings cross the ctypes boundary intact. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct la_ctx { char err[256]; int n; } la_ctx;

int la_capi_abi_version(void) { return 1; }

la_ctx* la_capi_load(const char* path, int n_threads) {
    (void)n_threads;
    if (!path || strstr(path, "bad")) return NULL;
    return (la_ctx*)calloc(1, sizeof(la_ctx));
}

void la_capi_free(la_ctx* c) { free(c); }

char* la_capi_locate_path(la_ctx* c, const char* img, const char* prompt, int mode) {
    if (strstr(img, "broken")) { snprintf(c->err, sizeof c->err, "cannot decode %s", img); return NULL; }
    c->err[0] = '\0';
    c->n++;
    char* out = (char*)malloc(512);
    snprintf(out, 512, "{\"detections\":[{\"label\":\"%s\",\"box\":[1.000,2.000,30.000,40.000]},"
             "{\"label\":\"mode%d\",\"box\":[0,0,5,5]}]}", strstr(prompt, ": ") + 2, mode);
    return out;
}

void la_capi_free_string(char* s) { free(s); }
const char* la_capi_last_error(la_ctx* c) { return c ? c->err : ""; }
