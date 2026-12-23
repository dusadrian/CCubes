/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_LUT_NETWORK_H
#define CCUBES_LUT_NETWORK_H
#ifdef __cplusplus
extern "C" {
#endif
int ccubes_lut_network(const char *source, const char *destination, int k,
                       const char *resume, const char *replay);
#ifdef __cplusplus
}
#endif
#endif
