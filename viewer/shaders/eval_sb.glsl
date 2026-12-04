// Spherical beta appearance model residual chunk (spliced into capture_common.glsl).
//
// Phong-like specular lobes,
//     R(dir) = sum_l max(<dir, axis_l>, 0)^sharpness_l * color_l
// The per-splat payload holds N_LOBES lobes of 7 fp16 values (unit axis,
// sharpness 4 * exp(b), activated color), so only the power runs per frame. A
// lobe only covers the hemisphere facing its axis, like the reference renderer.
//
// Injected define: N_LOBES.

#if RENDER_RESIDUAL
vec3 residualColor(ivec2 uv, vec3 d) {
    float p[N_PARAM_TEX * 8];
    loadParams(uv, p);
    vec3 res = vec3(0.0);
    for (int l = 0; l < N_LOBES; l++) {
        int b = 7 * l;
        float vMu = dot(d, vec3(p[b], p[b + 1], p[b + 2]));
        if (vMu > 0.0) res += pow(vMu, p[b + 3]) * vec3(p[b + 4], p[b + 5], p[b + 6]);
    }
    return res;
}
#endif
