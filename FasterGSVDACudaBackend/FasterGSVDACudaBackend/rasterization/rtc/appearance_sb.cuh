// spherical beta appearance model for the jit-compiled preprocess kernels (JIT_APPEARANCE_MODEL == 6)
// the number of lobes is baked in via JIT_SB_N_LOBES, the residual is the lobe sum with the shared residual
// activation applied to the lobe colors (softplus in the reference configuration), and the backward takes
// the (activation-corrected) color gradient as a value
//
// Spherical beta (SB) lobes from Deformable Beta Splatting.
// The view-dependent residual of a primitive is, given the view direction v,
//     mu_i  = (sin(theta_i) cos(phi_i), sin(theta_i) sin(phi_i), cos(theta_i))
//     s_i   = 4 * exp(b_i)
//     R(v)  = sum_i max(<v, mu_i>, 0)^s_i * c_i
// i.e., a Phong-like specular lobe that only covers the hemisphere facing its axis.
// Each lobe stores 6 raw (i.e., pre-activation) parameters:
//     [0]    theta       -> polar angle of the lobe axis
//     [1]    phi         -> azimuth of the lobe axis
//     [2]    b           -> 4 * exp -> sharpness
//     [3..5] color (rgb) -> residual activation -> lobe color

namespace faster_gs {

    constexpr uint32_t sb_params_per_lobe = 6;

    __device__ inline float3 sb_residual(
        const float* __restrict__ sb_params,
        const float3& position,
        const float3& cam_position,
        const uint32_t primitive_idx,
        const uint32_t active_lobes)
    {
        float3 result = ::make_float3(0.0f, 0.0f, 0.0f);
        if (active_lobes == 0) return result;

        const float3 direction = normalize(position - cam_position);
        const float* lobe_ptr = sb_params + primitive_idx * JIT_SB_N_LOBES * sb_params_per_lobe;
        for (uint32_t lobe_idx = 0; lobe_idx < active_lobes; ++lobe_idx, lobe_ptr += sb_params_per_lobe) {
            float sin_theta, cos_theta, sin_phi, cos_phi;
            sincosf(lobe_ptr[0], &sin_theta, &cos_theta);
            sincosf(lobe_ptr[1], &sin_phi, &cos_phi);
            const float3 axis = ::make_float3(sin_theta * cos_phi, sin_theta * sin_phi, cos_theta);
            const float v_mu = dot(direction, axis);
            if (v_mu <= 0.0f) continue;
            const float weight = powf(v_mu, 4.0f * ::expf(lobe_ptr[2]));
            result = result + weight * residual_activation(::make_float3(lobe_ptr[3], lobe_ptr[4], lobe_ptr[5]));
        }
        return result;
    }

    __device__ inline float3 sb_residual_backward(
        const float* __restrict__ sb_params,
        const float3& grad_color,
        float* __restrict__ grad_sb_params,
        const float3& position,
        const float3& cam_position,
        const uint32_t primitive_idx,
        const uint32_t active_lobes)
    {
        if (active_lobes == 0) return ::make_float3(0.0f, 0.0f, 0.0f);

        float direction_norm_rcp;
        const float3 direction = normalize(position - cam_position, direction_norm_rcp);
        const float* lobe_ptr = sb_params + primitive_idx * JIT_SB_N_LOBES * sb_params_per_lobe;
        float* grad_lobe_ptr = grad_sb_params;
        float3 grad_direction = ::make_float3(0.0f, 0.0f, 0.0f);

        for (uint32_t lobe_idx = 0; lobe_idx < active_lobes; ++lobe_idx, lobe_ptr += sb_params_per_lobe, grad_lobe_ptr += sb_params_per_lobe) {
            float sin_theta, cos_theta, sin_phi, cos_phi;
            sincosf(lobe_ptr[0], &sin_theta, &cos_theta);
            sincosf(lobe_ptr[1], &sin_phi, &cos_phi);
            const float3 axis = ::make_float3(sin_theta * cos_phi, sin_theta * sin_phi, cos_theta);
            const float v_mu = dot(direction, axis);

            // the back hemisphere contributes nothing, so all lobe gradients vanish there
            if (v_mu <= 0.0f) {
                for (uint32_t i = 0; i < sb_params_per_lobe; i++) grad_lobe_ptr[i] = 0.0f;
                continue;
            }
            const float sharpness = 4.0f * ::expf(lobe_ptr[2]);
            const float exponent = sharpness * logf(v_mu);
            const float weight = ::expf(exponent);
            const float3 color = residual_activation(::make_float3(lobe_ptr[3], lobe_ptr[4], lobe_ptr[5]));

            // lobe colors, through the shared residual activation
            const float3 grad_lobe_color = weight * grad_color * residual_activation_grad(color);
            grad_lobe_ptr[3] = grad_lobe_color.x;
            grad_lobe_ptr[4] = grad_lobe_color.y;
            grad_lobe_ptr[5] = grad_lobe_color.z;

            // weight = exp(e) with e = s * log(v_mu) and s = 4 * exp(b), so de/db = e and de/dv_mu = s / v_mu
            const float grad_exponent = dot(grad_color, color) * weight;
            grad_lobe_ptr[2] = grad_exponent * exponent;
            const float grad_v_mu = grad_exponent * sharpness / v_mu;
            grad_direction = grad_direction + grad_v_mu * axis;

            // lobe axis angles: v_mu = <direction, axis(theta, phi)>
            grad_lobe_ptr[0] = grad_v_mu * (direction.x * cos_theta * cos_phi + direction.y * cos_theta * sin_phi - direction.z * sin_theta);
            grad_lobe_ptr[1] = grad_v_mu * sin_theta * (direction.y * cos_phi - direction.x * sin_phi);
        }

        return (grad_direction - dot(grad_direction, direction) * direction) * direction_norm_rcp;
    }

}
