#version 450

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec3 in_color;
layout(location = 3) in vec2 in_uv;
layout(location = 4) in vec4 in_shadow_position;

layout(location = 0) out vec4 out_color;

struct PointLight {
	vec4 position;
	vec4 color;
};

struct SpotLight {
	vec4 position;
	vec4 color;
	vec4 direction;
	vec4 angles;
};

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	mat4 shadow_projection;
	vec4 camera_position;
	vec4 directional_light_direction;
	vec4 directional_light_color;
	vec4 ambient_light;
	uint point_light_count;
	uint spot_light_count;
} scene_uniforms;

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
	PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
	SpotLight spot_lights[];
};

layout(std140, set = 1, binding = 0) uniform ModelUniform {
	mat4 model;
	vec4 albedo;
	vec4 specular;
	vec4 tint;
	float alpha;
} model_uniforms;

layout(set = 1, binding = 1) uniform sampler2D albedo_texture;

// Shadow map: depth texture + sampler with depth comparison (set 0, binding 3)
layout(set = 0, binding = 3) uniform sampler2DShadow shadow_texture;

layout(push_constant) uniform PushConstants {
	float time;
	uint flags;
} push;

const uint FLAG_SPECIAL_SAMPLING = 1u;

// Non-trivial sampling of the same texture, driven by time:
//  1. the first sample uses UV distorted by a travelling wave;
//  2. the second sample uses UV that are rotated around the center and scaled (pulsing zoom);
//  3. the two samples are cross-faded back and forth over time;
//  4. the result is modulated by a color that cycles over time.
vec3 sampleAlbedo() {
	if ((push.flags & FLAG_SPECIAL_SAMPLING) == 0u) {
		return texture(albedo_texture, in_uv).rgb;
	}

	float t = push.time;

	vec2 wave_uv = in_uv + 0.04 * vec2(sin(in_uv.y * 20.0 + t * 3.0),
	                                   cos(in_uv.x * 20.0 + t * 3.0));
	vec3 first = texture(albedo_texture, wave_uv).rgb;

	float angle = t * 0.7;
	mat2 rotation = mat2(cos(angle), sin(angle), -sin(angle), cos(angle));
	float zoom = 1.5 + 0.5 * sin(t);
	vec2 rotated_uv = rotation * (in_uv - vec2(0.5)) * zoom + vec2(0.5);
	vec3 second = texture(albedo_texture, rotated_uv).rgb;

	float blend = 0.5 + 0.5 * sin(t * 1.5);
	vec3 mixed_color = mix(first, second, blend);

	vec3 modulation = 0.75 + 0.25 * vec3(sin(t), sin(t + 2.094), sin(t + 4.188));
	return mixed_color * modulation;
}

// 1.0 - the point is lit, 0.0 - the point is in the shadow of the sun
float shadowFactor() {
	// in_shadow_position is not divided by w yet; x and y are in [-1, 1], z is already in [0, 1]
	vec3 projected = in_shadow_position.xyz / in_shadow_position.w;
	vec3 shadow_position = vec3(projected.xy * 0.5 + 0.5, projected.z);

	// Beyond the far plane of the sun there is nothing that could cast a shadow
	if (shadow_position.z > 1.0) {
		return 1.0;
	}

	return texture(shadow_texture, shadow_position);
}

vec3 blinnPhong(vec3 normal, vec3 view_direction, vec3 light_direction, vec3 radiance, vec3 base_color) {
	float n_dot_l = max(dot(normal, light_direction), 0.0);

	vec3 half_vector = normalize(light_direction + view_direction);
	float n_dot_h = max(dot(normal, half_vector), 0.0);

	float specular_factor = 0.0;
	if (n_dot_l > 0.0) {
		specular_factor = pow(n_dot_h, model_uniforms.alpha);
	}

	vec3 diffuse = base_color * n_dot_l;
	vec3 specular = model_uniforms.specular.rgb * specular_factor;

	return radiance * (diffuse + specular);
}

void main() {
	vec3 normal = normalize(in_world_normal);
	vec3 view_direction = normalize(scene_uniforms.camera_position.xyz - in_world_position);

	vec3 texel = sampleAlbedo();
	vec3 base_color = texel * model_uniforms.tint.rgb * model_uniforms.albedo.rgb;

	vec3 color = scene_uniforms.ambient_light.rgb * base_color;

	vec3 to_directional_light = normalize(-scene_uniforms.directional_light_direction.xyz);
	color += shadowFactor() * blinnPhong(normal, view_direction, to_directional_light,
	                                     scene_uniforms.directional_light_color.rgb, base_color);

	for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
		PointLight light = point_lights[i];

		vec3 to_light = light.position.xyz - in_world_position;
		float distance_squared = max(dot(to_light, to_light), 0.0001);
		vec3 light_direction = to_light * inversesqrt(distance_squared);

		float attenuation = 1.0 / distance_squared;

		color += blinnPhong(normal, view_direction, light_direction,
		                    light.color.rgb * attenuation, base_color);
	}

	for (uint i = 0u; i < scene_uniforms.spot_light_count; ++i) {
		SpotLight light = spot_lights[i];

		vec3 to_light = light.position.xyz - in_world_position;
		float distance_squared = max(dot(to_light, to_light), 0.0001);
		vec3 light_direction = to_light * inversesqrt(distance_squared);

		float cos_theta = dot(-light_direction, normalize(light.direction.xyz));
		float cos_inner = light.angles.x;
		float cos_outer = light.angles.y;

		float spot_factor = 0.0;
		if (cos_inner - cos_outer > 0.00001) {
			spot_factor = smoothstep(cos_outer, cos_inner, cos_theta);
		} else {
			spot_factor = cos_theta >= cos_outer ? 1.0 : 0.0;
		}

		float attenuation = 1.0 / distance_squared;

		color += blinnPhong(normal, view_direction, light_direction,
		                    light.color.rgb * attenuation * spot_factor, base_color);
	}

	out_color = vec4(color, 1.0);
}
